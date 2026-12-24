"""Sinusoidal Modeling Synthesis (SMS): phase-accurate audio <-> equations.

Following the classical SMS formulation (Quatieri & McAulay; Serra & Smith;
Peeters & Rodet), a tonal signal is modelled as a sum of sinusoidal tracks

    s(t) = sum_k  A_k(t) * sin( theta_k(t) ),   theta_k(t) = int 2*pi*f_k(t) dt

The model is a hybrid, decided per track by observed frequency spread:

* **Stationary partial** (spread within a few Hz): one refined frequency fitted
  by residual minimisation, amplitude and phase by least-squares projection.
  Interpolating the noisy per-frame frequency instead integrates its noise into
  a phase random walk, which is strictly worse (measured: 44.7 dB versus
  10.2 dB on a stationary 440 Hz partial).
* **Genuine glide** (vibrato, glissando): the per-frame frequency trajectory is
  integrated into a piecewise-linear phase, anchored per track. This is the
  classical SMS construction and the only one that follows a moving partial.

A Sines+Noise residual layer is included so that the non-tonal part of the
signal (which sinusoids model poorly) is represented as filtered noise, giving
the full S+N model rather than a sines-only approximation.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import os

import numpy as np
import librosa
from scipy.optimize import minimize_scalar

from src.tracking import SinusoidalTrack, track_sinusoids

# The analyser's release fade. The renderer's is deliberately shorter (see
# res_synthesis._RELEASE_FADE_S): it refuses to ring past a partial's
# support, while the analyser holds its measured envelope over this longer
# fade. Both values are measured trade-offs (the renderer/analyser replica
# correlation is ~0.99 by design), which is why the shared support mask
# takes the fade length as a parameter instead of hard-coding either one.
_ANALYSER_RELEASE_FADE_S = 0.25


def _interp_track(
    frame_times: np.ndarray,
    values: np.ndarray,
    n_samples: int,
    sr: int,
    grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Linearly interpolate per-frame parameters onto the sample grid.

    ``grid`` overrides the default ``arange(n_samples)/sr`` axis so callers
    rendering on a section-offset (global) time axis get identical math.
    """
    n_out = n_samples if grid is None else int(grid.size)
    if frame_times.size == 0:
        return np.zeros(n_out, dtype=np.float64)
    if frame_times.size == 1:
        return np.full(n_out, float(values[0]), dtype=np.float64)
    if grid is None:
        grid = np.arange(n_samples, dtype=np.float64) / sr
    return np.interp(grid, frame_times, values).astype(np.float64)


def _quadratic_phase_correction(
    t_samples: np.ndarray,
    frame_times: np.ndarray,
    f_smooth: np.ndarray,
) -> np.ndarray:
    """The gap between the exact and the trapezoidal intra-frame phase.

    Between frame k and k+1 the frequency is assumed to ramp linearly, so
    the exact phase is

        theta(t) = theta_k + 2*pi*(f_k*u*dt + df*u^2*dt/2),  u = (t-t_k)/dt

    while the trapezoidal integral (what the frame values hold) gives
    ``theta_k + 2*pi*dt*u*(f_k + f_{k+1})/2``. The difference is

        -pi * u*(1-u) * df * dt

    which vanishes identically at every frame node and outside the measured
    span, so applying it cannot move a frame boundary and cannot introduce a
    discontinuity. Without it the phase error inside a frame grows with the
    frame's frequency slope, which is what makes a fast vibrato smear.
    """
    if frame_times.size < 2 or t_samples.size == 0:
        return np.zeros(t_samples.shape, dtype=np.float64)
    idx = np.clip(
        np.searchsorted(frame_times, t_samples, side="right") - 1,
        0, frame_times.size - 2,
    )
    t0 = frame_times[idx]
    t1 = frame_times[idx + 1]
    dt = np.maximum(t1 - t0, 1e-12)
    u = np.clip((t_samples - t0) / dt, 0.0, 1.0)
    df = f_smooth[idx + 1] - f_smooth[idx]
    return -np.pi * u * (1.0 - u) * df * dt


def _smooth_envelope(values: np.ndarray, width: int = 5) -> np.ndarray:
    """Median-smooth a per-frame amplitude trajectory.

    STFT peak amplitudes wobble with window overlap and boundary effects. That
    wobble is pure estimation noise, but resynthesis reproduces it verbatim as
    amplitude modulation, which is the dominant residual error once frequency is
    refined. A short median filter removes outliers without shifting the decay.
    """
    if values.size < width or width < 3:
        return values
    pad = width // 2
    padded = np.pad(values, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=-1)


def _main_lobe_refine(
    objective: Any,
    f_center: float,
    sr: int,
    t_support: float,
    tol_hz: float = 2.0,
) -> float:
    """Refine a scalar frequency without leaving the projection main lobe.

    The projection objective of a partial sustained for T seconds is
    ``1 - D^2(df*T)`` with D the Dirichlet kernel. Its main lobe is only
    ``1/T`` wide and its first sidelobe minimum sits at ``1.4303/T``. A
    bounded Brent search over a wide bracket starts its probes *outside* the
    main lobe - scipy's first probes land at ``f_guess +- 0.4721 Hz`` for a
    2 s bracket - so it can slide into the sidelobe and lose most of the
    partial's amplitude. Measured: ``refine_track(220.098 Hz)`` returned
    ``220.5722 Hz`` with ``projection_gain`` 0.2174, i.e. 78.3% of the
    amplitude gone.

    So: locate the basin on a grid fine enough to resolve the main lobe
    (spacing at most ``0.40/T``), then search only inside the convex
    main-lobe interval around the best grid point, and accept the result
    only if the objective actually improved. Short transients keep the
    original single-pass search - their main lobe is wide, so the sidelobe
    is not within reach.
    """
    if t_support > 0.80:
        inv_t = 1.0 / t_support
        delta = min(inv_t, tol_hz)
        lo, hi = f_center - delta, f_center + delta
        if lo > 10.0 and hi < sr / 2.0 - 1.0:
            # Inside the main lobe the objective 1 - D^2(df*T) has a single
            # minimum at df = 0, so a bounded search restricted to the lobe is
            # unimodal and cannot reach a sidelobe. scipy's probes then land
            # inside the lobe too, which is what a wide bracket broke.
            best_val = objective(f_center)
            res = minimize_scalar(
                objective, bounds=(lo, hi), method="bounded"
            )
            if res.success and float(res.fun) < best_val:
                return float(res.x)
        # The estimate was not inside the lobe, or the restricted search did
        # not help: locate the basin on a grid fine enough to resolve the
        # main lobe (spacing at most 0.40/T) and search inside that.
        half = min(tol_hz, max(0.30, 2.0 * inv_t))
        step = min(0.40 * inv_t, half)
        n = max(1, int(np.ceil(half / step)))
        grid = f_center + np.arange(-n, n + 1) * step
        vals = [objective(float(f)) for f in grid]
        i = int(np.argmin(vals))
        f_best = float(grid[i])
        best_val = float(vals[i])
        delta = min(inv_t, tol_hz)
        lo, hi = f_best - delta, f_best + delta
        if lo > 10.0 and hi < sr / 2.0 - 1.0:
            res = minimize_scalar(
                objective, bounds=(lo, hi), method="bounded"
            )
            if res.success and float(res.fun) < best_val:
                return float(res.x)
        return f_best

    lo = f_center - tol_hz
    hi = f_center + tol_hz
    if lo > 10.0 and hi < sr / 2.0 - 1.0:
        res = minimize_scalar(objective, bounds=(lo, hi), method="bounded")
        if res.success:
            return float(res.x)
    return f_center


def _analytic_envelope(
    times: np.ndarray,
    amps: np.ndarray,
    skip_frames: int = 2,
) -> Tuple[np.ndarray, float, float, float]:
    """Fit a closed-form envelope ``A0 * exp(-lambda * (t - t0))`` on interior frames.

    Per-frame STFT peak amplitudes are systematically attenuated in the first and
    last frames (window overlap and reflection padding). Copying those values into
    the resynthesis reproduces the artifact as real gain error, and it is the
    dominant residual once frequency and phase are correct.

    Returns ``(envelope_values, a0, decay, t0_anchor)``. ``t0_anchor`` is the
    absolute time the ``a0`` value refers to, needed for closed-form equations.
    The amplitudes are absolute, so the downstream projection must *not*
    renormalise them.
    """
    if times.size == 0:
        return amps, 0.0, 0.0, 0.0
    # The interior slice must leave at least 4 points, or the fit below
    # cannot run and the track falls back to a flat envelope. The old
    # condition (`times.size > 2 * skip_frames + 2`, i.e. > 6) let a SEVEN
    # frame track through with `ti.size == 3`, so exactly the tracks that
    # could have been fitted were the ones that were not: 7-frame tracks
    # were pinned to decay = 0 with an anchor two frames into the note,
    # which left them emitting their pre-onset energy.
    interior = (
        slice(skip_frames, times.size - skip_frames)
        if times.size >= 2 * skip_frames + 4
        else slice(None)
    )
    ti = times[interior]
    anchor = float(ti[0]) if ti.size else float(times[0])
    ai = np.maximum(amps[interior], 1e-12)
    if ti.size < 4:
        a0 = float(np.median(amps))
        return np.full_like(amps, a0), a0, 0.0, anchor

    t_rel = ti - ti[0]
    try:
        slope, intercept = np.polyfit(t_rel, np.log(ai), 1)
    except Exception:
        a0 = float(np.median(amps))
        return np.full_like(amps, a0), a0, 0.0, anchor
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        a0 = float(np.median(amps))
        return np.full_like(amps, a0), a0, 0.0, anchor

    decay = max(0.0, -float(slope))
    a0 = float(np.exp(intercept))
    return a0 * np.exp(-decay * (times - ti[0])), a0, decay, anchor


def _prepare_frames(track: SinusoidalTrack) -> Tuple[np.ndarray, ...]:
    times = np.asarray(track.times, dtype=np.float64)
    freqs = np.asarray(track.frequencies, dtype=np.float64)
    amps = np.asarray(track.amplitudes, dtype=np.float64)
    raw_cp = getattr(track, "center_phases", None)
    if raw_cp is not None and len(raw_cp) == len(track.phases):
        phases = np.asarray(raw_cp, dtype=np.float64)
    else:
        phases = np.asarray(track.phases, dtype=np.float64)
    float(np.median(freqs)) if freqs.size else 0.0
    if freqs.size:
        # Phase 6: Allow wide pitch glides/vibrato (up to 35% of fundamental or 25 Hz)
        # instead of the legacy 2.0 Hz clamp which destroyed 808 pitch glides.
        #
        # The reference must be the LOCAL trend, not the static track median.
        # A continuous sweep has no single representative frequency, so a
        # static reference deletes its endpoints: measured on a 200 -> 600 Hz
        # sweep over 2.5 s, the static band kept only [0.348, 2.055] s of the
        # span and 255.7-528.8 Hz of the excursion, throwing away 28.8% of the
        # frames. A short running median rejects single-frame STFT spikes
        # while following the sweep through.
        f_loc = _smooth_envelope(freqs, 5)
        keep = np.abs(freqs - f_loc) <= np.maximum(25.0, 0.35 * f_loc)
        if int(np.count_nonzero(keep)) >= 2:
            times, freqs = times[keep], freqs[keep]
            amps, phases = amps[keep], phases[keep]
    amps, a0, decay, anchor = _analytic_envelope(times, amps)
    return times, freqs, amps, phases, a0, decay, anchor


def _mq_cubic_phase_trajectory(
    times: np.ndarray,
    freqs: np.ndarray,
    phases: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """McAulay & Quatieri (1986) C^1 cubic polynomial phase interpolation.

    Unwraps measured frame-center phases ``phases`` sequentially using the
    trapezoidal frequency integral predictor ``M* = round((theta_k + 0.5*(w_k + w_{k+1})*T - phi_{k+1}) / (2*pi))``
    and interpolates a cubic polynomial matching both phase and angular
    frequency ``2*pi*f_k`` at every frame boundary, with linear frequency
    extrapolation outside ``[times[0], times[-1]]``.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if times.size == 0 or grid.size == 0:
        return np.zeros(grid.shape, dtype=np.float64)
    omega = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64)
    phi = np.asarray(phases, dtype=np.float64)
    if times.size == 1:
        return phi[0] + omega[0] * (grid - times[0])

    theta_unw = np.empty(times.size, dtype=np.float64)
    theta_unw[0] = float(phi[0])
    for k in range(times.size - 1):
        tk = max(float(times[k + 1] - times[k]), 1e-12)
        pred = theta_unw[k] + 0.5 * (omega[k] + omega[k + 1]) * tk
        m_star = np.round((pred - float(phi[k + 1])) / (2.0 * np.pi))
        theta_unw[k + 1] = float(phi[k + 1]) + 2.0 * np.pi * m_star

    out = np.empty(grid.shape, dtype=np.float64)
    before = grid < times[0]
    after = grid > times[-1]
    inside = ~(before | after)
    if np.any(before):
        out[before] = theta_unw[0] + omega[0] * (grid[before] - times[0])
    if np.any(after):
        out[after] = theta_unw[-1] + omega[-1] * (grid[after] - times[-1])
    if np.any(inside):
        g_in = grid[inside]
        idx = np.clip(
            np.searchsorted(times, g_in, side="right") - 1,
            0,
            times.size - 2,
        )
        t0 = times[idx]
        dt = np.maximum(times[idx + 1] - t0, 1e-12)
        tau = g_in - t0
        dtheta = theta_unw[idx + 1] - theta_unw[idx]
        w0 = omega[idx]
        w1 = omega[idx + 1]
        c = (3.0 / (dt * dt)) * dtheta - (2.0 * w0 + w1) / dt
        d = (-2.0 / (dt * dt * dt)) * dtheta + (w0 + w1) / (dt * dt)
        out[inside] = theta_unw[idx] + w0 * tau + c * (tau * tau) + d * (tau * tau * tau)
    return out


def _trajectories(
    times: np.ndarray,
    freqs: np.ndarray,
    amps: np.ndarray,
    n_samples: int = 0,
    sr: int = 1,
    freq_scale: float = 1.0,
    normalize_amp: bool = False,
    grid: Optional[np.ndarray] = None,
    phases: Optional[np.ndarray] = None,
    phase_mode: str = "integral",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (amplitude, integral, frequency) trajectories on the sample grid.

    ``grid`` overrides the default ``arange(n_samples)/sr`` axis; the renderer
    passes a global (section-offset) grid through it so its trajectories are
    the same math as the analyser's, not a hand-synced copy.
    """
    f_smooth = _smooth_envelope(freqs * freq_scale, 3)
    f_traj = _interp_track(times, f_smooth, n_samples, sr, grid)
    amp_env = _smooth_envelope(amps)
    if normalize_amp:
        peak = float(np.max(amp_env))
        if peak > 1e-12:
            amp_env = amp_env / peak
    a_traj = _interp_track(times, amp_env, n_samples, sr, grid)
    if (
        phase_mode == "mq_cubic"
        and phases is not None
        and times.size >= 2
        and abs(freq_scale - 1.0) < 1e-9
    ):
        if grid is None:
            grid = np.arange(n_samples, dtype=np.float64) / sr
        integral = _mq_cubic_phase_trajectory(times, f_smooth, phases, grid)
        return a_traj, integral, f_traj
    integral_frames = np.zeros(times.size, dtype=np.float64)
    if times.size > 1:
        # A 3-frame median, not 9: 9 frames span 104.5 ms, which is 1.25x the
        # half period of a 6 Hz vibrato, so a 9-frame median removes 36.3% of the
        # excursion (measured 20.00 Hz -> 12.74 Hz) and leaves the upper
        # harmonics untrackable. Three frames span 34.8 ms, well inside the
        # vibrato half period.
        integral_frames[1:] = np.cumsum(
            2.0 * np.pi * 0.5 * (f_smooth[:-1] + f_smooth[1:]) * np.diff(times)
        )
    integral = _interp_track(times, integral_frames, n_samples, sr, grid)
    if times.size > 1:
        if grid is None:
            grid = np.arange(n_samples, dtype=np.float64) / sr
        integral = integral + _quadratic_phase_correction(
            grid, times, f_smooth
        )
    return a_traj, integral, f_traj


def synthesize_track(
    track: SinusoidalTrack,
    n_samples: int,
    sr: int,
    phase_mode: str = "integral",
) -> np.ndarray:
    """Render one track with an integrated or MQ cubic phase trajectory.

    In the default ``"integral"`` mode, phase is integrated from frequency
    (phase-agnostic) and callers with a reference signal should use
    :func:`refine_track`. In ``"mq_cubic"`` mode, measured frame-center phases
    are interpolated using McAulay & Quatieri (1986) cubic polynomials.
    """
    times, freqs, amps, phases, _a0, _decay, _anchor = _prepare_frames(track)
    if times.size == 0:
        return np.zeros(n_samples, dtype=np.float64)
    a_traj, integral, _ = _trajectories(
        times, freqs, amps, n_samples, sr, phases=phases, phase_mode=phase_mode
    )
    return a_traj * np.cos(integral)


def refine_track(
    track: SinusoidalTrack,
    reference: np.ndarray,
    sr: int,
    freq_tolerance_hz: float = 2.0,
    glide_tolerance_hz: float = 6.0,
    refine_frequency: bool = True,
    stft_half_window_s: float = 0.0,
    heterodyne: bool = True,
    shallow_vibrato_hz: Optional[float] = None,
    phase_mode: str = "integral",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fit one track's frequency and complex gain against the reference signal.

    Two corrections happen here, and both are necessary for a faithful round
    trip:

    * **Frequency.** Spectral peak estimates carry a small bias (order 0.1 Hz on
      a 440 Hz partial here). Because phase is the *integral* of frequency, that
      bias accumulates into tens of radians over a few seconds and rotates the
      whole track away from the original.
    * **Complex gain.** The measured phase has an unknown constant offset, so
      amplitude and phase are recovered by a two-column least-squares projection
      onto the track's cosine and sine components, which is exactly optimal.

    ``stft_half_window_s`` (n_fft / 2 / sr) marks how far back an STFT frame
    reaches: the frame that detected the peak integrates that far before the
    frame time, so content there is measured, not invented. The track support
    extends one half-window backwards accordingly; 0 disables the extension.
    """
    times, freqs, amps, phases, env_a0, env_decay, env_t0 = _prepare_frames(track)
    if times.size == 0:
        return np.zeros(len(reference)), {
            "frequency": 0.0,
            "amplitude": 0.0,
            "phase": 0.0,
            "envelope_a0": 0.0,
            "envelope_decay": 0.0,
            "envelope_t0": 0.0,
            "projection_gain": 0.0,
            "model": "constant",
            "freq_spread_hz": 0.0,
            "start_time": 0.0,
            "end_time": 0.0,
            "phase_origin": 0.0,
            "phase_ref_hz": 0.0,
        }

    n = len(reference)
    t0s = float(times[0])
    t1s = float(times[-1])
    pre_start = (
        max(0.0, t0s - stft_half_window_s) if stft_half_window_s > 0.0 else t0s
    )
    start = max(0, int(pre_start * sr))
    end = min(n, int(times[-1] * sr) + int(0.25 * sr))
    if end - start < 64:
        end = min(n, start + int(0.25 * sr))

    f_guess = float(np.median(freqs))
    # A track whose peak frequencies really move (vibrato, glissando, portamento)
    # must keep its trajectory; a stationary one must not, or its estimation noise
    # is integrated into phase drift. Decide by observed spread.
    # Robust spread: a few corrupted boundary frames can fake a wide range on an
    # otherwise stationary partial, so measure dispersion around the median
    # instead of using max-min.
    if freqs.size >= 4:
        spread = (
            float(np.max(freqs) - np.min(freqs))
            if f_guess <= 150.0
            else float(np.percentile(freqs, 95) - np.percentile(freqs, 5))
        )
    elif freqs.size:
        spread = 0.0
    else:
        spread = 0.0
    use_trajectory = spread > abs(glide_tolerance_hz)

    grid = np.arange(n, dtype=np.float64) / sr
    from src.res_synthesis import _support_mask as _shared_support_mask

    support_mask = _shared_support_mask(
        grid, t0s, t1s, env_decay, env_a0, stft_half_window_s,
        release_fade_s=_ANALYSER_RELEASE_FADE_S,
    )
    grid_se = grid[start:end]
    mask_se = support_mask[start:end]
    ref_se = reference[start:end]
    ref_se_e = float(np.dot(ref_se, ref_se))

    def _project_basis(
        use_traj_flag: bool,
        freq: float,
        a_traj_arr: Optional[np.ndarray],
        integral_arr: Optional[np.ndarray],
        amp_traj_arr: Optional[np.ndarray],
        need_sig: bool = True,
    ) -> Tuple[float, float, float, Optional[np.ndarray]]:
        if use_traj_flag:
            env_se = a_traj_arr[start:end] * mask_se
            theta_se = integral_arr[start:end] + 2.0 * np.pi * (freq - f_guess) * grid_se
            c_se = env_se * np.cos(theta_se)
            s_se = env_se * np.sin(theta_se)
        else:
            env_se = amp_traj_arr[start:end] * mask_se
            ang_se = 2.0 * np.pi * freq * grid_se
            c_se = env_se * np.cos(ang_se)
            s_se = env_se * np.sin(ang_se)
        cc_n = float(np.dot(c_se, c_se))
        ss_n = float(np.dot(s_se, s_se))
        cs_n = float(np.dot(c_se, s_se))
        ct = float(np.dot(c_se, ref_se))
        st_ = float(np.dot(s_se, ref_se))
        det = cc_n * ss_n - cs_n * cs_n
        if det > 1e-18 * max(1.0, cc_n * ss_n):
            c0 = (ss_n * ct - cs_n * st_) / det
            c1 = (cc_n * st_ - cs_n * ct) / det
        else:
            mat = np.column_stack((c_se, s_se))
            coefs, *_ = np.linalg.lstsq(mat, ref_se, rcond=None)
            c0, c1 = float(coefs[0]), float(coefs[1])
        energy = max(0.0, ref_se_e - (c0 * ct + c1 * st_))
        if not need_sig:
            return energy, c0, c1, None
        if use_traj_flag:
            theta = integral_arr + 2.0 * np.pi * (freq - f_guess) * grid
            sig_out = (c0 * np.cos(theta) + c1 * np.sin(theta)) * (a_traj_arr * support_mask)
        else:
            ang = 2.0 * np.pi * freq * grid
            sig_out = (c0 * np.cos(ang) + c1 * np.sin(ang)) * (amp_traj_arr * support_mask)
        return energy, c0, c1, sig_out

    def _fit_best_freq(
        use_traj_flag: bool,
        a_traj_arr: Optional[np.ndarray],
        integral_arr: Optional[np.ndarray],
        amp_traj_arr: Optional[np.ndarray],
    ) -> Tuple[float, float, float, float, np.ndarray]:
        bf = f_guess
        if refine_frequency:
            def obj(f: float) -> float:
                return _project_basis(use_traj_flag, f, a_traj_arr, integral_arr, amp_traj_arr, need_sig=False)[0]

            try:
                t_support = (end - start) / float(sr)
                bf = _main_lobe_refine(
                    obj, f_guess, sr, t_support,
                    tol_hz=abs(freq_tolerance_hz),
                )
            except Exception:
                bf = f_guess
        en, cc, sc, sg = _project_basis(use_traj_flag, bf, a_traj_arr, integral_arr, amp_traj_arr, need_sig=True)
        return bf, en, cc, sc, sg

    a_traj: Optional[np.ndarray] = None
    integral: Optional[np.ndarray] = None
    amp_traj: Optional[np.ndarray] = None
    trajectory_refined = False

    if (
        not use_trajectory
        and shallow_vibrato_hz is not None
        and times.size >= 8
        and spread > abs(shallow_vibrato_hz)
        and heterodyne
        and _HETERODYNE_ENABLED
    ):
        corrected = _heterodyne_refine_glide(reference, sr, times, freqs)
        if corrected is not None:
            corr_spread = (
                float(np.max(corrected) - np.min(corrected))
                if f_guess <= 150.0
                else float(np.percentile(corrected, 95) - np.percentile(corrected, 5))
            )
            if corr_spread > abs(shallow_vibrato_hz):
                amp_traj_const = _interp_track(times, amps, n, sr)
                _, const_energy, _, _, _ = _fit_best_freq(
                    False, None, None, amp_traj_const
                )
                # corrected is heterodyne-refined, so raw STFT center_phases no
                # longer match corrected; always integrate phase.
                a_traj_g, integral_g, _ = _trajectories(
                    times, corrected, amps, n, sr, freq_scale=1.0, normalize_amp=False,
                    phases=phases, phase_mode="integral",
                )
                _, glide_energy, _, _, _ = _fit_best_freq(
                    True, a_traj_g, integral_g, None
                )
                if glide_energy <= 0.85 * const_energy:
                    use_trajectory = True
                    trajectory_refined = True
                    freqs = corrected
                    a_traj = a_traj_g
                    integral = integral_g
                else:
                    amp_traj = amp_traj_const

    if use_trajectory:
        # The STFT peak of a modulated partial is a smeared estimate of the
        # instantaneous frequency, and the smear grows with the modulation
        # depth. Recover the true trajectory by de-chirping, so that the
        # harmonic multiples of this glide (m*f(t)) are correct too.
        if not trajectory_refined:
            corrected = None
            if heterodyne and _HETERODYNE_ENABLED:
                corrected = _heterodyne_refine_glide(reference, sr, times, freqs)
            if corrected is not None:
                freqs = corrected
                trajectory_refined = True
            eff_phase_mode = "integral" if trajectory_refined else phase_mode
            a_traj, integral, _ = _trajectories(
                times, freqs, amps, n, sr, freq_scale=1.0, normalize_amp=False,
                phases=phases, phase_mode=eff_phase_mode,
            )
    elif amp_traj is None:
        # The amplitude envelope does not depend on frequency, so compute it
        # once; the frequency search below would otherwise rebuild both
        # trajectories on every scalar-minimiser evaluation (~30 per track).
        amp_traj = _interp_track(times, amps, n, sr)

    best_f, _, c_coef, s_coef, sig = _fit_best_freq(
        use_trajectory, a_traj, integral, amp_traj
    )
    coeff = float(np.hypot(c_coef, s_coef))
    phase = float(np.arctan2(s_coef, c_coef))
    params = {
        "frequency": round(best_f, 4),
        # Physical amplitude = envelope a0 scaled by the fitted coefficient.
        "amplitude": round(float(env_a0) * coeff, 6),
        "projection_gain": round(coeff, 6),
        "envelope_a0": round(float(env_a0), 6),
        "envelope_decay": round(float(env_decay), 6),
        # Anchor time of the analytic envelope: needed for exact closed-form
        # equations  A(t) = a0 * exp(-decay * (t - envelope_t0)).
        "envelope_t0": round(float(env_t0), 6),
        "phase": round(phase, 6),
        "model": "glide" if use_trajectory else "constant",
        "freq_spread_hz": round(spread, 3),
        "start_time": round(float(times[0]), 6),
        "end_time": round(float(times[-1]), 6),
        # The phase was projected against this track's *local* time axis
        # (t_axis = arange(n)/sr inside the analysis window), so it is only
        # meaningful together with the origin it was measured against.
        # ``phase_origin`` is that origin in seconds; it is filled in when the
        # window is pasted onto the global timeline, and the evidence builder
        # uses it to re-reference the phase onto a section origin.
        "phase_origin": 0.0,
        # The frequency the phase reference term was built from. A glide's
        # phase is integral + 2*pi*(f_ref - f_guess)*t, so a renderer that
        # reproduces the same term needs the same f_guess, not a fresh
        # estimate of the trajectory's median.
        "phase_ref_hz": round(float(f_guess), 6),
        # True when the de-chirp recovered the glide's true trajectory. A
        # harmonic multiple of a glide is only as good as the glide's own
        # trajectory, so the harmonic expansion only trusts refined bases.
        "trajectory_refined": bool(trajectory_refined),
    }
    if use_trajectory:
        params["trajectory"] = {
            "t": [round(float(v), 6) for v in times],
            "f_hz": [round(float(v), 4) for v in freqs],
            "a": [round(float(v), 6) for v in amps],
        }
    return sig, params


def synthesize_tracks(
    tracks: Sequence[SinusoidalTrack],
    n_samples: int,
    sr: int,
) -> np.ndarray:
    """Sum all sinusoidal tracks into one phase-continuous signal."""
    out = np.zeros(n_samples, dtype=np.float64)
    for track in tracks:
        out += synthesize_track(track, n_samples, sr)
    return out


def model_tracks(
    tracks: Sequence[SinusoidalTrack],
    n_samples: int,
    sr: int,
) -> List[Dict[str, Any]]:
    """Describe each track as a maths equation with its full trajectories."""
    out: List[Dict[str, Any]] = []
    for idx, track in enumerate(tracks):
        times = np.asarray(track.times, dtype=np.float64)
        freqs = np.asarray(track.frequencies, dtype=np.float64)
        amps = np.asarray(track.amplitudes, dtype=np.float64)
        phases = np.asarray(track.phases, dtype=np.float64)
        if times.size == 0:
            continue
        out.append({
            "id": f"sinusoid_{idx}",
            "expression": "A(t) * sin(theta(t)),  theta(t) = int 2*pi*f(t) dt",
            "start_time": round(float(times[0]), 6),
            "end_time": round(float(times[-1]), 6),
            "mean_frequency_hz": round(float(np.median(freqs)), 3),
            "peak_amplitude": round(float(np.max(amps)), 5),
            "initial_phase": round(float(phases[0]), 5),
            "frames": int(times.size),
            "f_hz": [round(float(v), 4) for v in freqs],
            "a": [round(float(v), 6) for v in amps],
            "phi": [round(float(v), 5) for v in phases],
            "frame_times": [round(float(v), 6) for v in times],
        })
    return out


def noise_residual_layer(
    original: np.ndarray,
    sinusoids: np.ndarray,
    sr: int,
    n_bands: int = 6,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Sines+Noise stochastic layer: noise shaped to the residual spectrum.

    Plain white noise at the residual's RMS energy does not actually model the
    residual - it only matches its power, so it neither sounds like nor
    correlates with what is left. The residual's magnitude spectrum is therefore
    measured, smoothed across time, and imposed on a noise generator, which is
    the standard S+N construction: the noise then carries the correct *timbre*
    in each band instead of a flat one.
    """
    residual = original - sinusoids
    if residual.size == 0:
        return np.zeros(0, dtype=np.float64), {"enabled": False}

    n_fft = 1024
    hop = max(1, n_fft // 4)
    if residual.size < n_fft:
        return np.zeros_like(residual), {"enabled": False}

    residual_rms = float(np.sqrt(np.mean(residual ** 2)))
    if residual_rms <= 1e-12:
        # Sinusoids already explain everything; adding noise would only
        # corrupt the result. A silent residual makes the spectrum-shaping
        # ratios below 0/0 = NaN, so bail out before that.
        return np.zeros_like(residual), {"enabled": False, "reason": "silent residual"}

    mag = np.abs(librosa.stft(residual, n_fft=n_fft, hop_length=hop))
    if mag.size == 0:
        return np.zeros_like(residual), {"enabled": False}

    # Smooth in time: the noise layer should be stationary per band, not flicker.
    kernel = np.hanning(9)
    kernel /= np.sum(kernel)
    smoothed = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="same"), 1, mag
    )

    rng = np.random.default_rng(seed)
    white = rng.standard_normal(residual.size)
    target_spec = np.abs(librosa.stft(white, n_fft=n_fft, hop_length=hop))
    if float(np.mean(target_spec)) <= 1e-12:
        return np.zeros_like(residual), {"enabled": False, "reason": "degenerate white noise"}

    # In STFT domain: replace the white noise's magnitude with the target's,
    # keep its random phase, then invert.
    ratio = (smoothed / (target_spec + 1e-12)).mean(axis=1, keepdims=True)
    shaped_stft = librosa.stft(white, n_fft=n_fft, hop_length=hop)
    shaped = shaped_stft * (smoothed / (np.abs(shaped_stft) + 1e-12)) / ratio
    noise = librosa.istft(shaped, hop_length=hop, length=residual.size)
    if noise.shape[0] < residual.size:
        noise = np.pad(noise, (0, residual.size - noise.shape[0]))

    residual_rms = float(np.sqrt(np.mean(residual ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    if noise_rms > 1e-12:
        noise *= residual_rms / noise_rms

    return noise, {
        "enabled": True,
        "construction": "spectrum-shaped noise (S+N)",
        "n_fft": int(n_fft),
        "hop_length": int(hop),
        "band_rms": [
            round(float(np.sqrt(np.mean(smoothed[i] ** 2))), 6)
            for i in range(smoothed.shape[0])
        ],
    }


HIGH_BAND_HZ = 2000.0
HIGH_TRACK_FRACTION = 1.0 / 3.0


def select_tracks_banded(tracks: List[SinusoidalTrack], max_tracks: int) -> List[SinusoidalTrack]:
    """Truncate to ``max_tracks`` with slots reserved for the high band.

    A plain amplitude sort plus ``[:max_tracks]`` structurally deletes the top
    end of the spectrum. Music carries roughly -12 dB/octave of spectral tilt,
    so a 60 Hz fundamental outranks a 6 kHz cymbal component no matter how
    present the cymbal is, and every slot is spent below the tilt line. That is
    what leaves 2.5-5 kHz ~13 dB down on a dense master.

    When the tracker returns no more tracks than the budget the sort is returned
    untouched, so short/quiet material is completely unaffected.
    """
    by_amp = sorted(tracks, key=lambda tr: tr.peak_amplitude, reverse=True)
    if max_tracks <= 0 or len(by_amp) <= max_tracks:
        return by_amp
    n_high = max(1, int(round(max_tracks * HIGH_TRACK_FRACTION)))
    high = [t for t in by_amp if t.mean_frequency > HIGH_BAND_HZ]
    [t for t in by_amp if t.mean_frequency <= HIGH_BAND_HZ]
    reserved = high[:n_high]
    # Fill the remaining slots from every leftover (including high-band tracks
    # beyond the reservation), still ordered by amplitude. Filling only from
    # `rest` would let the reservation cap the result when the population is
    # itself mostly high-band.
    reserved_ids = {id(t) for t in reserved}
    leftover = [t for t in by_amp if id(t) not in reserved_ids]
    chosen = reserved + leftover[: max(0, max_tracks - len(reserved))]
    chosen.sort(key=lambda tr: tr.peak_amplitude, reverse=True)
    return chosen


def _reconstruct_window_task(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Picklable per-window reconstruction worker.

    Windows are disjoint slices of the source, so the caller pastes each result
    into its own region and ``executor.map`` preserves window order -- the
    parallel result is bit-for-bit identical to the serial loop.
    """
    (chunk, sr, n_fft, hop_length, threshold, max_tracks, min_track_frames,
     refine_frequency, min_residual_ratio, seed, glide_tolerance_hz,
     shallow_vibrato_hz, zero_pad_factor, use_lp, phase_mode) = args
    return sinusoidal_reconstruction(
        chunk,
        sr,
        n_fft=n_fft,
        hop_length=hop_length,
        threshold=threshold,
        max_tracks=max_tracks,
        min_track_frames=min_track_frames,
        add_noise_layer=False,
        refine_frequency=refine_frequency,
        min_residual_ratio=min_residual_ratio,
        seed=seed,
        window_s=0.0,
        glide_tolerance_hz=glide_tolerance_hz,
        workers=1,
        shallow_vibrato_hz=shallow_vibrato_hz,
        zero_pad_factor=zero_pad_factor,
        use_lp=use_lp,
        phase_mode=phase_mode,
    )


def _reconstruction_windowed(
    y: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    threshold: float,
    max_tracks: int,
    min_track_frames: int,
    refine_frequency: bool,
    min_residual_ratio: float,
    seed: int,
    window_s: float,
    add_noise_layer: bool,
    glide_tolerance_hz: float = 6.0,
    workers: Optional[int] = None,
    progress: Optional[Callable[[str, float, str], None]] = None,
    shallow_vibrato_hz: Optional[float] = None,
    zero_pad_factor: int = 1,
    use_lp: bool = False,
    phase_mode: str = "integral",
) -> Dict[str, Any]:
    """Run the reconstruction section-by-section.

    The OMP acceptance test works in *energy fractions* of the signal being
    analysed. Over a whole song, a real but short partial contributes almost
    nothing to the total energy, so every fragment fails the test even though
    it genuinely explains its own few milliseconds. Sectioning gives each event
    a local denominator: with a 2.5 s window, a 0.1 s hit competes against 2.5 s
    of energy, not 20 s, and survives. Section boundaries slightly truncate
    partials spanning them, which is priced in by the OMP test.
    """
    n_samples = len(y)
    win = max(int(round(window_s * sr)), 4 * hop_length)
    sin_audio = np.zeros(n_samples, dtype=np.float64)
    fitted: List[Dict[str, Any]] = []
    accepted_tracks: List[SinusoidalTrack] = []
    candidate_count = 0
    pruned_total = 0

    starts: List[int] = []
    tasks: List[Tuple[Any, ...]] = []
    for w_start in range(0, n_samples, win):
        chunk = y[w_start:w_start + win]
        if len(chunk) < 4 * hop_length:
            break
        starts.append(w_start)
        tasks.append((
            chunk, sr, n_fft, hop_length, threshold, max_tracks,
            min_track_frames, refine_frequency, min_residual_ratio,
            seed, glide_tolerance_hz, shallow_vibrato_hz,
            zero_pad_factor, use_lp, phase_mode,
        ))

    n_workers = (
        workers if workers is not None
        else min(8, os.cpu_count() or 1, max(1, len(tasks)))
    )
    subs: List[Dict[str, Any]] = []
    n_tasks = max(1, len(tasks))
    if n_workers > 1 and len(tasks) > 1:
        try:
            from src.res_loop import _get_pool
            # Stream the map so progress is reported as windows complete
            # instead of appearing all at once at the end.
            for wi, sub in enumerate(_get_pool(n_workers).map(
                    _reconstruct_window_task, tasks)):
                subs.append(sub)
                if progress is not None:
                    progress("evidence:windows", (wi + 1) / n_tasks,
                             f"analysis window {wi + 1}/{n_tasks}")
        except Exception:
            subs = []
    if not subs:
        subs = []
        for wi, t in enumerate(tasks):
            subs.append(_reconstruct_window_task(t))
            if progress is not None:
                progress("evidence:windows", (wi + 1) / n_tasks,
                         f"analysis window {wi + 1}/{n_tasks}")

    for w_start, sub in zip(starts, subs):
        off = w_start / sr
        for tr in sub["tracks"]:
            tr.times = [float(v) + off for v in tr.times]
        for p in sub["fitted_parameters"]:
            for key in ("envelope_t0", "start_time", "end_time"):
                p[key] = round(float(p.get(key, 0.0)) + off, 6)
            # The phase was projected against this window's LOCAL time axis
            # (t_axis = arange(n)/sr inside the window). The times above are
            # shifted to the global timeline, but a phase cannot be shifted
            # by adding an offset - it is only meaningful together with the
            # origin it was measured against. Record that origin so the
            # evidence builder can re-reference the phase onto whatever
            # origin the renderer will use.
            p["phase_origin"] = round(float(off), 6)
            # The window's far edge. The analyser renders each partial inside
            # its own window and the result is pasted at the window's start,
            # so a partial's support (its hold plus release) is clipped there.
            # A section-based renderer that lets that tail run past the
            # window renders audio the analyser never produced.
            p["window_end"] = round(min(w_start + win, n_samples) / sr, 6)
            if "trajectory" in p:
                p["trajectory"]["t"] = [
                    round(float(v) + off, 6) for v in p["trajectory"]["t"]
                ]
        sin_audio[w_start:w_start + len(sub["sinusoid_audio"])] = sub["sinusoid_audio"]
        fitted.extend(sub["fitted_parameters"])
        accepted_tracks.extend(sub["tracks"])
        candidate_count += sub["candidate_tracks"]
        pruned_total += sub["pruned_tracks"]

    noise_audio = np.zeros(n_samples, dtype=np.float64)
    noise_meta: Dict[str, Any] = {"enabled": False}
    if add_noise_layer:
        noise_audio, noise_meta = noise_residual_layer(y, sin_audio, sr=sr, seed=seed)

    recon = sin_audio + noise_audio
    ref_e = float(np.sum(y ** 2))
    err_e = float(np.sum((y - recon) ** 2))
    snr_db = 10.0 * np.log10((ref_e + 1e-20) / (err_e + 1e-20))
    std_y = float(np.std(y))
    std_r = float(np.std(recon))
    corr = (
        float(np.corrcoef(y, recon)[0, 1])
        if std_y > 1e-12 and std_r > 1e-12
        else 0.0
    )

    return {
        "audio": recon,
        "sinusoid_audio": sin_audio,
        "noise_audio": noise_audio,
        "tracks": accepted_tracks,
        "model": model_tracks(accepted_tracks, n_samples, sr),
        "fitted_parameters": fitted,
        "track_count": len(fitted),
        "candidate_tracks": candidate_count,
        "pruned_tracks": pruned_total,
        "snr_db": round(snr_db, 3),
        "correlation": round(corr, 6),
        "noise_layer": noise_meta,
        "sr": int(sr),
        "n_samples": int(n_samples),
    }


def _harmonic_glide_track(
    base_track: SinusoidalTrack,
    base_params: Dict[str, Any],
    harmonic: int,
    track_id: int,
) -> Optional[SinusoidalTrack]:
    """Build the phase-locked harmonic ``harmonic`` of a base glide track.

    A glide's spectral ridge is smeared by the modulation, and the smearing
    produces "caustic" fragments at *fixed* frequencies inside the swept
    corridor: those are the modulated partial seen at the stationary points
    of its phase, not independent partials. The clean model is the harmonic
    itself, whose instantaneous frequency is ``m`` times the fundamental's,
    because a modulation of the fundamental scales its depth by ``m``.
    """
    traj = base_params.get("trajectory")
    if not traj:
        return None
    times = [float(v) for v in traj["t"]]
    freqs = [float(v) for v in traj["f_hz"]]
    amps = [float(v) for v in traj["a"]]
    if len(times) < 3 or len(freqs) != len(times) or len(amps) != len(times):
        return None
    out = SinusoidalTrack(
        track_id,
        int(base_track.frame_indices[0]) if base_track.frame_indices else 0,
        {
            "frequency": freqs[0] * harmonic,
            "amplitude": amps[0],
            "phase": 0.0,
        },
        times[0],
    )
    out.times = list(times)
    out.frequencies = [f * harmonic for f in freqs]
    out.amplitudes = list(amps)
    out.phases = [0.0] * len(times)
    out.center_phases = [0.0] * len(times)
    out.frame_indices = list(base_track.frame_indices)
    return out


def _in_glide_corridor(
    params: Dict[str, Any],
    base_params: Dict[str, Any],
    max_duration_ratio: float = 0.5,
    active_duration_s: Optional[float] = None,
) -> bool:
    """Is ``params`` a short fragment inside ``base_params``'s swept corridor?

    The caustic of a modulated partial is the same partial seen at the
    stationary points of its phase: it appears at a *fixed* frequency inside
    the swept corridor and it lives for a fraction of the sweep. It is not
    an independent partial, and once the modulated partial itself is in the
    model the caustic is redundant.
    """
    traj = base_params.get("trajectory")
    if not traj:
        return False
    f_lo = float(min(traj["f_hz"]))
    f_hi = float(max(traj["f_hz"]))
    if f_hi - f_lo <= 1.0:
        return False
    f = float(params.get("frequency", 0.0))
    if not (f_lo <= f <= f_hi):
        return False
    t0 = float(params.get("start_time", 0.0))
    t1 = float(params.get("end_time", 0.0))
    b0 = float(traj["t"][0])
    b1 = float(traj["t"][-1])
    if b1 - b0 <= 0.0:
        return False
    if t0 < b0 - 1e-9 or t1 > b1 + 1e-9:
        return False
    span_dur = t1 - t0
    eff_dur = (
        min(span_dur, float(active_duration_s))
        if active_duration_s is not None
        else span_dur
    )
    return eff_dur <= max_duration_ratio * (b1 - b0)


_SHADOWING_ENABLED = os.environ.get("RES_NO_SHADOW", "") == ""
_HETERODYNE_ENABLED = os.environ.get("RES_NO_HETERODYNE", "") == ""
_EXPAND_UNGATED = os.environ.get("RES_EXPAND_UNGATED", "") != ""


def _expand_harmonic_glides(
    accepted: List[Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float]],
    residual: np.ndarray,
    sr: int,
    n_samples: int,
    min_energy_drop: float,
    stft_half_window_s: float,
    glide_tolerance_hz: float,
    max_harmonic: int = 10,
    max_fundamental_hz: float = 1200.0,
    min_family: int = 3,
    shallow_vibrato_hz: Optional[float] = None,
    phase_mode: str = "integral",
) -> Tuple[
    List[Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float]], int, int
]:
    """Nominate harmonic glides and shadow the caustics they explain.

    Returns the extended acceptance list, the number of accepted harmonic
    glides and the number of shadowed caustic fragments.
    """
    nyquist = sr / 2.0
    # Only a genuine *fundamental* may be expanded. A partial that is
    # itself the m-th harmonic of a lower accepted partial must not spawn a
    # second, overlapping harmonic family: that is what turned a single bass
    # note into 171 partials and 82 of them into overlapping families.
    accepted_freqs = [
        float(pr.get("frequency", 0.0)) for _, pr, _, _ in accepted
        if float(pr.get("frequency", 0.0)) > 0.0
    ]

    def is_harmonic_of_lower(f: float) -> bool:
        for m in range(2, max_harmonic + 1):
            target = f / m
            for other in accepted_freqs:
                if abs(other - target) <= 0.08 * target:
                    return True
        return False

    span_s = n_samples / float(sr)
    min_base_dur_s = min(0.5, 0.35 * span_s)

    glides = [
        (tr, pr, sg)
        for tr, pr, sg, _ in accepted
        if pr.get("model") == "glide" and pr.get("trajectory")
        and (pr.get("trajectory_refined") or _EXPAND_UNGATED)
        and (float(pr.get("end_time", 0.0)) - float(pr.get("start_time", 0.0))) >= min_base_dur_s
        and len(tr.times) >= 8
        and not is_harmonic_of_lower(float(pr.get("frequency", 0.0)))
    ]
    if not glides:
        return accepted, 0, 0

    base_ids = {id(tr) for tr, _, _ in glides}
    corridors: List[Tuple[float, float, float, float]] = []
    base_energy_map: Dict[int, float] = {}
    next_id = 1 + max((int(t.track_id) for t, _, _, _ in accepted), default=0)
    candidates: List[Tuple[SinusoidalTrack, int, SinusoidalTrack, int]] = []
    for base_index, (base_track, base_params, base_sig) in enumerate(glides):
        base_f = float(base_params.get("frequency", 0.0))
        if base_f <= 0.0 or base_f > max_fundamental_hz:
            continue
        traj = base_params["trajectory"]
        f_lo = float(min(traj["f_hz"]))
        f_hi = float(max(traj["f_hz"]))
        b0 = float(traj["t"][0])
        b1 = float(traj["t"][-1])
        base_energy_map[base_index] = float(np.sum(base_sig ** 2))
        for m in range(2, max_harmonic + 1):
            if m * f_hi > 0.95 * nyquist:
                break
            if f_hi - f_lo > 1.0 and b1 > b0:
                corridors.append((m * f_lo, m * f_hi, b0, b1))
            cand = _harmonic_glide_track(base_track, base_params, m, next_id)
            if cand is None:
                continue
            next_id += 1
            candidates.append((base_track, m, cand, base_index))
    if not candidates:
        return accepted, 0, 0

    # Refund corridor suspects into a working residual before fitting harmonic
    # candidates so OMP caustic subtraction does not steal harmonic energy.
    suspects: List[Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float]] = []
    clean_accepted: List[Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float]] = []
    work_residual = residual.copy()
    for item in accepted:
        tr, pr, sg, en = item
        if id(tr) not in base_ids and _SHADOWING_ENABLED and corridors:
            f_p = float(pr.get("frequency", 0.0))
            t0_p = float(pr.get("start_time", 0.0))
            t1_p = float(pr.get("end_time", 0.0))
            if any(
                c_lo <= f_p <= c_hi and t0_p >= b0 - 1e-9 and t1_p <= b1 + 1e-9
                for c_lo, c_hi, b0, b1 in corridors
            ):
                suspects.append(item)
                work_residual = work_residual + sg
                continue
        clean_accepted.append(item)

    scored: List[Tuple[float, int, SinusoidalTrack, Dict[str, Any], np.ndarray, int]] = []
    energy_before_score = float(np.sum(work_residual ** 2))
    for _base_track, m, cand, cand_base in candidates:
        try:
            sig, params = refine_track(
                cand, work_residual, sr, refine_frequency=True,
                stft_half_window_s=stft_half_window_s,
                glide_tolerance_hz=glide_tolerance_hz,
                heterodyne=False,
            )
        except Exception:
            continue
        energy_after = float(np.sum((work_residual - sig) ** 2))
        req_drop = max(min_energy_drop, 1e-4 * base_energy_map.get(cand_base, 0.0))
        if energy_after <= energy_before_score - req_drop:
            scored.append(
                (energy_before_score - energy_after, m, cand, params, sig, cand_base)
            )
    scored.sort(key=lambda item: -item[0])

    accepted_harmonics: List[
        Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float, int]
    ] = []
    for _, _m, cand, params, _sig, base_index in scored:
        try:
            sig, params = refine_track(
                cand, work_residual, sr, refine_frequency=True,
                stft_half_window_s=stft_half_window_s,
                glide_tolerance_hz=glide_tolerance_hz,
                heterodyne=False,
            )
        except Exception:
            continue
        energy_before = float(np.sum(work_residual ** 2))
        work_residual = work_residual - sig
        energy_after = float(np.sum(work_residual ** 2))
        req_drop = max(min_energy_drop, 1e-4 * base_energy_map.get(base_index, 0.0))
        if energy_after > energy_before - req_drop:
            work_residual = work_residual + sig
            continue
        accepted_harmonics.append((cand, params, sig, energy_after, base_index))

    # Parameter-overfit guard: a harmonic *family* is only used when the
    # family is real. One isolated harmonic of a partial that is not a
    # fundamental is a fit to noise, and adding it costs fidelity: measured
    # on the real fixtures it cost 0.035 correlation on dense material. A
    # base that produces a genuine series (three or more harmonics that
    # each explain energy) is a fundamental, and its family is kept.
    family_size: Dict[int, int] = {}
    for _, _, _, _, base_index in accepted_harmonics:
        family_size[base_index] = family_size.get(base_index, 0) + 1
    keep = [
        item for item in accepted_harmonics
        if family_size[item[4]] >= min_family
    ]
    if not keep:
        return accepted, 0, 0

    dropped = len(accepted_harmonics) - len(keep)
    if dropped:
        # Roll the dropped harmonics back into the working residual: they were
        # subtracted while the family was being tested.
        for cand, _params, sig, _, _ in accepted_harmonics:
            if any(item[0] is cand for item in keep):
                continue
            work_residual = work_residual + sig

    kept = list(clean_accepted)
    for cand, params, sig, energy_after, _ in keep:
        kept.append((cand, params, sig, energy_after))

    shadowed = 0
    corridor_bases = [
        pr for _, pr, _, _ in kept
        if pr.get("trajectory")
        and (float(pr.get("end_time", 0.0)) - float(pr.get("start_time", 0.0)))
        >= 0.5 * span_s
    ]
    for tr, pr, orig_sg, _en in suspects:
        if len(tr.times) >= 2:
            dts = np.diff(np.asarray(tr.times, dtype=np.float64))
            hop_est = float(np.min(dts))
            active_dur_s = float(np.sum(dts[dts <= 1.5 * hop_est]))
        else:
            active_dur_s = 0.0
        in_corridor = _SHADOWING_ENABLED and any(
            _in_glide_corridor(pr, bp, active_duration_s=active_dur_s)
            for bp in corridor_bases
        )
        # M1 edge case (Bug A): a pre-expand 'glide' model is NOT proof that a
        # corridor suspect is a caustic. A few contaminated edge frames can
        # push a genuinely stationary tone's freq_spread_hz past the glide
        # gate (especially with use_lp=True / >= 8 frames), and keying the
        # re-test on the PRE-expand model blindly deletes that tone. Every
        # corridor suspect is re-tested against the post-harmonic residual;
        # the post-fit criteria below decide caustic vs independent note.
        # (Blindly shadowing every corridor suspect was measured to lose
        # genuine short stationary tones - DEAD_ENDS M1 iteration 1.)
        # Re-test every suspect against post-harmonic work_residual so
        # genuine independent notes survive while redundant sideband
        # caustics drop.
        try:
            sig2, pr2 = refine_track(
                tr, work_residual, sr, refine_frequency=True,
                stft_half_window_s=stft_half_window_s,
                glide_tolerance_hz=glide_tolerance_hz,
                shallow_vibrato_hz=shallow_vibrato_hz,
                phase_mode=phase_mode,
            )
        except Exception:
            shadowed += 1
            continue
        energy_before = float(np.sum(work_residual ** 2))
        energy_after = float(np.sum((work_residual - sig2) ** 2))
        retained_drop = energy_before - energy_after
        if in_corridor:
            # M1 edge case (Bug B): orig_sg carries the fitted decay tail all
            # the way to end_time + hold_s (up to 1.5 s). sum(orig_sg**2)
            # therefore counts energy OUTSIDE the window refine_track fits,
            # which makes a genuine decaying stationary tone look like it was
            # only half explained and gets it dropped. Compare against the
            # net/masked energy drop inside that same active window instead.
            t0_p = float(pr.get("start_time", 0.0))
            t1_p = float(pr.get("end_time", 0.0))
            pre_start_p = (
                max(0.0, t0_p - stft_half_window_s)
                if stft_half_window_s > 0.0 else t0_p
            )
            s_i = max(0, int(pre_start_p * sr))
            e_i = min(len(orig_sg), int(t1_p * sr) + int(0.25 * sr))
            if e_i - s_i < 64:
                e_i = min(len(orig_sg), s_i + int(0.25 * sr))
            orig_net_drop = float(np.sum(orig_sg[s_i:e_i] ** 2))
            if not (
                pr2.get("model") == "constant"
                and float(pr2.get("projection_gain", 0.0)) >= 0.5
                and (orig_net_drop <= 0.0 or retained_drop >= 0.5 * orig_net_drop)
                and retained_drop >= min_energy_drop
            ):
                shadowed += 1
                continue
        if energy_after <= energy_before - min_energy_drop:
            work_residual = work_residual - sig2
            kept.append((tr, pr2, sig2, energy_after))
        else:
            shadowed += 1

    residual[:] = work_residual
    return kept, len(keep), shadowed


def _heterodyne_refine_glide(
    reference: np.ndarray,
    sr: int,
    times: np.ndarray,
    freqs: np.ndarray,
) -> Optional[np.ndarray]:
    """Recover a glide's true frequency trajectory by de-chirping the signal.

    The STFT peak of a modulated partial is a *smeared* estimate: the
    measured excursion is a fraction of the true one (5.88 Hz measured for a
    20 Hz vibrato), and for the upper harmonics the ridge moves faster than
    the tracker can associate frames, so it shatters into fixed-frequency
    caustics.

    The de-chirp recovers the truth. Multiplying the signal by the
    estimated glide's phase sends that partial to baseband, where the
    phase of the baseband *is* the phase error of the estimate; its
    derivative is the frequency error. The neighbouring partials land at
    +-f_base after the de-chirp, so a low-pass at 0.4*f_base isolates the
    baseband and rejects them.

    Returns the corrected frequency at ``times`` or None when the estimate
    cannot be made.
    """
    n = len(reference)
    if n < 256 or times.size < 4:
        return None
    try:
        from scipy.signal import butter, hilbert, sosfiltfilt
    except Exception:
        return None

    grid = np.arange(n, dtype=np.float64) / sr
    f_interp = np.interp(grid, times, freqs)
    theta = 2.0 * np.pi * np.cumsum(f_interp) / sr
    try:
        analytic = hilbert(reference)
    except Exception:
        return None
    base = analytic * np.exp(-1j * theta)
    nyq = sr / 2.0
    f_base = float(np.median(freqs))
    cutoff = float(min(max(0.1 * f_base, 20.0), 0.45 * nyq))
    try:
        sos = butter(4, cutoff / nyq, btype="low", output="sos")
        # Zero phase: a causal filter delays the baseband, and the delay
        # rotates the measured correction by a phase that grows with the
        # modulation rate - measured as a correlation of +0.06 against the
        # truth where the zero-phase filter reaches +0.92.
        lp = sosfiltfilt(sos, base)
    except Exception:
        return None
    amp = np.abs(lp)
    phase = np.unwrap(np.angle(lp))
    # Differentiate on the sample grid: the frame spacing is ~23 ms and the
    # frequency correction can move by several radians per frame, so a
    # frame-to-frame difference would alias. The sample grid is fine enough.
    corr = np.gradient(phase, 1.0 / sr) / (2.0 * np.pi)
    if not np.all(np.isfinite(corr)):
        return None
    # Where the baseband has no energy the phase is meaningless (the signal
    # fades at the edges of the window); those samples carry noise, not a
    # measurement.
    level = float(np.median(amp))
    if level <= 0.0:
        return None
    good = amp >= 0.5 * level
    if int(np.count_nonzero(good)) < 32:
        return None
    corr = np.where(good, corr, np.nan)
    sample_t = grid[good]
    sample_c = corr[good]
    # Fill the masked span from the valid samples so the correction stays
    # defined over the whole track.
    corr_filled = np.interp(grid, sample_t, sample_c)
    correction = np.interp(times, grid, corr_filled)
    # A correction larger than the estimated excursion is not a refinement,
    # it is a different estimate: reject it rather than corrupt the track.
    span = float(np.max(freqs) - np.min(freqs))
    limit = max(4.0 * span, 40.0)
    if float(np.max(np.abs(correction))) > limit:
        return None
    # A vibrato is a low-frequency oscillation of the frequency, so a genuine
    # correction is concentrated at the low end of the frame-rate band. A
    # contaminated baseband - dense material where the de-chirp picks up
    # neighbouring partials - produces a broadband correction instead, and
    # applying it rotates the track away from the original. Measured on the
    # real fixtures: an unvalidated correction cost 0.045 correlation on
    # dense material.
    centred = correction - float(np.mean(correction))
    energy = float(np.sum(centred ** 2))
    if energy > 0.0:
        spectrum = np.abs(np.fft.rfft(centred)) ** 2
        freqs_axis = np.fft.rfftfreq(len(centred), d=float(np.median(np.diff(times))))
        low = float(np.sum(spectrum[freqs_axis <= 15.0]))
        if low / energy < 0.5:
            return None
    return freqs + correction


def sinusoidal_reconstruction(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 256,
    threshold: float = 0.01,
    max_tracks: int = 400,
    min_track_frames: int = 3,
    add_noise_layer: bool = True,
    refine_frequency: bool = True,
    min_residual_ratio: float = 1e-6,
    seed: int = 0,
    window_s: float = 0.0,
    glide_tolerance_hz: float = 6.0,
    workers: Optional[int] = None,
    progress: Optional[Callable[[str, float, str], None]] = None,
    shallow_vibrato_hz: Optional[float] = None,
    zero_pad_factor: int = 1,
    use_lp: bool = False,
    phase_mode: str = "integral",
) -> Dict[str, Any]:
    """Full analysis/synthesis round trip using the SMS model.

    Returns the reconstructed signal together with the sinusoidal tracks and the
    achieved SNR, so the result can be verified rather than assumed.

    ``window_s`` > 0 analyses section-by-section (see
    :func:`_reconstruction_windowed`); 0 analyses the whole signal at once.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    n_samples = len(y)
    if n_samples == 0:
        return {
            "audio": np.zeros(0),
            "sinusoid_audio": np.zeros(0),
            "noise_audio": np.zeros(0),
            "tracks": [],
            "model": [],
            "fitted_parameters": [],
            "track_count": 0,
            "candidate_tracks": 0,
            "pruned_tracks": 0,
            "snr_db": 0.0,
            "correlation": 0.0,
            "noise_layer": {"enabled": False},
            "sr": int(sr),
            "n_samples": 0,
        }

    if window_s and window_s > 0.0:
        return _reconstruction_windowed(
            y, sr, n_fft=n_fft, hop_length=hop_length, threshold=threshold,
            max_tracks=max_tracks, min_track_frames=min_track_frames,
            refine_frequency=refine_frequency,
            min_residual_ratio=min_residual_ratio, seed=seed,
            window_s=window_s, add_noise_layer=add_noise_layer,
            glide_tolerance_hz=glide_tolerance_hz,
            workers=workers, progress=progress,
            shallow_vibrato_hz=shallow_vibrato_hz,
            zero_pad_factor=zero_pad_factor,
            use_lp=use_lp,
            phase_mode=phase_mode,
        )

    from src.analysis import compute_normalized_stft

    stft_res = compute_normalized_stft(
        y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        zero_pad_factor=zero_pad_factor,
    )
    tracks = track_sinusoids(
        stft_res,
        threshold=threshold,
        min_track_duration_frames=min_track_frames,
        use_lp=use_lp,
    )
    tracks = select_tracks_banded(tracks, max_tracks)

    sin_audio = np.zeros(n_samples, dtype=np.float64)
    fitted: List[Dict[str, Any]] = []
    pruned = 0

    # Accept tracks greedily by residual reduction rather than by a fixed
    # threshold. A fixed floor cannot work across material: on dense music most
    # genuine partials are individually faint (4% of total amplitude here), so
    # thresholding discards real content and leaves a huge residual.
    #
    # Order by candidate strength, then keep a track only if removing the
    # projection from the residual measurably reduces its energy. This is
    # orthogonal matching pursuit over the sinusoidal dictionary, so the
    # coefficients stay jointly optimal and no track can be added that the
    # already-accepted tracks already explain.
    residual = y.copy()
    min_energy_drop = float(min_residual_ratio) * float(np.sum(y ** 2))

    accepted: List[Tuple[SinusoidalTrack, Dict[str, Any], np.ndarray, float]] = []
    for track in tracks:
        sig, params = refine_track(
            track, residual, sr, refine_frequency=refine_frequency,
            stft_half_window_s=(n_fft / 2.0) / sr,
            glide_tolerance_hz=glide_tolerance_hz,
            shallow_vibrato_hz=shallow_vibrato_hz,
            phase_mode=phase_mode,
        )
        energy_before = float(np.sum(residual ** 2))
        residual = residual - sig
        energy_after = float(np.sum(residual ** 2))
        if energy_after > energy_before - min_energy_drop:
            residual = residual + sig
            pruned += 1
            continue
        accepted.append((track, params, sig, energy_after))

    accepted.sort(key=lambda item: item[3])

    # A glide's ridge is smeared by its own modulation, and the smearing
    # breaks the ridge into fixed-frequency caustic fragments inside the
    # swept corridor. Those fragments are not independent partials, so a
    # plain OMP over the smeared ridge either accepts a swarm of them or
    # accepts none and loses the partial. Model the harmonic instead: its
    # instantaneous frequency is m times the fundamental's, and it explains
    # the smeared energy in one piece. The caustics it explains are then
    # shadowed.
    accepted, harmonics_accepted, shadowed = _expand_harmonic_glides(
        accepted, residual, sr, n_samples, min_energy_drop,
        stft_half_window_s=(n_fft / 2.0) / sr,
        glide_tolerance_hz=glide_tolerance_hz,
        shallow_vibrato_hz=shallow_vibrato_hz,
        phase_mode=phase_mode,
    )
    pruned += shadowed

    accepted_tracks: List[SinusoidalTrack] = []
    for track, params, sig, _ in accepted:
        sin_audio += sig
        fitted.append(params)
        accepted_tracks.append(track)


    noise_audio = np.zeros(n_samples, dtype=np.float64)
    noise_meta: Dict[str, Any] = {"enabled": False}
    if add_noise_layer:
        noise_audio, noise_meta = noise_residual_layer(
            y, sin_audio, sr=sr, seed=seed
        )

    recon = sin_audio + noise_audio

    ref_e = float(np.sum(y ** 2))
    err_e = float(np.sum((y - recon) ** 2))
    snr_db = 10.0 * np.log10((ref_e + 1e-20) / (err_e + 1e-20))
    std_y = float(np.std(y))
    std_r = float(np.std(recon))
    corr = (
        float(np.corrcoef(y, recon)[0, 1])
        if std_y > 1e-12 and std_r > 1e-12
        else 0.0
    )

    return {
        "audio": recon,
        "sinusoid_audio": sin_audio,
        "noise_audio": noise_audio,
        "tracks": accepted_tracks,
        # The model must describe what synthesis actually uses: candidates OMP
        # pruned carry no fitted parameters, so listing them would overstate it.
        "model": model_tracks(accepted_tracks, n_samples, sr),
        "fitted_parameters": fitted,
        "track_count": len(fitted),
        "candidate_tracks": len(tracks),
        "pruned_tracks": pruned,
        "snr_db": round(snr_db, 3),
        "correlation": round(corr, 6),
        "noise_layer": noise_meta,
        "sr": int(sr),
        "n_samples": int(n_samples),
    }


__all__ = [
    "model_tracks",
    "noise_residual_layer",
    "refine_track",
    "sinusoidal_reconstruction",
    "synthesize_track",
    "synthesize_tracks",
]