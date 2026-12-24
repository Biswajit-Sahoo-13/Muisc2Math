"""RES hypothesis bank (v2): multiple equation classes compete per section.

Class A, ``damped_cosine``, is the verified v1 state: independent SMS partials
refitted by the greedy coordinate lifter (matching pursuit over continuous
damped-cosine atoms, Mallat & Zhang 1993).

Class B, ``harmonic_string``, nominates *whole notes*: partials locked to the
inharmonicity relation f_m = m*F0*sqrt(1 + B*m^2) (Valette & Cuesta string
stiffness; see arXiv 2409.06513 for the modern neural wrapper), with
per-partial decay optionally consolidated into the linear Valette-Cuesta
damping law sigma_m = a + b*f_m. Note candidates come from the section
*residual* via a Klapuri-style harmonic-sum salience scan (ISMIR 2006), so the
class only sees fundamentals the current state already fails to explain.

The tournament is additive and monotone: a candidate is accepted only when
appending its partials strictly decreases the section residual energy - the
same optimality criterion the class A lifter enforces per atom. Every
candidate, accepted or not, is recorded under ``section["hypothesis_bank"]``
for the audit trail; the ledger stays the honest transcript.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import os

import numpy as np
import scipy.linalg
import scipy.signal
from scipy.optimize import minimize_scalar

from src.res_percussive import (
    broadband_envelope,
    resonant_burst_hypothesis,
    spectral_log_distance,
)
from src.res_synthesis import (
    _corr,
    _render_partial,
    _support_mask,
    shape_noise_spectrum,
)

_E_REL_MARGIN = 1e-6  # relative residual-energy improvement to accept
# The exciter: the broadband strike that excites a percussive hit's
# modes. Off by default. A broadband component cannot be judged by a
# waveform error, so switching it on changes what the bank optimises
# and the published numbers have to be re-measured before it ships.
_EXCITER_ENABLED = os.environ.get("M2M_EXCITER", "0") == "1"
# F8: smooth overlapping ERB/Bark noise with short-time envelopes. Flag-gated
# so the committed scoreboard physics (which predates this recipe) are not
# moved; the Practical/Research song-graph modes switch it on explicitly.
def _exciter_enabled() -> bool:
    """Resolve M2M_EXCITER at call time so modes can toggle percussive exciters."""
    return _EXCITER_ENABLED or os.environ.get("M2M_EXCITER", "0") == "1"


def _erb_noise_enabled() -> bool:
    return os.environ.get("M2M_ERB_NOISE", "0") == "1"

_NOISE_K = 4.0  # overfit guard: expected drop from p random params ~ p*sigma^2

# Whether a class-B (harmonic string) note is one-sided, i.e. silent before
# its envelope anchor. The documented model is one-sided
# (``A * u(x - x0) * exp(-lam*(x - x0)) * cos(...)``), and the alternative
# plays a note fitted at t0 = t_mid at full amplitude through the first half
# of the section. Measured on the mix_lost ledger: the bank notes carried up
# to 99.6% of their energy before their onset.
_BANK_NOTE_ONE_SIDED = True

# Gate for the stochastic classes. A clean 808 reads SFM ~0.000 and ZCR ~0.006;
# a hiss/air residual reads ZCR 0.08-0.15 on real stems. Whole-spectrum SFM is
# kept as an alternative trigger because a pure white-noise residual does read
# high, but it can never be the primary detector (see tournament_section).
_LPC_MIN_SFM = 0.20
_LPC_MIN_ZCR = 0.07

# Lowest fundamental the bank will nominate. 808 sub-bass lives at 40-60 Hz,
# so a floor of 55 Hz excluded the single most common bass register.
_F0_MIN_HZ = 30.0


def acceptance_margin(
    e_y: float, cur_err: float, param_count: int, n: int
) -> float:
    """Accept only when the gain clearly beats noise-chasing.

    Fitting p free parameters to a white residual reduces its sum of squares
    by ~p * sigma^2 on average, so a candidate must deliver strictly more than
    ``k * p/n`` of the current residual (plus a small relative floor) before
    the tournament accepts it. This keeps the ledger free of pseudo-notes.
    """
    base = _E_REL_MARGIN * e_y + 1e-12
    overfit = _NOISE_K * max(param_count, 0) / float(n) * cur_err
    return base + overfit


def spectral_flatness(x: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Spectral Flatness Measure (SFM / Wiener Entropy).

    Near 0.0 for pure tones / sinusoids; near 1.0 for white noise / unvoiced speech.
    """
    if len(x) < 8:
        return 0.0
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft(x * w)) ** 2 + eps
    geo = np.exp(np.mean(np.log(p)))
    arith = np.mean(p)
    return float(geo / max(arith, eps))


def band_spectral_flatness(
    x: np.ndarray,
    sr: int,
    f_lo: float = 3000.0,
    f_hi: float | None = None,
    eps: float = 1e-12,
) -> float:
    """Spectral flatness measured over one frequency band only.

    Whole-spectrum SFM is the wrong detector for sibilance. A vocal "s" is
    band-limited noise: its spectrum is near-zero below ~3 kHz, which drives
    the geometric mean to zero and pins whole-spectrum SFM at ~0 regardless of
    how noisy the fricative actually is. Measuring flatness inside the band
    where sibilance and cymbals live asks the right question - is *this band*
    noise-like - and separates unvoiced fricatives from tonal content.
    """
    if len(x) < 8:
        return 0.0
    hi = f_hi if f_hi is not None else (sr / 2.0)
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft(x * w)) ** 2 + eps
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    sel = (freqs >= f_lo) & (freqs <= hi)
    band = p[sel]
    if band.size < 4:
        return 0.0
    # An empty band is perfectly "flat" (a constant eps floor) and would invert
    # the gate: band-limited tonal content has no high-band energy at all, so
    # without this guard every pure tone reads as maximum flatness.
    band_e = float(np.sum(band) - band.size * eps)
    total_e = float(np.sum(p) - p.size * eps)
    if band_e <= 1e-18 or band_e <= 1e-4 * max(total_e, 1e-18):
        return 0.0
    geo = np.exp(np.mean(np.log(band)))
    arith = np.mean(band)
    return float(geo / max(arith, eps))


def zero_crossing_rate(x: np.ndarray) -> float:
    """Compute Zero-Crossing Rate (ZCR) of a signal."""
    if len(x) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(x)))))


def section_lsd(
    target: np.ndarray,
    recon: np.ndarray,
    n_fft: int = 512,
    eps: float = 1e-12,
) -> float:
    """Compute Log-Spectral Distance (LSD in dB) between target and reconstruction."""
    n = len(target)
    if n < 32:
        return 0.0
    win_len = min(n_fft, n)
    w = np.hanning(win_len)
    if n <= win_len:
        s_t = np.abs(np.fft.rfft(target[:win_len] * w))
        s_r = np.abs(np.fft.rfft(recon[:win_len] * w))
        log_t = np.maximum(20.0 * np.log10(s_t + eps), -80.0)
        log_r = np.maximum(20.0 * np.log10(s_r + eps), -80.0)
        return float(np.sqrt(np.mean((log_t - log_r) ** 2)))

    hop = win_len // 2
    n_frames = max(1, (n - win_len) // hop + 1)
    frame_lsds = []
    for f in range(n_frames):
        start = f * hop
        end = start + win_len
        s_t = np.abs(np.fft.rfft(target[start:end] * w))
        s_r = np.abs(np.fft.rfft(recon[start:end] * w))
        log_t = np.maximum(20.0 * np.log10(s_t + eps), -80.0)
        log_r = np.maximum(20.0 * np.log10(s_r + eps), -80.0)
        frame_lsds.append(np.sqrt(np.mean((log_t - log_r) ** 2)))
    return float(np.mean(frame_lsds))


# ----------------------------------------------------------------------
# Evidence channel: harmonic-sum salience (Klapuri 2006, simplified)
# ----------------------------------------------------------------------

def _hann_mag(x: np.ndarray) -> np.ndarray:
    w = np.hanning(x.size)
    return np.abs(np.fft.rfft(x * w))


def _f_grid() -> np.ndarray:
    # The grid used to start at 55 Hz, which put the whole 808 sub-bass
    # register (40-60 Hz) out of reach of the harmonic-string class: a
    # section whose only unmodelled content is a 45 Hz 808 produced zero
    # bank candidates.
    #
    # The 55-500 Hz part is kept point-for-point identical to the old grid on
    # purpose. Rescaling the whole grid also rescales its spacing, which
    # changes the salience ranking and therefore every nomination - measured
    # on the drums stem, a uniform 30-500 Hz grid displaced good class-B
    # notes and percussive bundles and cost 0.021 correlation. Adding a
    # separate sub-bass segment leaves everything above 55 Hz untouched.
    upper = np.geomspace(55.0, 500.0, 221)
    lower = np.geomspace(_F0_MIN_HZ, 55.0, 41)[:-1]
    return np.concatenate([lower, upper])


def f0_candidates(
    target: np.ndarray,
    sr: int,
    k: int = 2,
    M: int = 8,
) -> List[float]:
    """Top-k fundamental candidates for a residual via harmonic summation.

    salience(f) = sum_m |X_(m*f)| for m = 1..M; each coarse top bin is refined
    by a +-2 Hz bounded search. ``k`` caps how many notes get nominated.

    Polyphony upgrade (Klapuri's iterative estimation-cancellation): after the
    best f0 is found, its harmonic comb is notched out of the spectrum and the
    scan runs again, so a second instrument no longer disappears behind the
    first one's shared bins.
    """
    n = len(target)
    if n < 64:
        return []
    mag = _hann_mag(target)
    bins = np.fft.rfftfreq(n, 1.0 / sr)
    nyq_lo = 0.92 * sr / 2.0

    def salience(f: float, spectra: np.ndarray) -> float:
        """Harmonic-sum salience with 1/m weights (Klapuri 2006).

        Weighting demands the strong bins sit at LOW harmonic indices of the
        candidate, which is what separates a true fundamental from a
        subharmonic that merely samples its neighbors' strong bins.
        """
        m_max = min(M, max(1, int(np.floor(nyq_lo / max(f, 1e-6)))))
        freqs = f * np.arange(1, m_max + 1)
        keep = freqs <= nyq_lo
        if not np.any(keep):
            return 0.0
        freqs = freqs[keep]
        idx = np.searchsorted(bins, freqs)
        wts = 1.0 / np.arange(1, m_max + 1)[keep]
        return float(np.sum(wts * spectra[np.clip(idx, 0, spectra.size - 1)]))

    def refined_top(spectra: np.ndarray, take: int = 4) -> List[Tuple[float, float]]:
        grid = _f_grid()
        svals = np.array([salience(f, spectra) for f in grid])
        if not np.any(svals > 0):
            return []
        order = np.argsort(svals)[::-1]
        out: List[Tuple[float, float]] = []
        seen: List[float] = []
        for g in order[:8]:
            f0 = float(grid[g])
            if svals[g] <= 0:
                continue
            lo, hi = max(_F0_MIN_HZ, f0 - 2.0), f0 + 2.0
            try:
                res = minimize_scalar(
                    lambda fv: -salience(fv, spectra),
                    bounds=(lo, hi), method="bounded",
                )
                if res.success:
                    cand = float(res.x)
                    if salience(cand, spectra) >= salience(f0, spectra):
                        f0 = cand
            except Exception:
                pass
            if any(abs(f0 - s) < 0.015 * max(f0, s) for s in seen):
                continue
            seen.append(f0)
            out.append((f0, salience(f0, spectra)))
        out.sort(key=lambda p: p[1], reverse=True)
        return out[:take]

    first = refined_top(mag, take=4)
    if not first:
        return []
    merged = list(first)

    def even_fraction(f: float, spectra: np.ndarray) -> float:
        """Fraction of a candidate's salience carried by its even harmonics.

        A subharmonic q*f0 has no odd partials of its own: all its weight
        sits on bins that are multiples of 2f. Klapuri's voicing check - a
        near-total even fraction means f is really a subharmonic of 2f.
        """
        tot = salience(f, spectra)
        if tot <= 0:
            return 0.0
        m_max = min(M // 2, max(1, int(np.floor(nyq_lo / max(f, 1e-6)) // 2)))
        evn = 0.0
        for m in range(1, m_max + 1):
            bin_i = int(np.searchsorted(bins, f * 2.0 * m))
            if bin_i < spectra.size and bins[bin_i] <= nyq_lo:
                evn += float(spectra[bin_i]) / (2.0 * m)
        return evn / tot

    def veto_subharmonics(cands: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        voiced = [(f0, s, even_fraction(f0, mag)) for f0, s in cands]
        passing = [
            (f0, s) for f0, s, frac in voiced
            if frac < 0.70 or salience(2.0 * f0, mag) < 0.75 * s
        ]
        return passing if passing else cands

    merged = veto_subharmonics(merged)
    if len(merged) >= 2 and k > 1:
        # Cancel pass: notch the best note's comb out of the spectrum.
        f0_best = merged[0][0]
        mag2 = mag.copy()
        for m in range(1, M + 1):
            fc = f0_best * m
            if fc >= nyq_lo:
                break
            bi = int(np.searchsorted(bins, fc))
            lo, hi = max(0, bi - 3), min(mag2.size, bi + 4)
            depth = float(np.max(mag2[lo:hi])) if hi > lo else 0.0
            if depth > 0:
                mag2[lo:hi] -= depth  # zero the local peak, keep the floor
        freqs_all = np.fft.rfftfreq(n, 1.0 / sr)
        mask = freqs_all <= nyq_lo
        second = refined_top(mag2 * mask, take=3)
        for f0, s in second:
            if any(abs(f0 - s0) < 0.015 * max(f0, s0) for s0, _ in merged):
                continue
            merged.append((f0, s))
        merged = veto_subharmonics(merged)
    merged.sort(key=lambda p: p[1], reverse=True)
    if not merged:
        return []
    s_best = merged[0][1]
    return [f0 for f0, s in merged[: max(1, k)] if s >= 0.2 * s_best]


# ----------------------------------------------------------------------
# Class B: inharmonic string bank (Valette & Cuesta via arXiv 2409.06513)
# ----------------------------------------------------------------------

def freq_m(f0: float, B: float, m: int) -> float:
    """Inharmonic partial frequency f_m = m*F0*sqrt(1 + B*m^2)."""
    return m * f0 * float(np.sqrt(1.0 + B * m * m))


def _masked_proj_basis(
    t: np.ndarray,
    t_fit: np.ndarray,
    t0: float,
    f: float,
    lam: float,
    start: float,
    end: float,
    stft_half_window_s: float,
    unit_step: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Basis matching _render_partial exactly: masked damped (cos, sin).

    ``start``/``end`` must be the PARTIAL's own support, not the section's:
    a percussive mode is fitted over its 180 ms window but would otherwise be
    projected as if it sounded for the whole section.
    """
    env = np.exp(-lam * np.maximum(t - t0, 0.0))
    if unit_step:
        env = np.where(t >= t0, env, 0.0)
    ang = 2.0 * np.pi * f * t_fit
    mask = _support_mask(t, start, end, lam, 1.0, stft_half_window_s)
    return env * mask * np.cos(ang), env * mask * np.sin(ang)


def _variant_partial(
    amp: float,
    lam: float,
    t0: float,
    f: float,
    ph: float,
    f0: float,
    m: int,
    sec_start: float,
    sec_end: float,
) -> Dict[str, Any]:
    return {
        "amplitude": round(amp, 6),
        "envelope_decay": round(lam, 6),
        "envelope_t0": round(t0, 6),
        "frequency": round(f, 6),
        "phase": round(ph, 6),
        "model": "damped",
        # The note must not sound before its own onset. The grid search tries
        # both the section start and the section midpoint, and start_time was
        # the section start - so a note fitted at t0 = t_mid played at FULL
        # amplitude through the whole first half of the section, with the
        # decay only starting at t0. Measured on the mix_lost ledger: 114 of
        # 187 deterministic non-glide partials emitted more than 30% of their
        # energy before their onset, the worst at 99.6%. Bounding start_time
        # to the onset is sufficient - the support mask's half-window attack
        # ramp then covers only the half window before it, which is a musical
        # attack and not a pre-onset error. An explicit unit step on top of
        # that was measured to be redundant (0.00% pre-onset either way).
        "start_time": round(max(sec_start, t0), 6),
        "end_time": round(sec_end, 6),
        "m": int(m),
        "note_group": round(f0, 3),
    }


def _variant_render(
    partials: List[Dict[str, Any]],
    t: np.ndarray,
    t_fit: np.ndarray,
    sec_start: float,
    sec_end: float,
    stft_half_window_s: float,
) -> np.ndarray:
    out = np.zeros(t.size)
    for p in partials:
        a = float(p["amplitude"])
        lam = float(p["envelope_decay"])
        t0 = float(p["envelope_t0"])
        f = float(p["frequency"])
        ph = float(p["phase"])
        env = a * np.exp(-lam * np.maximum(t - t0, 0.0))
        if p.get("unit_step"):
            env = np.where(t >= t0, env, 0.0)
        ang = 2.0 * np.pi * f * t_fit - ph
        # The projection basis must use the SAME support the renderer will
        # use, or the fitted coefficients describe a different signal.
        mask = _support_mask(
            t, float(p.get("start_time", sec_start)),
            float(p.get("end_time", sec_end)), lam, a, stft_half_window_s
        )
        out += env * np.cos(ang) * mask
    return out


class _Variant:
    """One concrete class-B hypothesis candidate."""

    def __init__(
        self,
        partials: List[Dict[str, Any]],
        err: float,
        param_count: int,
        B: float,
        f0: float,
        t0: float,
        vc_lock: bool = False,
        sigma_a: float = 0.0,
        sigma_b: float = 0.0,
    ) -> None:
        self.partials = partials
        self.err = err
        self.param_count = param_count
        self.B = B
        self.f0 = f0
        self.t0 = t0
        self.vc_lock = vc_lock
        self.sigma_a = sigma_a
        self.sigma_b = sigma_b

    def as_record(self, m_count: int, accepted: bool, err_before: float) -> Dict[str, Any]:
        return {
            "class": "harmonic_string",
            "f0": round(self.f0, 4),
            "B": round(self.B, 8),
            "m_count": int(m_count),
            "param_count": int(self.param_count),
            "vc_lock": bool(self.vc_lock),
            "sigma_a": round(self.sigma_a, 6) if self.vc_lock else None,
            "sigma_b": round(self.sigma_b, 6) if self.vc_lock else None,
            "t0": round(self.t0, 6),
            "residual_before": round(err_before, 3),
            "residual_after": round(self.err, 3),
            "accepted": bool(accepted),
        }


def _masked_env(
    t: np.ndarray,
    t0: float,
    decay: float,
    support_start: float,
    support_end: float,
    stft_half_window_s: float,
    unit_step: bool = False,
) -> np.ndarray:
    """Envelope * support mask, independent of carrier frequency."""
    env = np.exp(-decay * np.maximum(t - t0, 0.0))
    if unit_step:
        env = np.where(t >= t0, env, 0.0)
    mask = _support_mask(t, support_start, support_end, decay, 1.0, stft_half_window_s)
    return env * mask


def _fit_candidate(
    target: np.ndarray,
    t: np.ndarray,
    t_fit: np.ndarray,
    f0: float,
    B: float,
    t0: float,
    m_cap: int,
    sec_start: float,
    sec_end: float,
    stft_half_window_s: float,
    decay_grid: Sequence[float],
    sr: int,
) -> _Variant:
    """Fit one (f0, B, t0) note: per-harmonic masked projection per decay.

    For each harmonic m the (amplitude, phase) is projected onto the masked
    damped basis at every candidate decay; the best decay survives. Harmonics
    above the Nyquist margin and near-silent amplitudes are dropped, then the
    joint render error of the surviving set is measured with the renderer's
    own math, so candidate scores are directly comparable with the section's
    actual residual.
    """
    partials: List[Dict[str, Any]] = []
    nyq = 0.98 * sr / 2.0
    sup_start = max(sec_start, t0)
    # Envelope * support mask depends ONLY on (t0, decay), not harmonic index m;
    # precomputing it once per decay cuts array allocations inside Class B by ~14x.
    env_by_lam = {
        float(lam): _masked_env(t, t0, float(lam), sup_start, sec_end, stft_half_window_s)
        for lam in decay_grid
    }
    target_e = float(np.dot(target, target))
    two_pi = 2.0 * np.pi
    for m in range(1, m_cap + 1):
        f = freq_m(f0, B, m)
        if f >= nyq:
            break
        best: Optional[Tuple[float, float, float, float]] = None
        ang = two_pi * f * t_fit
        cos_ang = np.cos(ang)
        sin_ang = np.sin(ang)
        for lam in decay_grid:
            em = env_by_lam[float(lam)]
            c = em * cos_ang
            s = em * sin_ang
            base = float(np.dot(c, c) + np.dot(s, s))
            if base <= 1e-18:
                continue
            cc = float(np.dot(c, target)) / base
            ss = float(np.dot(s, target)) / base
            err = max(0.0, target_e - (cc * cc + ss * ss) * base)
            if best is None or err < best[0]:
                best = (err, float(lam), cc, ss)
        if best is None:
            continue
        _, lam_best, cc, ss = best
        a = float(np.hypot(cc, ss))
        ph = float(np.arctan2(ss, cc))
        if a > 0.0:
            partials.append(
                _variant_partial(a, lam_best, t0, f, ph, f0, m, sec_start, sec_end)
            )
    if not partials:
        return _Variant([], target_e, 0, B, f0, t0)
    a_max = max(float(p["amplitude"]) for p in partials)
    keep = [
        p for p in partials
        if float(p["amplitude"]) >= max(1e-4, 0.02 * a_max)
    ]
    if not keep:
        return _Variant([], target_e, 0, B, f0, t0)
    param_count = 2 + 3 * len(keep)  # f0, B + per-harmonic (a, ph, lam)
    sig = _variant_render(keep, t, t_fit, sec_start, sec_end, stft_half_window_s)
    err = float(np.sum((target - sig) ** 2))
    return _Variant(keep, err, param_count, B, f0, t0)


def _vc_lock(
    variant: _Variant,
    target: np.ndarray,
    t: np.ndarray,
    t_fit: np.ndarray,
    sec_start: float,
    sec_end: float,
    stft_half_window_s: float,
    e_rel_tol: float,
) -> _Variant:
    """Valeta-Cuesta lock: sigma_m = a + b*f_m, refit (a, ph) at locked decay.

    Physically the per-partial damping of a string note rises with partial
    frequency; when the decays follow that linear law (tight fit, nonnegative
    slope) the locked variant costs 2K+4 parameters instead of 3K+2. The lock
    is adopted when its error is no more than ``e_rel_tol`` worse than the
    free fit's - parsimony at (near) equal measured error.
    """
    k = len(variant.partials)
    if k < 3:
        return variant
    lam_s = np.array(
        [float(p["envelope_decay"]) for p in variant.partials], dtype=np.float64
    )
    f_s = np.array(
        [float(p["frequency"]) for p in variant.partials], dtype=np.float64
    )
    A = np.column_stack((np.ones_like(f_s), f_s))
    coef, *_ = np.linalg.lstsq(A, lam_s, rcond=None)
    a0, b0 = float(coef[0]), float(coef[1])
    denom = float(np.sum((lam_s - float(np.mean(lam_s))) ** 2))
    if not np.all(np.isfinite(np.array([a0, b0]))) or b0 < 0.0 or denom <= 1e-18:
        return variant
    fit_res = float(np.sum((lam_s - np.maximum(A @ np.array([a0, b0]), 0.0)) ** 2))
    if fit_res > 0.50 * denom:
        return variant
    locked: List[Dict[str, Any]] = []
    fitted: List[Tuple[float, Dict[str, Any]]] = []
    for p in variant.partials:
        f = float(p["frequency"])
        lam_lock = max(a0 + b0 * f, 0.0)
        c, s = _masked_proj_basis(
            t, t_fit, float(p["envelope_t0"]), f, lam_lock,
            max(sec_start, float(p["envelope_t0"])), sec_end,
            stft_half_window_s,
        )
        base = float(np.sum(np.square(c)) + np.sum(np.square(s)))
        if base <= 1e-18:
            return variant
        cc = float(np.dot(c, target)) / base
        ss = float(np.dot(s, target)) / base
        a = float(np.hypot(cc, ss))
        ph = float(np.arctan2(ss, cc))
        if a > 0.0:
            fitted.append((
                a,
                _variant_partial(
                    a, lam_lock, float(p["envelope_t0"]), f, ph,
                    variant.f0, int(p.get("m", 1)), sec_start, sec_end,
                ),
            ))
    if len(fitted) < max(3, k - 1):
        return variant
    a_max = max(a for a, _ in fitted)
    fitted = [(a, q) for a, q in fitted if a >= max(1e-4, 0.02 * a_max)]
    if len(fitted) < max(3, k - 1) or not fitted:
        return variant
    locked = [q for _, q in fitted]
    sig = _variant_render(locked, t, t_fit, sec_start, sec_end, stft_half_window_s)
    err = float(np.sum((target - sig) ** 2))
    if err <= variant.err + e_rel_tol * max(variant.err, 1.0):
        return _Variant(
            locked, err, 2 + 2 * len(locked) + 2, variant.B, variant.f0,
            variant.t0, vc_lock=True, sigma_a=a0, sigma_b=b0,
        )
    return variant


def harmonic_string_hypothesis(
    target: np.ndarray,
    sr: int,
    start_sample: int,
    stft_half_window_s: float,
    f0: float,
    lam_hint: float = 1.0,
    onset_align: bool = False,
) -> _Variant:
    """Best class-B note candidate for ``target`` at fundamental ``f0``.

    Searches the small grids (B, note-onset t0, shared-decay scalings),
    consolidates per harmonic, then tries the Valette-Cuesta damping lock.
    ``target`` is the section residual the note must explain. With
    ``onset_align=True``, adds spectral-flux onset peaks so notes starting at
    arbitrary beats align at their true attack rather than only 0%/50%.
    """
    n = target.size
    t = (np.arange(n, dtype=np.float64) + start_sample) / sr
    t_fit = np.arange(n, dtype=np.float64) / sr
    sec_start = start_sample / sr
    sec_end = (start_sample + n) / sr
    nyq = 0.95 * sr / 2.0
    m_cap = min(14, max(1, int(nyq / max(f0, 1e-6))))
    lam0 = float(lam_hint) if lam_hint > 0.0 else 1.0
    decay_grid = tuple(sorted({0.0, 0.5 * lam0, lam0, 2.0 * lam0}))
    t_mid = sec_start + 0.5 * (sec_end - sec_start)
    t0_cands: List[float] = [sec_start, t_mid]
    if onset_align:
        for h in detect_hits(target, sr, start_sample, k=2):
            ht = float(h) / sr
            if sec_start + 0.03 <= ht <= sec_end - 0.08:
                if all(abs(ht - c) > 0.04 for c in t0_cands):
                    t0_cands.append(ht)
    best: Optional[_Variant] = None
    for t0 in t0_cands:
        for b in (0.0, 1e-4, 1e-3):
            vari = _fit_candidate(
                target, t, t_fit, f0, b, t0, m_cap, sec_start, sec_end,
                stft_half_window_s, decay_grid, sr,
            )
            if best is None or vari.err < best.err:
                best = vari
    if best is None or not best.partials:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, f0, sec_start)
    locked = _vc_lock(
        best, target, t, t_fit, sec_start, sec_end, stft_half_window_s, 1e-3
    )
    return locked if locked.vc_lock else best


# ----------------------------------------------------------------------
# Class C: percussive bundle (Serra & Smith 1990 sines+transients insight)
# ----------------------------------------------------------------------

def detect_hits(
    resid: np.ndarray,
    sr: int,
    start_sample: int,
    k: int = 2,
    n_fft: int = 1024,
    hop: int = 256,
) -> List[int]:
    """Transients in a residual: spectral-flux onset peaks (Bello et al. 2005).

    Returns at most ``k`` hit positions (absolute sample offsets), at least
    60 ms apart, ordered weakest-first is *not* guaranteed - strongest first.
    """
    n = len(resid)
    if n < n_fft:
        return []
    frames = 1 + (n - n_fft) // hop
    if frames < 4:
        return []
    w = np.hanning(n_fft)
    env = np.zeros(frames - 1)
    prev = None
    for f in range(frames):
        seg = resid[f * hop:f * hop + n_fft]
        mag = np.abs(np.fft.rfft(seg * w))
        if prev is not None:
            env[f - 1] = float(np.sum(np.maximum(mag - prev, 0.0)))
        prev = mag
    if float(np.max(env)) <= 0:
        return []
    peak_idx = [
        i for i in range(1, env.size - 1)
        if env[i] > env[i - 1] and env[i] >= env[i + 1]
    ]
    if not peak_idx:
        return []
    peak_idx.sort(key=lambda i: -float(env[i]))
    # Adaptive threshold: hits must stand out from the flux floor.
    med = float(np.median(env))
    q90 = float(np.quantile(env, 0.9)) if env.size else med
    if q90 <= 0:
        return []
    thr = min(max(3.0 * med, 0.35 * q90), q90)
    step, wlen = 64, 128

    def onset_fine(sample: int) -> int:
        """Center the onset on the energy rise the flux peak came from.

        Frame-hop granularity puts the estimate a hop-window early; the
        energy-rise scan on a 64-sample step pulls it within a few ms.
        """
        lo = max(0, sample - n_fft // 4)
        hi = min(n - wlen, sample + n_fft // 2)
        if hi - lo < 4 * step:
            return sample
        e = np.array([
            float(np.sum(resid[s:s + wlen] ** 2))
            for s in range(lo, hi, step)
        ])
        if float(e.max()) <= 0.0:
            return sample
        rise = e[1:] - e[:-1]
        j = int(np.argmax(rise))
        return lo + step * (j + 1) + wlen // 2

    chosen: List[int] = []
    for i in peak_idx:
        if env[i] < thr:
            break
        sample = onset_fine((i + 1) * hop)
        if any(abs(sample - s) < 0.06 * sr for s in chosen):
            continue
        if len(chosen) >= k:
            break
        chosen.append(sample)
    return [start_sample + s for s in chosen]


def percussive_bundle(
    target: np.ndarray,
    sr: int,
    start_sample: int,
    stft_half_window_s: float,
    hit_sample: int,
    window_s: float = 0.18,
    band_lo: float = 45.0,
    max_modes: int = 6,
) -> _Variant:
    """One transient hit as a bundle of fast-decay damped modes.

    Physically a percussion hit IS a set of quickly-dying modes, so the class
    reuses the damped-cosine atom with short support [hit, hit+window] and a
    fast-decay grid - zero new render machinery, existing equation form.
    ``target`` is the residual the hit must explain.
    """
    n = target.size
    hit = int(hit_sample) - int(start_sample)
    hit_t = hit_sample / sr
    if hit < 0 or hit >= n:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit_t)
    span = int(min(window_s * sr, max(n - hit, 0)))
    if span < 128:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit_t)
    t_attack = max(int(0.06 * sr), 512)
    span_atk = min(t_attack, span)
    # Difference spectrum: sustained partials appear in both the attack and
    # the pre-hit window, so subtracting them exposes what actually *began*
    # at the hit (Serra & Smith's transient argument, in one line of DSP).
    atk = target[hit:hit + span_atk]
    pre_lo = max(0, hit - span_atk)
    pre = target[pre_lo:hit]
    L = atk.size
    atk_p = np.zeros(L)
    atk_p[:atk.size] = atk
    pre_p = np.zeros(L)
    if pre.size:
        pre_p[-min(pre.size, L):] = pre[-min(pre.size, L):]
    mw = np.maximum(
        _hann_mag(atk_p) - _hann_mag(pre_p), 0.0
    )
    bins = np.fft.rfftfreq(L, 1.0 / sr)
    lo_i = int(np.searchsorted(bins, band_lo))
    hi_i = int(np.searchsorted(bins, 0.98 * sr / 2.0))
    peaks: List[Tuple[int, float]] = []
    floor = float(np.median(mw[lo_i:hi_i]) + 3.0 * np.std(mw[lo_i:hi_i]))
    for i in range(max(lo_i + 1, 1), min(hi_i, mw.size - 1)):
        if mw[i] > mw[i - 1] and mw[i] >= mw[i + 1] and mw[i] > floor:
            peaks.append((i, float(mw[i])))
    if not peaks:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit)
    peaks.sort(key=lambda p: -p[1])
    df_bin = float(bins[1] - bins[0]) if bins.size > 1 else 1.0
    band_freqs: List[float] = []
    for i, _ in peaks:
        # F7: QIFFT parabolic log-magnitude interpolation beats ~16 Hz bin quantization
        f = float(bins[i])
        if 0 < i < mw.size - 1:
            lm = float(np.log(mw[i - 1] + 1e-12))
            l0 = float(np.log(mw[i] + 1e-12))
            lp = float(np.log(mw[i + 1] + 1e-12))
            denom = lm - 2.0 * l0 + lp
            if abs(denom) > 1e-12:
                delta = float(np.clip(0.5 * (lm - lp) / denom, -0.5, 0.5))
                f = float(bins[i]) + delta * df_bin
        if any(abs(f - g) < 30.0 for g in band_freqs):
            continue
        band_freqs.append(f)
        if len(band_freqs) >= max_modes:
            break
    if not band_freqs:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit)

    decays = (30.0, 80.0, 200.0)
    hit_t = hit_sample / sr
    # Section coordinates: global t for mask/envelope, section-local t_fit
    # for the phase anchor - exactly the convention _render_partial uses.
    t_g = (np.arange(n, dtype=np.float64) + start_sample) / sr
    t_fit = np.arange(n, dtype=np.float64) / sr
    sup0, sup1 = hit, hit + span
    end_s = hit_t + span / sr
    w_full = np.zeros(n)
    w_full[sup0:sup1] = target[sup0:sup1]
    w_cur = w_full.copy()
    partials: List[Dict[str, Any]] = []
    for f in band_freqs:
        best: Optional[Tuple[float, float, float, float]] = None
        for lam in decays:
            c, s = _masked_proj_basis(
                t_g, t_fit, hit_t, f, float(lam), hit_t, end_s,
                stft_half_window_s,
            )
            base = float(np.sum(np.square(c)) + np.sum(np.square(s)))
            if base <= 1e-18:
                continue
            cc = float(np.dot(c, w_cur)) / base
            ss = float(np.dot(s, w_cur)) / base
            fit = cc * c + ss * s
            err = float(
                np.sum((w_cur[sup0:sup1] - fit[sup0:sup1]) ** 2)
            )
            if best is None or err < best[0]:
                best = (err, float(lam), cc, ss)
        if best is None:
            continue
        _, lam_best, cc, ss = best
        # Sequential deflation: each mode is fitted against what previous
        # modes left, so overlapping modes cannot double-account energy.
        c_best, s_best = _masked_proj_basis(
            t_g, t_fit, hit_t, f, lam_best, hit_t, end_s, stft_half_window_s,
            unit_step=True,
        )
        w_cur -= cc * c_best + ss * s_best
        a = float(np.hypot(cc, ss))
        ph = float(np.arctan2(ss, cc))
        if a <= 0.0:
            continue
        partials.append({
            "amplitude": round(a, 6),
            "envelope_decay": round(lam_best, 6),
            "envelope_t0": round(hit_t, 6),
            "frequency": round(f, 6),
            "phase": round(ph, 6),
            "model": "damped",
            "start_time": round(hit_t, 6),
            "end_time": round(end_s, 6),
            "m": None,
            "note_group": round(hit_t, 3),
            # One-sided: a drum hit must not sound before the hit. The
            # support mask's attack ramp reaches half a STFT window back, so
            # without this the pre-hit ramp carried most of a fast mode's
            # energy (98.8% on one measured mode).
            "unit_step": True,
        })
    if not partials:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit_t)
    a_max = max(float(p["amplitude"]) for p in partials)
    keep = [p for p in partials if float(p["amplitude"]) >= max(1e-4, 0.05 * a_max)]
    if not keep:
        return _Variant([], float(np.sum(target ** 2)), 0, 0.0, 0.0, hit_t)
    # The exciter: what the modes did not explain is the strike itself.
    # It is broadband, so the median of each band of the difference
    # spectrum is its level, and the narrow modal peaks are ignored.
    #
    # A broadband component cannot be judged by a waveform error: two
    # realisations of noise are uncorrelated, so adding a burst always
    # raises the time-domain error even when it is exactly the right
    # spectrum. The choice is therefore made on the spectral distance,
    # and the flag keeps it off by default so the published numbers do
    # not move until the referee can see it.
    burst = None
    if _exciter_enabled():
        try:
            bc, bm = broadband_envelope(mw, bins, band_lo=band_lo)
            burst = resonant_burst_hypothesis(
                w_cur, sr, start_sample, stft_half_window_s, hit_sample,
                bc, bm, seed=(int(start_sample) * 131 + int(hit_sample)) % (2 ** 31 - 1),
            )
        except Exception:
            burst = None
    # Measure against the FULL section grid through the real per-partial
    # support path, so the score is directly comparable with the state render
    # the acceptance gate will re-measure anyway.
    sig = np.zeros(n)
    for p in keep:
        sig += _render_partial(
            p, n, sr, start_sample=start_sample,
            stft_half_window_s=stft_half_window_s,
        )
    err = float(np.sum((target - sig) ** 2))
    if burst is not None:
        sig_b = sig + _render_partial(
            burst, n, sr, start_sample=start_sample,
            stft_half_window_s=stft_half_window_s,
        )
        # Keep the burst only if it is the better model *spectrally*.
        d_without = spectral_log_distance(target, sig)
        d_with = spectral_log_distance(target, sig_b)
        if d_with < d_without:
            keep = keep + [burst]
            sig = sig_b
            err = float(np.sum((target - sig) ** 2))
    params = 1 + 3 * len(keep)
    return _Variant(keep, err, params, 0.0, 0.0, hit_t)


def _erb_band_envelopes(
    shaped: np.ndarray, residual: np.ndarray, sr: int, n_bands: int,
):
    """Measure short-time ERB-band envelopes of ``residual`` and apply them to
    a seeded, band-shaped noise stream (Goodwin 1996 / NoiseBandNet 2024).

    Returns ``(shaped_with_envelopes, edges, times, rows)``. The renderer's
    ``band_traj`` contract consumes exactly these edges/times/rows, so the
    analyser and renderer stay in lockstep. Envelopes are mean-normalised per
    band; the partial's scalar ``amplitude`` carries the overall level.
    """
    n = shaped.size
    f, times, Z = scipy.signal.stft(
        residual, sr, nperseg=min(512, max(64, 1 << (n - 1).bit_length())),
        noverlap=min(384, max(32, 3 * min(512, n) // 4)),
    )
    mag = np.abs(Z)
    edges = np.geomspace(50.0, 0.95 * sr / 2.0, n_bands + 1)
    rows: list = []
    for i in range(n_bands):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if sel.any():
            env = np.sqrt(np.mean(mag[sel] ** 2, axis=0))
        else:
            env = np.zeros(len(times))
        mean = float(np.mean(env))
        rows.append((env / mean) if mean > 1e-12 else np.zeros_like(env))
    rows_arr = np.asarray(rows, dtype=np.float64)
    grid = np.arange(n, dtype=np.float64) / sr
    freq_bins = np.fft.rfftfreq(n, 1.0 / sr)
    shaped_spec = np.fft.rfft(shaped)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n_bands):
        mask = (freq_bins >= edges[i]) & (freq_bins < edges[i + 1])
        if not mask.any():
            continue
        band = np.fft.irfft(shaped_spec * mask, n=n)
        env = np.interp(grid, times, rows_arr[i], left=rows_arr[i][0],
                        right=rows_arr[i][-1])
        out += band * np.maximum(env, 0.0)
    return out, edges, times, rows_arr


def filtered_noise_hypothesis(
    residual: np.ndarray,
    sr: int,
    start_sample: int,
    stft_half_window_s: float = 0.0,
    seed: int = 42,
    n_bands: int = 16,
    use_band_envelopes: bool = False,
    energy_match: bool = False,
) -> _Variant:
    """Class C++: stochastic noise channel shaped by residual spectral envelope.

    ``use_band_envelopes`` adds the F8 short-time ERB-band envelopes measured
    from the residual STFT (Goodwin 1996 / NoiseBandNet-style smooth overlap),
    replacing a stationary hiss with bursts that follow the source's own
    dynamics. ``energy_match`` sets the seeded stream's gain by RMS parity
    with the residual instead of a time-domain dot product: random-phase noise
    cannot correlate sample-by-sample with real noise, so the projection gain
    is ~0 and a stochastic class judged on waveform energy can never enter
    the model. With energy matching the referee's spectral lane judges it.
    """
    n = residual.size
    t0 = float(start_sample) / sr
    e_res = float(np.sum(residual ** 2))
    if n < 128 or e_res < 1e-12:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    # 1. Compute spectral envelope across log-spaced bands
    nyq = 0.95 * sr / 2.0
    band_centers = np.geomspace(50.0, nyq, n_bands)
    r_fft = np.fft.rfft(residual)
    freq_bins = np.fft.rfftfreq(n, 1.0 / sr)
    mag = np.abs(r_fft)

    band_mags = np.zeros(n_bands)
    for b_idx, bc in enumerate(band_centers):
        lo = bc / 1.414
        hi = bc * 1.414
        in_band = (freq_bins >= lo) & (freq_bins <= hi)
        if np.any(in_band):
            band_mags[b_idx] = float(np.mean(mag[in_band]))
        else:
            band_mags[b_idx] = 1e-6

    smooth_mags = np.convolve(band_mags, np.ones(3) / 3.0, mode="same")
    smooth_mags = np.maximum(smooth_mags, 1e-6)

    # 2. Shape seeded white noise (the shared filtered_noise kernel)
    shaped = np.fft.irfft(
        shape_noise_spectrum(seed, n, sr, band_centers, smooth_mags), n=n
    )
    shaped_rms = float(np.sqrt(np.mean(shaped ** 2)))
    if shaped_rms > 1e-12:
        normed_shaped = shaped / shaped_rms
    else:
        normed_shaped = shaped

    # 3. Fit the gain. Random-phase noise has ~zero waveform projection onto
    # real noise, so the classic LS gain collapses to zero: match RMS instead
    # when the spectral-lane recipe is in use.
    shaped_signal = normed_shaped
    edges = times = rows = None
    if use_band_envelopes:
        shaped_signal, edges, times, rows = _erb_band_envelopes(
            normed_shaped, residual, sr, n_bands
        )
    denom = float(np.dot(shaped_signal, shaped_signal))
    if energy_match:
        rms_res = float(np.sqrt(np.mean(residual ** 2)))
        rms_sig = float(np.sqrt(np.mean(shaped_signal ** 2)))
        gain = float(np.clip(rms_res / max(rms_sig, 1e-12), 0.0, 5.0))
    elif denom > 1e-12:
        gain = float(np.clip(np.dot(residual, shaped_signal) / denom, 0.0, 5.0))
    else:
        gain = 0.0

    cand_signal = gain * shaped_signal
    cand_err = float(np.sum((residual - cand_signal) ** 2))

    if gain <= 1e-6 or (not energy_match and cand_err >= e_res):
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    p = {
        "model": "filtered_noise",
        "seed": int(seed),
        "amplitude": round(gain, 6),
        "band_centers": [round(float(c), 1) for c in band_centers],
        "band_mags": [round(float(m), 6) for m in smooth_mags],
        "envelope_decay": 0.0,
        "envelope_t0": round(t0, 6),
        "frequency": 0.0,
        "phase": 0.0,
        "start_time": round(t0, 6),
        "end_time": round(t0 + float(n) / sr, 6),
    }
    param_count = 2 + n_bands
    if use_band_envelopes and edges is not None:
        p["band_edges"] = [round(float(e), 3) for e in edges]
        p["band_traj"] = {
            "t": [round(float(v), 6) for v in times],
            "a": [[round(float(v), 6) for v in row] for row in rows],
        }
        param_count += int(np.asarray(rows).size)
    return _Variant([p], cand_err, param_count, 0.0, 0.0, t0)


def hf_log_spectral_distance(
    y: np.ndarray, r: np.ndarray, sr: int, hf_hz: float = 4000.0,
    n_fft: int = 2048, hop_length: int = 512,
) -> float:
    """Log-spectral distance restricted to bins above ``hf_hz``.

    The time-domain high-frequency residual energy cannot serve as the spectral
    lane's acceptance test: a burst carries random phase, so adding it always
    *increases* measured high-frequency residual energy even while it improves
    the spectrum. Measured on a sibilant fixture, that energy rose from 9.7e6 to
    2.4e8 as the burst level rose, while log-spectral distance fell by 12.9 dB.
    Spectral fidelity has to be judged in the magnitude domain.
    """

    if len(y) < n_fft:
        return float("inf")
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    sel = freqs >= hf_hz
    if sel.sum() < 2:
        return float("inf")
    win = np.hanning(n_fft)
    total, count = 0.0, 0
    for s in range(0, len(y) - n_fft + 1, hop_length):
        a = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(y[s:s + n_fft] * win)), 1e-10))
        b = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(r[s:s + n_fft] * win)), 1e-10))
        total += float(np.mean(np.abs(a[sel] - b[sel])))
        count += 1
    return total / max(1, count)


def _hf_residual_energy(x: np.ndarray, sr: int, hf_hz: float = 4000.0) -> float:
    """Energy of ``x`` above ``hf_hz``, used by the spectral acceptance lane."""
    if len(x) < 16:
        return 0.0
    mag = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(np.sum(mag[freqs >= hf_hz]))


def sibilance_burst_hypothesis(
    residual: np.ndarray,
    sr: int,
    start_sample: int,
    stft_half_window_s: float = 0.0,
    seed: int = 20240,
    hf_hz: float = 3000.0,
    hf_ratio_min: float = 0.03,
    n_bands: int = 10,
    corr_floor: float = 0.60,
) -> _Variant:
    """Class D: sibilance / cymbal noise burst, gated to genuinely noisy highs.

    Pure sinusoidal modelling has no stochastic component, which is what makes a
    reconstruction read as low-bitrate: sibilance is noise, so it cannot be
    expressed by any sum of sines. This proposes a seeded noise burst shaped by
    the residual's own high-frequency envelope.

    The gate is deliberately just the high-frequency energy ratio. Spectral
    flatness was tried first and rejected on measurement: a fricative is
    band-limited, so whole-spectrum SFM pins it near 0 (its lower bins are
    empty), and band-restricted SFM is no better - measured 0.04 for a realistic
    4-8 kHz fricative versus 0.00 for a pure tone, versus 0.56 only for full-band
    white noise. Spectral flatness detects broadband hiss, not sibilance.
    Crest factor and energy participation ratio were also measured and overlap
    between tonal and noise-like cases. The high-frequency energy ratio does
    separate cleanly (tonal 0.00, fricative 1.00), so it proposes the burst and
    the spectral acceptance lane then verifies on the real mixed render whether
    the burst actually lowers log-spectral distance and high-frequency residual.
    A burst that does not help tonal content is reverted rather than gated out
    by a proxy statistic.
    """
    n = residual.size
    t0 = float(start_sample) / sr
    e_res = float(np.sum(residual ** 2))
    if n < 128 or e_res < 1e-12:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    sfm = band_spectral_flatness(residual, sr, hf_hz)
    r_mag = np.abs(np.fft.rfft(residual))
    freq_bins = np.fft.rfftfreq(n, 1.0 / sr)
    total = float(np.sum(r_mag ** 2))
    hf_ratio = float(np.sum(r_mag[freq_bins >= hf_hz] ** 2) / (total + 1e-12))
    if hf_ratio <= hf_ratio_min:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    nyq = 0.98 * sr / 2.0
    lo = max(hf_hz * 1.05, 100.0)
    if lo >= nyq:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)
    band_centers = np.geomspace(lo, nyq, n_bands)
    band_mags = np.zeros(n_bands)
    for b_idx, bc in enumerate(band_centers):
        in_band = (freq_bins >= bc / 1.414) & (freq_bins <= bc * 1.414)
        band_mags[b_idx] = float(np.mean(r_mag[in_band])) if np.any(in_band) else 1e-6
    smooth = np.maximum(np.convolve(band_mags, np.ones(3) / 3.0, mode="same"), 1e-6)

    # Below the first band the burst must be silent: log-interpolation
    # holds the first band's magnitude flat across everything below it,
    # which would fill a "sibilance" burst with low-frequency energy and
    # make it fail its own fit. The shared kernel does the zeroing.
    shaped = np.fft.irfft(
        shape_noise_spectrum(seed, n, sr, band_centers, smooth,
                             zero_below_band=True),
        n=n,
    )
    rms = float(np.sqrt(np.mean(shaped ** 2)))
    if rms <= 1e-12:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)
    unit = shaped / rms

    # No least-squares gain fit here. The burst carries seeded random phase, so
    # projecting it onto the residual is a correlation between two unrelated
    # noise realisations - near zero and often negative - which would clip the
    # gain to zero and reject every candidate. Amplitude 1.0 puts the burst at
    # the level the envelope implies; the acceptance lane then verifies on the
    # real render that this level genuinely lowers LSD and high-frequency
    # residual, and reverts it when it does not.
    gain = 1.0
    cand = gain * unit
    cand_err = float(np.sum((residual - cand) ** 2))

    p = {
        "model": "filtered_noise",
        "seed": int(seed),
        "amplitude": round(gain, 6),
        "band_centers": [round(float(c), 1) for c in band_centers],
        "band_mags": [round(float(m), 6) for m in smooth],
        "envelope_decay": 0.0,
        "envelope_t0": round(t0, 6),
        "frequency": 0.0,
        "phase": 0.0,
        "start_time": round(t0, 6),
        "end_time": round(t0 + float(n) / sr, 6),
        "sibilance": True,
    }
    return _Variant([p], cand_err, 2 + n_bands, sfm, hf_ratio, t0)


def lpc_noise_hypothesis(
    residual: np.ndarray,
    sr: int,
    start_sample: int,
    stft_half_window_s: float = 0.0,
    order: int = 12,
    seed: int = 42,
    bandwidth_expansion: float = 0.98,
) -> _Variant:
    """Class E: LPC Formant Noise (vocal tract resonance & rap vocal texture)."""
    n = residual.size
    t0 = float(start_sample) / sr
    e_res = float(np.sum(residual ** 2))
    if n < 32 or e_res < 1e-12:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    p_order = min(order, n // 4)
    # FFT autocorrelation: O(n log n) instead of the O(n^2) np.correlate.
    # On a 2.4 s section at 22.05 kHz the direct form is ~3e9 multiply-adds,
    # which is what made the noise class cost 3x the whole run.
    n_fft = 1 << int(np.ceil(np.log2(max(2 * n, 2))))
    spec = np.fft.rfft(residual, n_fft)
    r_pos = np.fft.irfft(spec * np.conj(spec), n_fft)[: p_order + 1]
    if r_pos[0] <= 1e-12:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    try:
        a = scipy.linalg.solve_toeplitz(r_pos[:p_order], r_pos[1:])
    except Exception:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    gamma = float(bandwidth_expansion)
    damp = gamma ** np.arange(1, len(a) + 1)
    a_damped = a * damp

    a_den = np.concatenate([[1.0], -a_damped])

    best_candidate = None
    candidate_seeds = [int(seed)] + [int(seed) + offset for offset in range(1, 8)]
    for s in candidate_seeds:
        rng = np.random.default_rng(s)
        noise = rng.standard_normal(n)
        synth_unscaled = scipy.signal.lfilter([1.0], a_den, noise)
        sig_rms = float(np.sqrt(np.mean(synth_unscaled ** 2)))
        if sig_rms <= 1e-12:
            continue
        normed = synth_unscaled / sig_rms
        denom = float(np.sum(normed ** 2))
        dot = float(np.dot(residual, normed))
        if dot <= 1e-6:
            continue
        gain = float(dot / denom)
        synth = gain * normed
        cand_err = float(np.sum((residual - synth) ** 2))
        if cand_err < e_res and gain > 1e-6:
            best_candidate = (s, gain, cand_err)
            break

    if best_candidate is None:
        return _Variant([], e_res, 0, 0.0, 0.0, t0)

    best_seed, gain, cand_err = best_candidate
    p = {
        "model": "lpc_noise",
        "amplitude": round(float(gain), 6),
        "lpc_order": int(p_order),
        "lpc_coeffs": [round(float(c), 6) for c in a_damped],
        "seed": int(best_seed),
        "envelope_decay": 0.0,
        "envelope_t0": round(t0, 6),
        "frequency": 0.0,
        "phase": 0.0,
        "start_time": round(t0, 6),
        "end_time": round(t0 + float(n) / sr, 6),
    }
    return _Variant([p], cand_err, 2 + p_order, 0.0, 0.0, t0)


def _dedupe(hyp_partials: List[Dict[str, Any]],
            active_freqs: Sequence[float]) -> List[Dict[str, Any]]:
    """Drop hypothesis partials within a few Hz of an active state partial.

    Neighbors with active support already describe their band; duplicates are
    the near-collinear columns that made earlier coordinate updates unstable.
    Broadband noise partials (e.g. exciter filtered_noise / lpc_noise) have no
    single modal carrier frequency and are always kept.
    """
    out: List[Dict[str, Any]] = []
    for p in hyp_partials:
        freq = p.get("frequency")
        if freq is None or p.get("model") in ("filtered_noise", "lpc_noise"):
            out.append(p)
            continue
        if min((abs(float(freq) - fa) for fa in active_freqs), default=1e9) > 1.5:
            out.append(p)
    return out



def _spectral_corr_floor(
    corr_floor: float,
    corr_floor_mode: str,
    cur_corr: float,
    corr_max_drop: float,
) -> float:
    """Resolve the effective correlation floor for the spectral lane.

    'absolute' is the shipped behaviour: a fixed bar every acceptance must
    clear, which deliberately keeps the lane inert on stems that already sit
    below it.

    'relative' is a pure degradation budget, ``cur_corr - corr_max_drop``.

    Note the form that is NOT correct here: ``max(corr_floor, cur_corr - drop)``
    reduces to the absolute floor for every ``cur_corr <= corr_floor + drop``,
    so it never enables the lane on a low-correlation stem while looking like
    it does. Relative mode must therefore use ``cur_corr - drop`` on its own.
    """
    if corr_floor_mode == "relative":
        return float(cur_corr) - float(corr_max_drop)
    return float(corr_floor)


def _accept_spectral(
    y_sec: np.ndarray,
    partials: List[Dict[str, Any]],
    fresh: List[Dict[str, Any]],
    cur_err: float,
    cur_corr: float,
    render_state: Any,
    sr: int,
    gain_ladder: Optional[Sequence[float]],
    corr_floor: float = 0.60,
    corr_floor_mode: str = "absolute",
    corr_max_drop: float = 0.05,
    relative: bool = False,
    require_error_drop: bool = False,
) -> Tuple[bool, float, float]:
    """Spectral acceptance lane for stochastic hypotheses.

    Two time-domain gates make every noise class unacceptable by construction,
    so both are replaced here:
      * the energy-margin precondition, because adding noise raises squared
        time-domain error by definition even while it lowers spectral error;
      * the correlation gate, because waveform correlation demands sample-exact
        alignment, which random-phase noise can never achieve against real
        noise.

Acceptance is instead judged primarily in the magnitude domain: overall
    log-spectral distance and high-band log-spectral distance must both strictly
    improve on the actual mixed render. Burst level is self-tuned over a gain
    ladder, because the level that helps is content-dependent - measured LSD was
    best at a quarter of unit amplitude while double amplitude was worse than no
    burst at all.

    ``corr_floor`` is the safety limit on the price paid. Waveform correlation is
    scale- and phase-sensitive, so a stochastic burst always costs some of it;
    the floor rejects any candidate whose acceptance would push the stem below
    the limit, regardless of how much LSD it bought. The original partial list
    is restored on every failure.

    ``relative`` makes the gain ladder a *multiplier* on each candidate's own
    fitted amplitude instead of an absolute level. Classes whose amplitude is
    a fitted physical quantity (LPC noise) must be scaled relatively, or the
    ladder would replace a measured level with an arbitrary one.
    """

    if not fresh:
        return False, cur_err, cur_corr
    from src.residual import compute_error_metrics

    keep = list(partials)
    render_prev = render_state()
    lsd_before = compute_error_metrics(
        y_sec, render_prev, sr)["log_spectral_distance_db"]
    hf_before = hf_log_spectral_distance(y_sec, render_prev, sr)
    floor_now = _spectral_corr_floor(corr_floor, corr_floor_mode, cur_corr,
                                    corr_max_drop)

    def _scaled(trial: List[Dict[str, Any]], g: float) -> List[Dict[str, Any]]:
        out = []
        for p in trial:
            q = dict(p)
            q["amplitude"] = (
                g * float(p.get("amplitude", 1.0)) if relative else g
            )
            out.append(q)
        return out

    best = None
    # The F8 ERB noise recipe is the interactive path: a 3-point ladder keeps
    # the acceptance search cheap while still spanning the useful gain range.
    ladder = gain_ladder or (
        (0.25, 0.5, 1.0) if _erb_noise_enabled()
        else (0.15, 0.25, 0.4, 0.6, 1.0)
    )
    # Optimization: stochastic models (filtered_noise / lpc_noise) with zero decay
    # or unit_step scale strictly linearly with amplitude (verified against
    # sanitize_partial & _support_mask). Pre-rendering once at unit gain cuts
    # noise-ladder FFTs by 3x-5x when all trials share a scaling law.
    can_scale_linearly = all(
        p.get("model") in ("filtered_noise", "lpc_noise")
        for p in fresh
    ) and (relative or len(fresh) == 1)
    unit_sig: Optional[np.ndarray] = None
    if can_scale_linearly:
        partials[:] = keep
        unit_trials = _scaled(fresh, 1.0)
        partials.extend(unit_trials)
        unit_sig = render_state() - render_prev

    for g in ladder:
        if unit_sig is not None:
            mult = float(g) if relative else (float(g) / max(float(fresh[0].get("amplitude", 1.0) or 1.0), 1e-12))
            cand = render_prev + mult * unit_sig
        else:
            partials[:] = keep
            trial = _scaled(fresh, g)
            partials.extend(trial)
            cand = render_state()
        lsd_c = compute_error_metrics(y_sec, cand, sr)["log_spectral_distance_db"]
        hf_c = hf_log_spectral_distance(y_sec, cand, sr)
        if lsd_c < lsd_before - 1e-9 and hf_c < hf_before - 1e-9:
            c_c = _corr(y_sec, cand)
            if c_c < floor_now:
                continue
            err_td = float(np.sum((y_sec - cand) ** 2))
            if require_error_drop and err_td >= cur_err:
                # The magnitude domain said yes, but the candidate did not
                # reduce the time-domain residual, so it is fitting the
                # noise rather than the signal.
                continue
            score = lsd_c + hf_c
            if best is None or score < best[0]:
                best = (score, lsd_c, g, err_td, c_c)

    if best is None:
        partials[:] = keep
        return False, cur_err, cur_corr

    _score, _lsd, g, err_after, corr_after = best
    partials[:] = keep
    partials.extend(_scaled(fresh, g))
    return True, err_after, corr_after


def _accept_candidate(
    y_sec: np.ndarray,
    partials: List[Dict[str, Any]],
    fresh: List[Dict[str, Any]],
    param_count: int,
    vari_err: float,
    e_y: float,
    cur_err: float,
    cur_corr: float,
    render_state: Any,
    sr: Optional[int] = None,
spectral: bool = False,
    gain_ladder: Optional[Sequence[float]] = None,
    corr_floor: Optional[float] = None,
    corr_floor_mode: str = "absolute",
    corr_max_drop: float = 0.05,
) -> Tuple[bool, float, float]:
    """Dual gate + parity re-measure shared by every hypothesis class.

    Energy margin first (statistically beats noise-chasing), then the corr
    gate (the referee's own metric strictly improves), both judged on the
    actual mixed render the acceptance would produce. Restores the previous
    state when a candidate fails.

    ``spectral=True`` routes to :func:`_accept_spectral`, which replaces both
    time-domain gates with magnitude-domain spectral tests.
    """
    if spectral and sr:
        return _accept_spectral(
            y_sec, partials, fresh, cur_err, cur_corr,
            render_state, sr, gain_ladder,
            0.60 if corr_floor is None else float(corr_floor),
            corr_floor_mode, corr_max_drop,
        )

    if not fresh or not (
        vari_err < cur_err - acceptance_margin(e_y, cur_err, param_count,
                                               len(y_sec))
    ):
        return False, cur_err, cur_corr
    keep = list(partials)
    partials.extend(fresh)
    render = render_state()
    resid_after = y_sec - render
    err_after = float(np.sum(resid_after ** 2))
    corr_after = _corr(y_sec, y_sec - resid_after)
    if err_after < cur_err and corr_after > cur_corr + 1e-5:
        return True, err_after, corr_after
    partials[:] = keep
    return False, cur_err, cur_corr


def tournament_section(
    y_sec: np.ndarray,
    partials: List[Dict[str, Any]],
    sr: int,
    start_sample: int = 0,
    stft_half_window_s: float = 0.0,
    k: int = 2,
    k_hits: int = 12,
    enable_noise: bool = False,
    enable_spectral_lane: bool = False,
    gain_ladder: Optional[Sequence[float]] = None,
    corr_floor: float = 0.60,
    corr_floor_mode: str = "absolute",
    corr_max_drop: float = 0.05,
) -> List[Dict[str, Any]]:
    """Run the hypothesis-bank tournament against the current state.

    Class B (harmonic_string whole notes) first, then Class C (percussive
    bundles) on whatever music the notes could not explain. Appends accepted
    hypothesis partials in place and returns the candidate records (accepted
    first, most error-reducing first). Glide partials are left untouched; the
    class A lifter owns them.
    """
    n = len(y_sec)
    records: List[Dict[str, Any]] = []
    if n < 256 or not partials:
        return records

    # Cache per-partial renders across hypothesis evaluations so state() only
    # renders newly proposed partials rather than re-synthesizing every active
    # tonal & 16-band noise partial on all ~65 hypothesis probes.
    _state_cache: Dict[int, Tuple[float, np.ndarray]] = {}

    def state() -> np.ndarray:
        r = np.zeros(n)
        for q in partials:
            qid = id(q)
            amp_q = float(q.get("amplitude", 0.0) or 0.0)
            cached = _state_cache.get(qid)
            if cached is None or cached[0] != amp_q:
                sig_q = _render_partial(
                    q, n, sr, start_sample=start_sample,
                    stft_half_window_s=stft_half_window_s,
                )
                _state_cache[qid] = (amp_q, sig_q)
            else:
                sig_q = cached[1]
            r += sig_q
        return r

    e_y = float(np.sum(y_sec ** 2))
    resid = y_sec - state()
    cur_err = float(np.sum(resid ** 2))
    cur_corr = _corr(y_sec, y_sec - resid)
    if cur_err <= _E_REL_MARGIN * e_y + 1e-12:
        return records

    lam_hints = [
        float(q.get("envelope_decay", 0.0))
        for q in partials
        if q.get("model") != "glide" and float(q.get("amplitude", 0.0)) > 0.0
    ]
    lam0_hint = float(np.median(lam_hints)) if lam_hints else 1.0

    active_freqs = [
        float(q.get("frequency", 0.0))
        for q in partials
        if float(q.get("amplitude", 0.0)) > 0.0
    ]

    def record_empty(
        cls: str, f0: float, before: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "class": cls, "f0": round(f0, 4),
            "m_count": 0, "param_count": 0, "vc_lock": False,
            "sigma_a": None, "sigma_b": None, "t0": None,
            "residual_before": round(before, 3),
            "residual_after": round(cur_err, 3), "accepted": False,
        }
        if extra:
            rec.update(extra)
        return rec

    # ---- Class B: harmonic_string whole notes ----
    f0s = f0_candidates(resid, sr, k=k)
    for f0 in f0s:
        before = cur_err
        vari = harmonic_string_hypothesis(
            resid, sr, start_sample, stft_half_window_s, f0, lam_hint=lam0_hint,
            onset_align=bool(enable_spectral_lane or _erb_noise_enabled()),
        )
        fresh = _dedupe(vari.partials, active_freqs)
        if not fresh:
            records.append(record_empty("harmonic_string", f0, before,
                extra={"m_count": len(vari.partials),
                       "param_count": vari.param_count}))
            continue
        if len(fresh) < len(vari.partials):
            # Margin integrity: dropped (duplicate) partials contribute no
            # fitted parameters to the state, so do not charge for them.
            vari.param_count = 2 + 3 * len(fresh)
        ok, err_after, corr_after = _accept_candidate(
            y_sec, partials, fresh, vari.param_count, vari.err,
            e_y, cur_err, cur_corr, state, sr=sr,
        )
        if ok:
            cur_err, cur_corr = err_after, corr_after
        records.append(vari.as_record(len(fresh), ok, before))

    # ---- Class C: percussive bundles on what notes could not explain ----
    resid = y_sec - state()
    cur_err = float(np.sum(resid ** 2))
    cur_corr = _corr(y_sec, y_sec - resid)
    hits = detect_hits(resid, sr, start_sample, k=k_hits)
    for hit_sample in hits:
        before = cur_err
        vari = percussive_bundle(
            resid, sr, start_sample, stft_half_window_s, hit_sample
        )
        fresh = _dedupe(vari.partials, active_freqs)
        if not fresh:
            records.append(record_empty(
                "percussive_bundle", float(hit_sample) / sr, before,
                extra={"t0": round(float(hit_sample) / sr, 6),
                       "m_count": len(vari.partials),
                       "param_count": vari.param_count},
            ))
            continue
        ok, err_after, corr_after = _accept_candidate(
            y_sec, partials, fresh, vari.param_count, vari.err,
            e_y, cur_err, cur_corr, state, sr=sr,
        )
        if ok:
            cur_err, cur_corr = err_after, corr_after
        rec: Dict[str, Any] = {
            "class": "percussive_bundle", "f0": None,
            "t0": round(float(hit_sample) / sr, 6),
            "m_count": len(fresh), "param_count": vari.param_count,
            "residual_before": round(before, 3),
            "residual_after": round(cur_err, 3),
            "accepted": ok,
        }
        records.append(rec)

    # ---- Optional Class C++: filtered noise (only when enable_noise is explicitly requested) ----
    if enable_noise:
        resid = y_sec - state()
        cur_err = float(np.sum(resid ** 2))
        cur_corr = _corr(y_sec, y_sec - resid)
        vari_noise = filtered_noise_hypothesis(
            resid, sr, start_sample, stft_half_window_s,
            use_band_envelopes=_erb_noise_enabled(),
            energy_match=_erb_noise_enabled(),
        )
        if vari_noise.partials:
            before = cur_err
            fresh = vari_noise.partials
            ok, err_after, corr_after = _accept_candidate(
                y_sec, partials, fresh, vari_noise.param_count, vari_noise.err,
                e_y, cur_err, cur_corr, state, sr=sr,
            )
            if not ok and (_exciter_enabled() or enable_spectral_lane) and any(
                p.get("model") in ("filtered_noise", "lpc_noise") for p in fresh
            ):
                # A candidate that carries a stochastic component cannot be
                # judged by a waveform error. Adding noise raises the squared
                # time-domain error by definition, even while it lowers the
                # spectral error, and waveform correlation demands sample-exact
                # alignment that random-phase noise can never achieve against
                # real noise. The noise classes already have the spectral lane
                # for exactly this; without it stochastic layers cannot be
                # accepted, however right they are.
                ok, err_after, corr_after = _accept_spectral(
                    y_sec, partials, fresh, cur_err, cur_corr, state, sr=sr,
                    gain_ladder=None, corr_floor=corr_floor,
                    corr_floor_mode=corr_floor_mode, corr_max_drop=corr_max_drop,
                    relative=True,
                )
            if ok:
                cur_err, cur_corr = err_after, corr_after
            records.append({
                "class": "filtered_noise", "f0": None,
                "t0": round(float(start_sample) / sr, 6),
                "m_count": len(fresh), "param_count": vari_noise.param_count,
                "residual_before": round(before, 3),
                "residual_after": round(cur_err, 3), "accepted": ok,
            })

    # ---- Class E: LPC formant noise (residual that is genuinely noise-like) ----
    if enable_noise:
        resid = y_sec - state()
        cur_err = float(np.sum(resid ** 2))
        cur_corr = _corr(y_sec, y_sec - resid)
        # Gate: a stochastic model only helps where the residual really IS
        # noise. Whole-spectrum SFM is useless as the primary detector here:
        # a residual that still carries low-frequency tonal energy pins the
        # geometric mean to ~0 no matter how noisy its top end is (measured
        # on real stems: SFM 0.0000-0.0086 while the zero-crossing rate
        # separated hiss from tone cleanly). So the gate is SFM *or* ZCR, with
        # the ZCR threshold set from that measurement.
        sfm = spectral_flatness(resid)
        zcr = zero_crossing_rate(resid)
        if sfm > _LPC_MIN_SFM or zcr > _LPC_MIN_ZCR:
            vari_lpc = lpc_noise_hypothesis(
                resid, sr, start_sample, stft_half_window_s
            )
            if vari_lpc.partials:
                before = cur_err
                ok, err_after, corr_after = _accept_spectral(
                    y_sec, partials, vari_lpc.partials,
                    cur_err, cur_corr, state, sr=sr,
                    gain_ladder=None, corr_floor=corr_floor,
                    corr_floor_mode=corr_floor_mode,
                    corr_max_drop=corr_max_drop, relative=True,
                )
                if ok:
                    cur_err, cur_corr = err_after, corr_after
                records.append({
                    "class": "lpc_noise", "f0": None,
                    "t0": round(float(start_sample) / sr, 6),
                    "m_count": len(vari_lpc.partials),
                    "param_count": vari_lpc.param_count,
                    "sfm": round(float(sfm), 6),
                    "zcr": round(float(zcr), 6),
                    "residual_before": round(before, 3),
                    "residual_after": round(cur_err, 3),
                    "accepted": ok,
                })

    # ---- Class D: sibilance / cymbal bursts on the spectral lane (opt-in) ----
    if enable_spectral_lane:
        resid = y_sec - state()
        cur_err = float(np.sum(resid ** 2))
        cur_corr = _corr(y_sec, y_sec - resid)
        vari_sib = sibilance_burst_hypothesis(
            resid, sr, start_sample, stft_half_window_s
        )
        if vari_sib.partials:
            before = cur_err
            fresh_sib = vari_sib.partials
            ok, err_after, corr_after = _accept_candidate(
                y_sec, partials, fresh_sib, vari_sib.param_count, vari_sib.err,
                e_y, cur_err, cur_corr, state, sr=sr, spectral=True,
                gain_ladder=gain_ladder, corr_floor=corr_floor,
                corr_floor_mode=corr_floor_mode, corr_max_drop=corr_max_drop,
            )
            if ok:
                cur_err, cur_corr = err_after, corr_after
            records.append({
                "class": "sibilance_burst", "f0": None,
                "t0": round(float(start_sample) / sr, 6),
                "m_count": len(fresh_sib), "param_count": vari_sib.param_count,
                "hf_band_flatness": round(float(vari_sib.B), 6),
                "hf_ratio": round(float(vari_sib.f0), 6),
                "residual_before": round(before, 3),
                "residual_after": round(cur_err, 3), "accepted": ok,
            })

    records.sort(key=lambda r: (not r["accepted"], r["residual_after"]))
    return records
