"""Precision DSP tests for Milestone M1 (F1, F2, F3).

Tests are structured by public interface seams with analytical ground-truth
signals and independent verification criteria.
"""

from __future__ import annotations

import numpy as np

import src.sinusoidal_model as sm
from src.analysis import compute_normalized_stft, find_parabolic_peaks
from src.res_evidence import multi_resolution_peaks
from src.sinusoidal_model import refine_track, sinusoidal_reconstruction, synthesize_track
from src.tracking import SinusoidalTrack, track_sinusoids

SR = 22050
NFFT = 2048
HOP = 256


def _vibrato_signal(
    f0: float = 220.0,
    dev_hz: float = 20.0,
    rate_hz: float = 6.0,
    n_harmonics: int = 8,
    dur: float = 2.5,
    sr: int = SR,
) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    for m in range(1, n_harmonics + 1):
        inst = m * (f0 + dev_hz * np.sin(2.0 * np.pi * rate_hz * t))
        y += (0.5 / m) * np.cos(2.0 * np.pi * np.cumsum(inst) / sr)
    return 0.9 * y / np.max(np.abs(y))


def test_vibrato_plus_independent_tone_preserves_both() -> None:
    """An independent stationary tone inside a swept corridor must survive
    alongside the restored vibrato harmonic family.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    vib = _vibrato_signal(dur=dur, sr=SR)
    # 1318.5 Hz sits inside the 6th harmonic swept corridor [1200, 1440] Hz.
    f_indep = 1318.5
    y = 0.8 * vib + 0.25 * np.cos(2.0 * np.pi * f_indep * t + 0.4)

    res = sinusoidal_reconstruction(
        y, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1,
    )
    parts = res["fitted_parameters"]
    assert float(res["correlation"]) > 0.98
    for m in range(1, 9):
        assert any(
            abs(float(p["frequency"]) - m * 220.0) <= 25.0 for p in parts
        ), f"harmonic {m} missing"
    assert any(
        abs(float(p["frequency"]) - f_indep) <= 2.0 and float(p["amplitude"]) > 0.15
        for p in parts
    ), f"independent tone at {f_indep} Hz was lost or corrupted: {parts}"


def test_shallow_vibrato_captured_without_phantom_harmonics() -> None:
    """Shallow vibrato (+-2.5 Hz) is promoted to glide via modulation gate
    without spawning phantom harmonics from residual noise floor.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    inst = 220.0 + 2.5 * np.sin(2.0 * np.pi * 5.5 * t)
    y = 0.6 * np.cos(2.0 * np.pi * np.cumsum(inst) / SR + 0.2)

    res = sinusoidal_reconstruction(
        y, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1, shallow_vibrato_hz=1.5,
    )
    assert float(res["correlation"]) > 0.995
    assert int(res["track_count"]) == 1
    assert res["fitted_parameters"][0]["model"] == "glide"


def test_stationary_tone_in_noise_not_promoted_to_glide() -> None:
    """A stationary tone in moderate noise (~25 dB SNR) must stay 'constant'
    even when shallow_vibrato_hz is enabled.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    clean = 0.6 * np.cos(2.0 * np.pi * 440.0 * t + 0.3)
    rng = np.random.default_rng(42)
    # 25 dB SNR: noise RMS = signal RMS * 10^(-25/20)
    sig_rms = float(np.sqrt(np.mean(clean ** 2)))
    noise = rng.standard_normal(n) * (sig_rms * 10.0 ** (-25.0 / 20.0))
    y = clean + noise

    res = sinusoidal_reconstruction(
        y, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1, shallow_vibrato_hz=1.5,
    )
    parts = res["fitted_parameters"]
    tone_parts = [p for p in parts if abs(float(p["frequency"]) - 440.0) <= 5.0]
    assert tone_parts, f"440 Hz tone not found: {parts}"
    assert tone_parts[0]["model"] == "constant"
    assert float(res["correlation"]) > 0.99


def test_cqifft_hann_zero_padded_sub_millihertz_accuracy() -> None:
    """Zero-padded CQIFFT (Abe & Smith 2004) collapses Hann QIFFT bias
    below 1e-4 Hz, recovers true amplitude within 1e-4, and yields accurate
    buffer-start (`phase`) and frame-center (`center_phase`) phases.
    """
    sr = 44100
    win_len = 4096
    hop = 1024
    dur = 1.0
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    amp_true = 0.75
    phi0 = 0.73

    for f_zp in (1, 2, 4):
        n_fft_padded = win_len * f_zp
        bin_hz = sr / float(n_fft_padded)
        base_bin = 41 * f_zp
        for p_offset in (-0.4, -0.25, 0.15, 0.35, 0.48):
            f_true = (base_bin + p_offset) * bin_hz
            y = amp_true * np.cos(2.0 * np.pi * f_true * t + phi0)
            stft_res = compute_normalized_stft(
                y, sr=sr, n_fft=win_len, hop_length=hop,
                window_name="hann", zero_pad_factor=f_zp,
            )
            m = 10
            t_m = float(stft_res["time_frames"][m])
            peaks = find_parabolic_peaks(
                stft_res["raw_mags"][:, m],
                stft_res["coherent_gain"],
                sr,
                stft_res["n_fft"],
                phase_frame=stft_res["phases"][:, m],
                threshold=0.01,
                window_name="hann",
                zero_pad_factor=f_zp,
                apply_cqifft=True,
            )
            assert peaks, f"no peak found for f_zp={f_zp}, p={p_offset}"
            pk = peaks[0]
            assert abs(pk["frequency"] - f_true) < 1e-4, (
                f"f_zp={f_zp} p={p_offset}: freq err {abs(pk['frequency'] - f_true):.3e}"
            )
            assert abs(pk["amplitude"] - amp_true) < 1e-4, (
                f"f_zp={f_zp} p={p_offset}: amp err {abs(pk['amplitude'] - amp_true):.3e}"
            )

            true_center = (2.0 * np.pi * f_true * t_m + phi0 + np.pi) % (2.0 * np.pi) - np.pi
            err_center = abs((pk["center_phase"] - true_center + np.pi) % (2.0 * np.pi) - np.pi)
            assert err_center < 1e-4, f"f_zp={f_zp} p={p_offset}: center_phase err {err_center:.3e}"

            t_buf_start = t_m - (n_fft_padded // 2) / float(sr)
            true_buf = (2.0 * np.pi * f_true * t_buf_start + phi0 + np.pi) % (2.0 * np.pi) - np.pi
            err_buf = abs((pk["phase"] - true_buf + np.pi) % (2.0 * np.pi) - np.pi)
            assert err_buf < 1e-4, f"f_zp={f_zp} p={p_offset}: phase err {err_buf:.3e}"


def test_cqifft_blackman_accuracy() -> None:
    """Blackman CQIFFT at zero_pad_factor=2 achieves < 1e-5 Hz and < 1e-5 amp error."""
    sr = 44100
    win_len = 4096
    hop = 1024
    f_zp = 2
    n_fft_padded = win_len * f_zp
    bin_hz = sr / float(n_fft_padded)
    f_true = (41 * f_zp + 0.25) * bin_hz
    amp_true = 0.8
    t = np.arange(sr, dtype=np.float64) / sr
    y = amp_true * np.cos(2.0 * np.pi * f_true * t + 0.5)

    stft_res = compute_normalized_stft(
        y, sr=sr, n_fft=win_len, hop_length=hop,
        window_name="blackman", zero_pad_factor=f_zp,
    )
    m = 10
    peaks = find_parabolic_peaks(
        stft_res["raw_mags"][:, m],
        stft_res["coherent_gain"],
        sr,
        stft_res["n_fft"],
        phase_frame=stft_res["phases"][:, m],
        threshold=0.01,
        window_name="blackman",
        zero_pad_factor=f_zp,
        apply_cqifft=True,
    )
    assert peaks
    pk = peaks[0]
    assert abs(pk["frequency"] - f_true) < 1e-5
    assert abs(pk["amplitude"] - amp_true) < 1e-5


def test_multi_resolution_high_band_sub_bin_accuracy() -> None:
    """multi_resolution_peaks applies zero-padded CQIFFT across low, mid, and
    N=512 high bands, resolving a 6017.34 Hz high-band tone within 0.01 Hz.
    """
    sr = 22050
    t = np.arange(sr, dtype=np.float64) / sr
    f_low, f_mid, f_high = 53.17, 731.42, 6017.34
    y = (
        0.5 * np.cos(2.0 * np.pi * f_low * t + 0.1)
        + 0.4 * np.cos(2.0 * np.pi * f_mid * t + 0.3)
        + 0.3 * np.cos(2.0 * np.pi * f_high * t + 0.7)
    )
    peaks = multi_resolution_peaks(y, sr, top_k=24)

    low_p = [p for p in peaks if p["band"] == "low"]
    mid_p = [p for p in peaks if p["band"] == "mid"]
    high_p = [p for p in peaks if p["band"] == "high"]

    assert low_p and min(abs(p["frequency"] - f_low) for p in low_p) < 0.01, low_p
    assert mid_p and min(abs(p["frequency"] - f_mid) for p in mid_p) < 0.01, mid_p
    assert high_p and min(abs(p["frequency"] - f_high) for p in high_p) < 0.01, high_p


def test_derivative_reassigned_stft_stationary_damped_and_impulse() -> None:
    """Derivative STFT (Desainte-Catherine & Marchand 2000) and TF reassignment
    (Auger & Flandrin 1995) recover instantaneous frequency, decay rate, and
    impulse arrival time, with finite zero-input guards.
    """
    sr = 44100
    win_len = 4096
    hop = 1024
    dur = 1.0
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr

    # (a) Damped cosine
    f_true = 1234.56
    lam_true = 3.2
    y_damped = 0.8 * np.exp(-lam_true * t) * np.cos(2.0 * np.pi * f_true * t + 0.4)
    stft_d = compute_normalized_stft(
        y_damped, sr=sr, n_fft=win_len, hop_length=hop,
        window_name="hann", zero_pad_factor=1, compute_reassignment=True,
    )
    m = 10
    peaks = find_parabolic_peaks(
        stft_d["raw_mags"][:, m],
        stft_d["coherent_gain"],
        sr,
        stft_d["n_fft"],
        phase_frame=stft_d["phases"][:, m],
        threshold=0.005,
        reassigned_freqs_frame=stft_d["reassigned_freqs"][:, m],
        reassigned_times_frame=stft_d["reassigned_times"][:, m],
        decay_rates_frame=stft_d["decay_rates"][:, m],
    )
    assert peaks
    pk = peaks[0]
    assert abs(pk["reassigned_frequency"] - f_true) < 1e-3
    assert abs(pk["decay_rate"] - lam_true) < 0.02

    # (b) Impulse localization
    y_imp = np.zeros(n, dtype=np.float64)
    idx0 = int(round(0.503 * sr))
    y_imp[idx0] = 1.0
    t0_true = idx0 / float(sr)
    stft_i = compute_normalized_stft(
        y_imp, sr=sr, n_fft=win_len, hop_length=hop,
        window_name="hann", zero_pad_factor=1, compute_reassignment=True,
    )
    m_imp = int(np.argmin(np.abs(stft_i["time_frames"] - t0_true)))
    k_imp = int(np.argmax(stft_i["raw_mags"][:, m_imp]))
    t_hat = float(stft_i["reassigned_times"][k_imp, m_imp])
    assert abs(t_hat - t0_true) < 0.5e-3

    # (c) Zero-input silent signal guard
    stft_z = compute_normalized_stft(
        np.zeros(n, dtype=np.float64), sr=sr, n_fft=win_len, hop_length=hop,
        compute_reassignment=True,
    )
    for key in ("reassigned_freqs", "reassigned_times", "decay_rates", "growth_rates"):
        assert np.all(np.isfinite(stft_z[key])), f"{key} has non-finite values"


def test_lp_tracking_bridges_crossing_chirps() -> None:
    """Lagrange & Marchand (2007) Burg LP partial tracking bridges crossing
    chirps without breaking tracks at the intersection.
    """
    dur = 1.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f_up = 300.0 + (900.0 - 300.0) * (t / dur)
    f_dn = 900.0 + (300.0 - 900.0) * (t / dur)
    y = (
        0.5 * np.cos(2.0 * np.pi * np.cumsum(f_up) / SR)
        + 0.4 * np.cos(2.0 * np.pi * np.cumsum(f_dn) / SR + 0.5)
    )
    stft_res = compute_normalized_stft(y, sr=SR, n_fft=NFFT, hop_length=HOP)
    tracks = track_sinusoids(stft_res, threshold=0.01, use_lp=True)

    assert len(tracks) == 2, f"expected 2 continuous tracks, got {len(tracks)}"
    for tr in tracks:
        assert tr.times[0] <= 0.05
        assert tr.times[-1] >= 1.45
    starts_ends = sorted((tr.frequencies[0], tr.frequencies[-1]) for tr in tracks)
    assert abs(starts_ends[0][0] - 300.0) < 15.0 and abs(starts_ends[0][1] - 900.0) < 15.0
    assert abs(starts_ends[1][0] - 900.0) < 15.0 and abs(starts_ends[1][1] - 300.0) < 15.0


def test_lp_tracking_preserves_vibrato_harmonic_continuity() -> None:
    """Burg AR(4) prediction tracks sinusoidal vibrato curvature on the 2nd
    harmonic (440 +- 40 Hz) across >= 150 frames instead of shattering.
    """
    vib = _vibrato_signal(f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harmonics=8, dur=2.5, sr=SR)
    stft_res = compute_normalized_stft(vib, sr=SR, n_fft=NFFT, hop_length=HOP)
    tracks = track_sinusoids(stft_res, threshold=0.01, use_lp=True)

    h2_tracks = [tr for tr in tracks if 380.0 <= tr.mean_frequency <= 500.0]
    assert h2_tracks, "no 2nd-harmonic tracks found"
    longest = max(len(tr.frame_indices) for tr in h2_tracks)
    assert longest >= 150, f"2nd harmonic longest track only {longest} frames"


def test_mq_cubic_phase_reconstructs_nonlinear_chirp() -> None:
    """McAulay & Quatieri (1986) cubic phase interpolation reconstructs a
    nonlinear quadratic chirp with arbitrary initial phase accurately.
    """
    dur = 1.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    phi0 = 0.7
    theta_true = phi0 + 2.0 * np.pi * (300.0 * t + (200.0 / 3.0) * (t ** 3))
    y_true = 0.75 * np.cos(theta_true)

    frame_times = np.arange(0, n, HOP) / SR
    freqs = 300.0 + 200.0 * (frame_times ** 2)
    amps = np.full_like(frame_times, 0.75)
    phases = (
        phi0 + 2.0 * np.pi * (300.0 * frame_times + (200.0 / 3.0) * (frame_times ** 3)) + np.pi
    ) % (2.0 * np.pi) - np.pi

    track = SinusoidalTrack(
        0, 0,
        {"frequency": float(freqs[0]), "amplitude": float(amps[0]), "phase": float(phases[0])},
        float(frame_times[0]),
    )
    for idx in range(1, len(frame_times)):
        track.update(
            idx,
            {"frequency": float(freqs[idx]), "amplitude": float(amps[idx]), "phase": float(phases[idx])},
            float(frame_times[idx]),
        )

    y_mq = synthesize_track(track, n, SR, phase_mode="mq_cubic")
    y_int = synthesize_track(track, n, SR, phase_mode="integral")

    sl = slice(int(0.05 * SR), int(0.95 * SR))
    corr_mq = float(np.corrcoef(y_true[sl], y_mq[sl])[0, 1])
    max_err = float(np.max(np.abs(y_true[sl] - y_mq[sl])))
    assert corr_mq > 0.9999, f"MQ cubic chirp corr={corr_mq}"
    assert max_err < 0.005, f"MQ cubic chirp max_err={max_err}"
    # Integral mode starts at theta=0 rather than measured phi0=0.7 rad
    assert float(np.max(np.abs(y_true[sl] - y_int[sl]))) > 0.1


def test_mq_cubic_phase_stft_roundtrip_chirp() -> None:
    """STFT -> track_sinusoids -> synthesize_track(..., phase_mode='mq_cubic')
    preserves chirp phase across bin crossings using frame-centered phases.
    """
    dur = 1.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    phi0 = 0.73
    f0, f1 = 425.0, 460.0
    theta_true = phi0 + 2.0 * np.pi * (f0 * t + 0.5 * ((f1 - f0) / dur) * (t ** 2))
    y_true = 0.7 * np.cos(theta_true)

    stft_res = compute_normalized_stft(
        y_true, sr=SR, n_fft=NFFT, hop_length=HOP, zero_pad_factor=2,
    )
    tracks = track_sinusoids(stft_res, threshold=0.01)
    assert len(tracks) == 1, f"expected 1 track, got {len(tracks)}"

    y_mq = synthesize_track(tracks[0], n, SR, phase_mode="mq_cubic")
    sl = slice(int(0.1 * SR), int(0.9 * SR))
    corr = float(np.corrcoef(y_true[sl], y_mq[sl])[0, 1])
    assert corr > 0.995, f"STFT MQ roundtrip chirp corr={corr}"

    # Also verify sinusoidal_reconstruction forwards M1 precision options cleanly
    recon = sinusoidal_reconstruction(
        y_true, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        zero_pad_factor=2, use_lp=True, shallow_vibrato_hz=1.5, phase_mode="mq_cubic",
    )
    assert float(recon["correlation"]) > 0.995


def test_mq_cubic_phase_mode_does_not_degrade_heterodyned_vibrato() -> None:
    """Challenge 1: heterodyne-refined glides must use integral phase rather
    than raw STFT center_phase so phase_mode='mq_cubic' does not degrade vibrato.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    inst = 440.0 + 25.0 * np.sin(2.0 * np.pi * 6.0 * t)
    y_vib = 0.7 * np.cos(2.0 * np.pi * np.cumsum(inst) / SR + 0.3)

    stft_res = compute_normalized_stft(
        y_vib, sr=SR, n_fft=NFFT, hop_length=HOP, zero_pad_factor=2,
    )
    tracks = track_sinusoids(stft_res, threshold=0.01, use_lp=True)
    assert tracks
    main_tr = max(tracks, key=lambda tr: len(tr.frame_indices))
    sig, params = refine_track(
        main_tr, y_vib, SR, refine_frequency=True,
        stft_half_window_s=NFFT / 2.0 / SR,
        phase_mode="mq_cubic",
    )
    assert params.get("trajectory_refined") is True
    corr_single = float(np.corrcoef(y_vib, sig)[0, 1])
    assert corr_single > 0.99, f"refine_track mq_cubic vibrato corr={corr_single}"

    vib8 = _vibrato_signal(f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harmonics=8, dur=dur, sr=SR)
    y_mix = 0.8 * vib8 + 0.25 * np.cos(2.0 * np.pi * 1318.5 * t + 0.4)
    recon = sinusoidal_reconstruction(
        y_mix, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1, phase_mode="mq_cubic",
    )
    assert float(recon["correlation"]) > 0.98, (
        f"sinusoidal_reconstruction mq_cubic vibrato+tone corr={recon['correlation']}"
    )


def test_short_stationary_tone_inside_corridor_survives() -> None:
    """Challenge 2: a short independent stationary tone (0.8 s at 660 Hz)
    inside a sustained vibrato harmonic corridor must survive re-testing
    against post-harmonic work_residual rather than being blindly shadowed.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    vib = _vibrato_signal(f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harmonics=8, dur=dur, sr=SR)
    mask = ((t >= 0.7) & (t <= 1.5)).astype(np.float64)
    y = vib + 0.25 * mask * np.cos(2.0 * np.pi * 660.0 * t + 0.4)

    res = sinusoidal_reconstruction(
        y, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1,
    )
    parts = res["fitted_parameters"]
    assert float(res["correlation"]) > 0.96, f"corr={res['correlation']}"
    assert int(res["track_count"]) <= 20, f"track_count={res['track_count']}"
    assert any(
        p.get("model") == "constant"
        and abs(float(p["frequency"]) - 660.0) <= 2.0
        and float(p["amplitude"]) >= 0.12
        for p in parts
    ), f"short 660 Hz stationary tone lost: {parts}"


def test_windowed_multiprocessing_matches_serial_with_m1_kwargs() -> None:
    """Multiprocessing path (workers > 1) pickles and forwards all M1 kwargs
    cleanly, matching serial workers=1 bit-for-bit.
    """
    vib = _vibrato_signal(f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harmonics=8, dur=2.5, sr=SR)
    kwargs = dict(
        n_fft=NFFT,
        hop_length=HOP,
        add_noise_layer=False,
        window_s=1.0,
        zero_pad_factor=2,
        use_lp=True,
        shallow_vibrato_hz=1.5,
        phase_mode="mq_cubic",
    )
    r1 = sinusoidal_reconstruction(vib, SR, workers=1, **kwargs)
    r2 = sinusoidal_reconstruction(vib, SR, workers=2, **kwargs)
    assert r2["track_count"] == r1["track_count"]
    np.testing.assert_allclose(r2["audio"], r1["audio"], atol=1e-12)


def test_lp_tracking_bridges_amplitude_dropout() -> None:
    """Challenge 4: use_lp=True must bridge 100-135 ms mid and 120 ms early
    amplitude dropouts on a 300->600 Hz chirp into 1 continuous track.
    """
    dur = 1.2
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    inst = 300.0 + (600.0 - 300.0) * (t / dur)
    y_clean = 0.7 * np.cos(2.0 * np.pi * np.cumsum(inst) / SR)

    for drop_center_s, drop_ms in ((0.6, 100), (0.6, 135), (0.2, 120)):
        half = 0.5 * (drop_ms / 1000.0)
        y = y_clean.copy()
        y[np.abs(t - drop_center_s) < half] = 0.0
        stft_res = compute_normalized_stft(y, sr=SR, n_fft=NFFT, hop_length=HOP)
        n_frames = stft_res["raw_mags"].shape[1]
        tracks = track_sinusoids(stft_res, threshold=0.01, use_lp=True)
        assert len(tracks) == 1, (
            f"drop_center={drop_center_s}s drop_ms={drop_ms}: expected 1 track, got {len(tracks)}"
        )
        tr = tracks[0]
        assert tr.frame_indices[0] == 0
        assert tr.frame_indices[-1] == n_frames - 1
        assert len(tr.frame_indices) >= n_frames - 7


def test_lp_tracking_bridges_steep_crossing_chirps() -> None:
    """Challenge 4: use_lp=True bridges steep 1600 Hz/s crossing chirps
    (200 <-> 1800 Hz over 1.0 s) without fragmenting either main chirp.
    """
    dur = 1.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f_up = 200.0 + 1600.0 * (t / dur)
    f_dn = 1800.0 - 1600.0 * (t / dur)
    y = (
        0.5 * np.cos(2.0 * np.pi * np.cumsum(f_up) / SR)
        + 0.4 * np.cos(2.0 * np.pi * np.cumsum(f_dn) / SR + 0.5)
    )
    stft_res = compute_normalized_stft(y, sr=SR, n_fft=NFFT, hop_length=HOP)
    n_frames = stft_res["raw_mags"].shape[1]
    tracks = track_sinusoids(stft_res, threshold=0.01, use_lp=True)

    long_tracks = [tr for tr in tracks if len(tr.frame_indices) >= 75]
    assert len(long_tracks) >= 2, (
        f"expected >=2 continuous (>=75 frame) tracks, got lengths "
        f"{[len(tr.frame_indices) for tr in tracks]}"
    )
    up_ok = any(
        tr.frame_indices[0] <= 2 and tr.frame_indices[-1] >= n_frames - 3
        and tr.frequencies[0] < 260.0 and tr.frequencies[-1] > 1740.0
        for tr in long_tracks
    )
    dn_ok = any(
        tr.frame_indices[0] <= 2 and tr.frame_indices[-1] >= n_frames - 3
        and tr.frequencies[0] > 1700.0 and tr.frequencies[-1] < 260.0
        for tr in long_tracks
    )
    assert up_ok and dn_ok, (
        f"steep crossing chirps fragmented: "
        f"{[(tr.frame_indices[0], tr.frame_indices[-1], round(tr.frequencies[0], 1), round(tr.frequencies[-1], 1)) for tr in tracks]}"
    )


def test_vibrato_plus_independent_tone_zero_pad_and_lp() -> None:
    """Reviewer Challenge 2: use_lp=True with zero_pad_factor=1 and 2 must
    not degrade 8-harmonic vibrato + crossing 1318.5 Hz independent tone via
    Swiss-cheese caustic chaining.
    """
    dur = 2.5
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    vib = _vibrato_signal(f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harmonics=8, dur=dur, sr=SR)
    f_indep = 1318.5
    tone = 0.25 * np.cos(2.0 * np.pi * f_indep * t + 0.4)

    for scale in (1.0, 0.8):
        y = scale * vib + tone
        for f_zp in (1, 2):
            res = sinusoidal_reconstruction(
                y, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
                window_s=2.5, workers=1, zero_pad_factor=f_zp, use_lp=True,
            )
            parts = res["fitted_parameters"]
            assert float(res["correlation"]) > 0.99, (
                f"scale={scale}, f_zp={f_zp}: corr={res['correlation']}"
            )
            for m in range(1, 9):
                assert any(
                    abs(float(p["frequency"]) - m * 220.0) <= 25.0 for p in parts
                ), f"scale={scale}, f_zp={f_zp}: harmonic {m} missing"
            assert any(
                abs(float(p["frequency"]) - f_indep) <= 2.0
                and float(p["amplitude"]) > 0.20
                for p in parts
            ), f"scale={scale}, f_zp={f_zp}: 1318.5 Hz tone degraded: {parts}"


def test_lp_tracking_preserves_deep_330hz_vibrato() -> None:
    """Deep/high-slope 330 +- 30 Hz vibrato benefits from LP tracking without
    caustic explosion (corr > 0.985, track_count <= 20).
    """
    vib = _vibrato_signal(f0=330.0, dev_hz=30.0, rate_hz=6.0, n_harmonics=8, dur=2.5, sr=SR)
    res = sinusoidal_reconstruction(
        vib, SR, n_fft=NFFT, hop_length=HOP, add_noise_layer=False,
        window_s=2.5, workers=1, use_lp=True,
    )
    assert float(res["correlation"]) > 0.985, f"corr={res['correlation']}"
    assert int(res["track_count"]) <= 20, f"track_count={res['track_count']}"


# ---------------------------------------------------------------------------
# M1 edge cases: corridor shadowing must re-test, not pre-judge (Bug A) and
# must compare against the net energy inside the active window (Bug B).
# ---------------------------------------------------------------------------

def _m1_base_glide(n: int, sr: int, t0: float = 0.2, t1: float = 1.8,
                   f0: float = 220.0, dev: float = 20.0, rate: float = 6.0,
                   amp: float = 0.7, tid: int = 0):
    grid = np.arange(n, dtype=np.float64) / sr
    inst = f0 + dev * np.sin(2.0 * np.pi * rate * grid)
    theta = 2.0 * np.pi * np.cumsum(inst) / sr
    win = ((grid >= t0) & (grid <= t1)).astype(np.float64)
    sig = amp * win * np.cos(theta)
    times = np.linspace(t0, t1, 33)
    tf = f0 + dev * np.sin(2.0 * np.pi * rate * times)
    ta = np.full_like(times, amp)
    params = {
        "frequency": f0,
        "model": "glide",
        "trajectory": {"t": times.tolist(), "f_hz": tf.tolist(), "a": ta.tolist()},
        "trajectory_refined": True,
        "start_time": t0,
        "end_time": t1,
        "projection_gain": amp,
        "amplitude": amp,
        "envelope_a0": amp,
        "envelope_decay": 0.0,
    }
    tr = SinusoidalTrack(tid, 0, {"frequency": f0, "amplitude": amp, "phase": 0.0}, t0)
    for i in range(1, len(times)):
        tr.update(i, {"frequency": float(tf[i]), "amplitude": amp, "phase": 0.0},
                  float(times[i]))
    return tr, params, sig


def _m1_suspect(n: int, sr: int, freq: float, t0: float, t1: float,
                amp: float, decay: float, model: str, spread: float,
                tid: int = 1):
    grid = np.arange(n, dtype=np.float64) / sr
    hold_s = min(1.5, float(np.log(100.0) / decay)) if decay > 0.0 else 0.25
    support_end = t1 + hold_s
    env = ((grid >= t0) & (grid <= support_end)).astype(np.float64)
    amp_env = amp * np.exp(-decay * np.maximum(grid - t0, 0.0))
    sig = amp_env * env * np.cos(2.0 * np.pi * freq * grid + 0.4)
    times = np.linspace(t0, t1, 25)
    params = {
        "frequency": freq,
        "model": model,
        "freq_spread_hz": spread,
        "start_time": t0,
        "end_time": t1,
        "projection_gain": amp,
        "amplitude": amp,
        "envelope_a0": amp,
        "envelope_decay": decay,
    }
    tr = SinusoidalTrack(tid, 0, {"frequency": freq, "amplitude": amp, "phase": 0.0}, t0)
    for i in range(1, len(times)):
        tr.update(i, {"frequency": freq, "amplitude": amp, "phase": 0.0},
                  float(times[i]))
    return tr, params, sig


def _m1_residual_with_harmonics(n, sr, f0=220.0, dev=20.0, rate=6.0,
                                t0=0.2, t1=1.8):
    grid = np.arange(n, dtype=np.float64) / sr
    win = ((grid >= t0) & (grid <= t1)).astype(np.float64)
    out = np.zeros(n, dtype=np.float64)
    for m in (2, 3, 4, 5):
        inst = m * (f0 + dev * np.sin(2.0 * np.pi * rate * grid))
        out += (0.5 / m) * win * np.cos(2.0 * np.pi * np.cumsum(inst) / sr)
    return out


def _m1_active_window_signature(sig, n, sr, t0, t1, stft_half_window_s=0.05):
    """The slice of a decaying partial's signal that refine_track actually fits."""
    start = max(0, int(max(0.0, t0 - stft_half_window_s) * sr))
    end = min(n, int(t1 * sr) + int(0.25 * sr))
    return np.pad(sig[start:end], (start, n - end))


def _m1_fit_with_fixed_suspect(monkeypatch, suspect_id, sig2, pr2):
    real_refine = sm.refine_track

    def _fake(track, reference, sr, **kwargs):
        if int(track.track_id) == suspect_id:
            return sig2.copy(), dict(pr2)
        return real_refine(track, reference, sr, **kwargs)

    monkeypatch.setattr(sm, "refine_track", _fake)


def test_bug_a_preexpand_glide_corridor_tone_is_retested(monkeypatch) -> None:
    """Bug A: caustic edge frames can push a genuine stationary corridor
    tone's pre-expand model to 'glide'. It must still be re-tested against
    post-harmonic work_residual, not blindly shadowed by a pre-expand model
    check. Regression for DEAD_ENDS M1 iteration 3.
    """
    sr, dur = SR, 2.5
    n = int(dur * sr)
    base_tr, base_pr, base_sig = _m1_base_glide(n, sr)
    sus_tr, sus_pr, sus_sig = _m1_suspect(
        n, sr, freq=700.0, t0=0.3, t1=0.9, amp=0.4, decay=0.0,
        model="glide", spread=8.0, tid=1,
    )
    assert sus_pr["model"] == "glide"  # contaminated pre-expand state
    residual = _m1_residual_with_harmonics(n, sr)

    sig2 = _m1_active_window_signature(sus_sig, n, sr, 0.3, 0.9)
    pr2 = dict(sus_pr, model="constant", projection_gain=0.9)
    _m1_fit_with_fixed_suspect(monkeypatch, 1, sig2, pr2)

    accepted = [(base_tr, base_pr, base_sig, 0.0),
                (sus_tr, sus_pr, sus_sig, 0.0)]
    kept, n_harm, shadowed = sm._expand_harmonic_glides(
        accepted, residual.copy(), sr, n, 0.0,
        stft_half_window_s=0.05, glide_tolerance_hz=6.0,
    )
    assert n_harm >= 3, f"fixture failed: only {n_harm} harmonics accepted"
    assert any(it[0].track_id == 1 for it in kept), (
        "genuine stationary corridor tone was shadowed because its "
        f"pre-expand model was 'glide' (shadowed={shadowed})"
    )


def test_bug_b_decaying_corridor_tone_kept_against_net_window_drop(monkeypatch) -> None:
    """Bug B: a decaying stationary corridor tone's orig_sg carries a long
    decay tail outside the active fit window. The re-test must compare the
    retained drop against the net/masked energy drop inside that window, not
    the full tail-inflated sum(orig_sg**2). Regression for DEAD_ENDS M1 iter 3.
    """
    sr, dur = SR, 2.5
    n = int(dur * sr)
    base_tr, base_pr, base_sig = _m1_base_glide(n, sr)
    sus_tr, sus_pr, sus_sig = _m1_suspect(
        n, sr, freq=700.0, t0=0.5, t1=0.6, amp=0.6, decay=0.2,
        model="constant", spread=0.0, tid=1,
    )
    residual = _m1_residual_with_harmonics(n, sr)

    full_energy = float(np.sum(sus_sig ** 2))
    sig2 = _m1_active_window_signature(sus_sig, n, sr, 0.5, 0.6)
    window_energy = float(np.sum(sig2 ** 2))
    # The tail must dominate the full-signal energy for this fixture to
    # exercise the bug (otherwise the old 0.5*sum(orig_sg**2) test passes).
    assert window_energy < 0.5 * full_energy, (
        f"fixture: window {window_energy:.4f} vs full {full_energy:.4f}"
    )
    pr2 = dict(sus_pr, model="constant", projection_gain=0.9)
    _m1_fit_with_fixed_suspect(monkeypatch, 1, sig2, pr2)

    accepted = [(base_tr, base_pr, base_sig, 0.0),
                (sus_tr, sus_pr, sus_sig, 0.0)]
    kept, n_harm, shadowed = sm._expand_harmonic_glides(
        accepted, residual.copy(), sr, n, 0.0,
        stft_half_window_s=0.05, glide_tolerance_hz=6.0,
    )
    assert n_harm >= 3
    assert any(it[0].track_id == 1 for it in kept), (
        "decaying stationary corridor tone was dropped because the "
        f"comparison used the tail-inflated full energy (shadowed={shadowed})"
    )










