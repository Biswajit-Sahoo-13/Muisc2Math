"""Spectral analysis engine with exact window normalization and sub-bin parabolic interpolation.

Adheres to DSP principles:
1. True Amplitude Recovery: Division by window coherent gain (0.5 * sum(w[n]))
2. Sub-Bin Frequency Accuracy: Parabolic interpolation on log-magnitudes
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import scipy.signal as signal
import librosa


CQIFFT_FREQ_COEFS: Dict[Tuple[str, int], Tuple[float, ...]] = {
    ("hann", 1): (
        0.9242127305241868,
        0.2283860477420836,
        0.22975819189202448,
        -0.010194071589821701,
        1.147466606850522,
    ),
    ("hann", 2): (
        0.983403656037955,
        0.06291350614325138,
        0.012827012207603277,
        0.004238078736083055,
    ),
    ("hann", 4): (
        0.9959724179931632,
        0.015905823891351766,
        0.0008039135751388282,
        5.640022250129152e-05,
    ),
    ("blackman", 1): (
        0.9666943056493812,
        0.12000919968359738,
        0.04441172982110892,
        0.03370935676531507,
    ),
    ("blackman", 2): (
        0.9920811439776069,
        0.030921070109812075,
        0.0029179437387817702,
        0.000397732616906087,
    ),
    ("blackman", 4): (
        0.9980439317696191,
        0.007778205757312802,
        0.0001828123918153858,
        5.824505595870588e-06,
    ),
}

CQIFFT_AMP_COEFS: Dict[Tuple[str, int], Tuple[float, float, float]] = {
    ("hann", 1): (
        0.9999886769789041,
        -0.16566294053320296,
        0.07799853104913841,
    ),
    ("hann", 2): (
        1.000000068120985,
        -0.00825154095415737,
        0.007606703833268713,
    ),
    ("hann", 4): (
        1.0000000012562014,
        -0.0004902973676688102,
        0.0004815102243257931,
    ),
    ("blackman", 1): (
        0.9999999079142956,
        -0.05306936069444648,
        0.045378591127452045,
    ),
    ("blackman", 2): (
        1.0000000083508305,
        -0.0030222959600999617,
        0.002925942824566272,
    ),
    ("blackman", 4): (
        1.000000000158212,
        -0.0001847567279682784,
        0.00018332306245065732,
    ),
}


def cqifft_correct(
    p_hat: float,
    raw_peak_mag: float,
    window_name: str = "hann",
    zero_pad_factor: float = 1,
) -> Tuple[float, float]:
    """Calibrated Abe & Smith (2004) CQIFFT frequency & amplitude bias correction.

    Given a raw log-magnitude parabolic bin offset ``p_hat`` and raw interpolated
    magnitude ``raw_peak_mag``, returns ``(p_corrected, corrected_raw_mag)``.
    """
    wname = window_name.lower()
    if wname == "hanning":
        wname = "hann"
    f_zp_round = int(round(zero_pad_factor))
    key = (wname, f_zp_round) if abs(zero_pad_factor - f_zp_round) < 1e-6 else (wname, 0)
    f_coefs = CQIFFT_FREQ_COEFS.get(key)
    a_coefs = CQIFFT_AMP_COEFS.get(key)
    if f_coefs is None or a_coefs is None:
        return float(np.clip(p_hat, -0.5, 0.5)), float(raw_peak_mag)

    p2 = float(p_hat) * float(p_hat)
    p_corr = 0.0
    p_pow = float(p_hat)
    for c in f_coefs:
        p_corr += c * p_pow
        p_pow *= p2
    p_corr = float(np.clip(p_corr, -0.5, 0.5))

    p_corr2 = p_corr * p_corr
    a0, a2, a4 = a_coefs
    amp_scale = a0 + a2 * p_corr2 + a4 * (p_corr2 * p_corr2)
    return p_corr, float(raw_peak_mag * amp_scale)


def load_audio(
    file_path: Union[str, Path],
    target_sr: Optional[int] = 44100,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Loads audio from file, converts to mono float64, and resamples if target_sr is provided."""
    y, sr = librosa.load(str(file_path), sr=target_sr, mono=mono, dtype=np.float64)
    return y, sr


def hpss(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``librosa.effects.hpss``, ``(harmonic, percussive)``, for a sound of any length.

    D18: below 1536 samples the spectrogram has two or three steps, and half the
    median filter's window (15 steps) is at least four times that. SciPy then
    reads one step before the start of the data. At two steps 26% of its values
    were wrong, and GitHub's Windows tests died there with an access violation.
    A sound that short comes back whole, as harmonic.
    """
    if len(y) < 1536:
        return y, np.zeros_like(y)
    return librosa.effects.hpss(y)


def compute_normalized_stft(
    y: np.ndarray,
    sr: int = 44100,
    n_fft: int = 4096,
    hop_length: int = 1024,
    window_name: str = "hann",
    zero_pad_factor: int = 1,
    compute_reassignment: bool = False,
) -> Dict[str, Any]:
    """Computes STFT with exact coherent gain window normalization.

    Coherent gain factor:
        W_coherent = 0.5 * sum(w[n])
    Dividing raw STFT magnitudes by W_coherent yields true physical sine amplitudes.
    """
    win_length = int(n_fft)
    f_zp = max(1, int(zero_pad_factor))
    n_fft_padded = win_length * f_zp

    w = signal.get_window(window_name, win_length)
    coherent_gain = 0.5 * np.sum(w)

    # Compute complex STFT
    stft_matrix = librosa.stft(
        y,
        n_fft=n_fft_padded,
        hop_length=hop_length,
        win_length=win_length,
        window=w,
        center=True,
        pad_mode="reflect",
    )

    raw_mags = np.abs(stft_matrix)
    normalized_mags = raw_mags / coherent_gain
    phases = np.angle(stft_matrix)

    freq_bins = librosa.fft_frequencies(sr=sr, n_fft=n_fft_padded)
    time_frames = librosa.frames_to_time(
        np.arange(stft_matrix.shape[1]),
        sr=sr,
        hop_length=hop_length,
    )

    out: Dict[str, Any] = {
        "stft": stft_matrix,
        "raw_mags": raw_mags,
        "normalized_mags": normalized_mags,
        "phases": phases,
        "freq_bins": freq_bins,
        "time_frames": time_frames,
        "coherent_gain": coherent_gain,
        "sr": sr,
        "n_fft": n_fft_padded,
        "win_length": win_length,
        "zero_pad_factor": f_zp,
        "window_name": window_name,
        "hop_length": hop_length,
    }

    if compute_reassignment:
        idx_n = np.arange(win_length, dtype=np.float64)
        wname = window_name.lower()
        if wname in ("hann", "hanning"):
            dw = (np.pi / win_length) * np.sin(2.0 * np.pi * idx_n / win_length)
        elif wname == "blackman":
            dw = (
                (np.pi / win_length) * np.sin(2.0 * np.pi * idx_n / win_length)
                - 0.32 * (np.pi / win_length) * np.sin(4.0 * np.pi * idx_n / win_length)
            )
        else:
            dw = np.gradient(w)
        tw = (idx_n - win_length / 2.0) * w

        s_dw = librosa.stft(
            y,
            n_fft=n_fft_padded,
            hop_length=hop_length,
            win_length=win_length,
            window=dw,
            center=True,
            pad_mode="reflect",
        )
        s_tw = librosa.stft(
            y,
            n_fft=n_fft_padded,
            hop_length=hop_length,
            win_length=win_length,
            window=tw,
            center=True,
            pad_mode="reflect",
        )
        eps_mag = max(1e-12, 1e-10 * float(np.max(raw_mags))) if raw_mags.size else 1e-12
        valid = raw_mags > eps_mag
        denom = np.where(valid, stft_matrix, 1.0 + 0.0j)
        ratio_d = np.where(valid, s_dw / denom, 0.0 + 0.0j)
        ratio_t = np.where(valid, s_tw / denom, 0.0 + 0.0j)

        reassigned_freqs = np.clip(
            freq_bins[:, None] - (sr / (2.0 * np.pi)) * np.imag(ratio_d),
            0.0,
            sr / 2.0,
        )
        reassigned_times = time_frames[None, :] + np.real(ratio_t) / float(sr)
        decay_rates = np.real(ratio_d) * float(sr)
        out["reassigned_freqs"] = reassigned_freqs
        out["reassigned_times"] = reassigned_times
        out["decay_rates"] = decay_rates
        out["growth_rates"] = -decay_rates

    return out


def find_parabolic_peaks(
    raw_mags_frame: np.ndarray,
    coherent_gain: float,
    sr: int,
    n_fft: int,
    phase_frame: Optional[np.ndarray] = None,
    threshold: float = 0.005,
    min_bin_distance: int = 3,
    max_peaks: int = 40,
    window_name: str = "hann",
    zero_pad_factor: int = 1,
    apply_cqifft: bool = True,
    reassigned_freqs_frame: Optional[np.ndarray] = None,
    reassigned_times_frame: Optional[np.ndarray] = None,
    decay_rates_frame: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """Detects spectral peaks and applies parabolic interpolation on log-magnitudes.

    Given a local peak bin k and neighbors k-1, k+1:
        alpha = ln(|X[k-1]|)
        beta  = ln(|X[k]|)
        gamma = ln(|X[k+1]|)
        p = 0.5 * (alpha - gamma) / (alpha - 2*beta + gamma)
        f_true = (k + p) * sr / n_fft
        true_log_mag = beta - 0.25 * (alpha - gamma) * p
        A = exp(true_log_mag) / coherent_gain
    """
    # Find local maxima bins (scale distance by zero_pad_factor so broadened mainlobes don't split)
    min_height = threshold * coherent_gain
    eff_distance = max(1, int(round(min_bin_distance * max(1, int(round(zero_pad_factor))))))
    peak_bins, _ = signal.find_peaks(
        raw_mags_frame,
        height=min_height,
        distance=eff_distance,
    )

    results: List[Dict[str, float]] = []
    n_bins = len(raw_mags_frame)
    eps = 1e-12

    for k in peak_bins:
        # Avoid boundary bins where neighbors are missing
        if k <= 0 or k >= n_bins - 1:
            continue

        m_prev = raw_mags_frame[k - 1]
        m_curr = raw_mags_frame[k]
        m_next = raw_mags_frame[k + 1]

        # Parabolic interpolation in log space
        alpha = np.log(max(m_prev, eps))
        beta = np.log(max(m_curr, eps))
        gamma = np.log(max(m_next, eps))

        denom = alpha - 2.0 * beta + gamma
        if abs(denom) > 1e-12:
            p_hat = float(np.clip(0.5 * (alpha - gamma) / denom, -0.5, 0.5))
        else:
            p_hat = 0.0

        true_log_mag = beta - 0.25 * (alpha - gamma) * p_hat
        raw_peak = float(np.exp(true_log_mag))
        if apply_cqifft:
            p, raw_peak = cqifft_correct(
                p_hat, raw_peak, window_name=window_name, zero_pad_factor=zero_pad_factor
            )
        else:
            p = p_hat

        f_true = float((k + p) * sr / n_fft)
        amp_true = float(raw_peak / coherent_gain)

        # Estimate phase at peak (buffer-start `phase` and frame-center `center_phase`)
        if phase_frame is not None:
            phi = float((phase_frame[k] - np.pi * p + np.pi) % (2.0 * np.pi) - np.pi)
            center_phi = float(
                (phase_frame[k] + np.pi * (int(k) % 2) + np.pi) % (2.0 * np.pi) - np.pi
            )
        else:
            phi = 0.0
            center_phi = 0.0

        entry: Dict[str, float] = {
            "frequency": f_true,
            "amplitude": amp_true,
            "phase": phi,
            "center_phase": center_phi,
            "bin": int(k),
            "raw_mag": raw_peak,
        }
        if reassigned_freqs_frame is not None:
            entry["reassigned_frequency"] = float(reassigned_freqs_frame[k])
        if reassigned_times_frame is not None:
            entry["reassigned_time"] = float(reassigned_times_frame[k])
        if decay_rates_frame is not None:
            entry["decay_rate"] = float(decay_rates_frame[k])
        results.append(entry)

    # Sort descending by amplitude and cap to max_peaks
    results.sort(key=lambda item: item["amplitude"], reverse=True)
    return results[:max_peaks]
