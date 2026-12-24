"""Deterministic closed-form synthetic audio signal oracles (O1-O11) for opaque-box E2E tests."""

from __future__ import annotations

import base64
import io
import wave
from typing import Tuple

import numpy as np
from scipy import signal


def to_pcm16_wav_bytes(y: np.ndarray, sr: int = 22050) -> bytes:
    """Encode a 1D float signal into mono PCM16 RIFF/WAVE bytes."""
    arr = np.asarray(y, dtype=np.float64)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_wav_b64(b64_str: str) -> Tuple[np.ndarray, int]:
    """Decode base64-encoded RIFF/WAVE bytes into float64 [-1, 1] samples and sample rate."""
    raw = base64.b64decode(b64_str)
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE payload")
    buf = io.BytesIO(raw)
    with wave.open(buf, "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        frames = wf.readframes(nframes)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, int(sr)


def oracle_pure_sinusoid(
    sr: int = 22050,
    dur: float = 2.5,
    f0: float = 440.0,
    amp: float = 0.6,
    phase: float = 0.3,
) -> Tuple[np.ndarray, int]:
    """O1: Pure stationary sinusoid y(t) = A * cos(2*pi*f0*t - phi)."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    y = amp * np.cos(2.0 * np.pi * f0 * t - phase)
    return y, sr


def oracle_exact_triad(
    sr: int = 44100,
    dur: float = 2.0,
    target_peak: float = 0.95,
) -> Tuple[np.ndarray, int]:
    """O2: Closed-form exponentially damped A-major triad scaled to target_peak."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    components = (
        (440.0, 0.60, 1.10, 0.0),
        (554.365, 0.35, 1.45, np.pi / 4.0),
        (659.255, 0.25, 1.80, np.pi / 2.0),
    )
    y = np.zeros_like(t)
    for freq, amp, lam, phi in components:
        y += amp * np.exp(-lam * t) * np.sin(2.0 * np.pi * freq * t + phi)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.0:
        y = y * (float(target_peak) / peak)
    return y, sr


def oracle_damped_cosine(
    sr: int = 22050,
    dur: float = 2.5,
    f0: float = 261.63,
    amp: float = 0.7,
    lam: float = 2.4,
    t0: float = 0.4,
    phi: float = 0.25,
) -> Tuple[np.ndarray, int]:
    """O3: One-sided damped cosine starting at onset t0."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    dt = np.maximum(t - t0, 0.0)
    gate = (t >= t0).astype(np.float64)
    y = amp * gate * np.exp(-lam * dt) * np.cos(2.0 * np.pi * f0 * dt - phi)
    return y, sr


def oracle_vibrato_and_glide(
    sr: int = 22050,
    dur: float = 2.5,
    f0: float = 220.0,
    dev_hz: float = 20.0,
    rate_hz: float = 6.0,
    n_harm: int = 8,
) -> Tuple[np.ndarray, int]:
    """O4a: Harmonic stack with sinusoidal FM vibrato (D10 benchmark)."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f_base = f0 + dev_hz * np.sin(2.0 * np.pi * rate_hz * t)
    y = np.zeros(n, dtype=np.float64)
    for m in range(1, n_harm + 1):
        f_m = m * f_base
        phase = 2.0 * np.pi * np.cumsum(f_m) / sr
        y += (0.5 / m) * np.cos(phase)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.0:
        y = y * (0.9 / peak)
    return y, sr


def oracle_linear_chirp(
    sr: int = 22050,
    dur: float = 2.5,
    f0: float = 200.0,
    f1: float = 600.0,
    amp: float = 0.65,
) -> Tuple[np.ndarray, int]:
    """O4b: Continuous linear pitch glide from f0 to f1."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f_inst = f0 + (f1 - f0) * (t / max(dur, 1e-6))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    return amp * np.cos(phase), sr


def oracle_harmonic_string(
    sr: int = 22050,
    dur: float = 3.0,
    f0: float = 110.0,
    stiffness: float = 3e-4,
    t0: float = 0.25,
    n_harm: int = 10,
) -> Tuple[np.ndarray, int]:
    """O5: Stiff harmonic string with frequency-dependent modal damping."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    dt = np.maximum(t - t0, 0.0)
    gate = (t >= t0).astype(np.float64)
    y = np.zeros_like(t)
    for m in range(1, n_harm + 1):
        f_m = m * f0 * np.sqrt(1.0 + stiffness * (m ** 2))
        sigma_m = 0.6 + 0.0012 * f_m
        amp_m = 0.65 / (m ** 1.1)
        y += amp_m * gate * np.exp(-sigma_m * dt) * np.cos(2.0 * np.pi * f_m * dt + 0.2 * m)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.85:
        y = y * (0.85 / peak)
    return y, sr


def oracle_percussive_hit(
    sr: int = 22050,
    dur: float = 2.0,
    hit_times: Tuple[float, ...] = (0.25, 1.0, 1.5),
) -> Tuple[np.ndarray, int]:
    """O6: Multi-mode percussive body + short broadband strike exciter bursts."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    modes = ((185.0, 0.55, 18.0), (342.0, 0.35, 26.0), (517.0, 0.22, 34.0))
    sos = signal.butter(4, [1500.0, 8000.0], btype="bandpass", fs=sr, output="sos")
    for k, tk in enumerate(hit_times):
        dt = np.maximum(t - tk, 0.0)
        gate = (t >= tk).astype(np.float64)
        for freq, amp, lam in modes:
            y += amp * gate * np.exp(-lam * dt) * np.sin(2.0 * np.pi * freq * dt)
        rng = np.random.default_rng(100 + k)
        burst = signal.sosfilt(sos, rng.standard_normal(n))
        burst_pk = float(np.max(np.abs(burst))) or 1.0
        burst = (burst / burst_pk) * 0.35 * gate * np.exp(-65.0 * dt)
        y += burst
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.9:
        y = y * (0.9 / peak)
    return y, sr


def oracle_shaped_erb_noise(
    sr: int = 22050,
    dur: float = 2.5,
    seed: int = 101,
) -> Tuple[np.ndarray, int]:
    """O7: Smoothly band-shaped stochastic noise with active bursts and a quiet gap."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec_shape = (
        0.5 * np.exp(-0.5 * ((freqs - 350.0) / 140.0) ** 2)
        + 0.8 * np.exp(-0.5 * ((freqs - 1800.0) / 450.0) ** 2)
        + 0.6 * np.exp(-0.5 * ((freqs - 5500.0) / 1100.0) ** 2)
    )
    shaped = np.fft.irfft(np.fft.rfft(white) * spec_shape, n=n)
    pk = float(np.max(np.abs(shaped))) or 1.0
    shaped = shaped / pk

    # Uneven smooth temporal envelope: active in [0.1, 0.6] & [1.6, 2.2], quiet in [0.8, 1.4]
    env = np.full(n, 0.02, dtype=np.float64)
    env += 0.63 * np.exp(-((t - 0.35) / 0.16) ** 4)
    env += 0.63 * np.exp(-((t - 1.90) / 0.18) ** 4)
    return shaped * env, sr


def oracle_silence(sr: int = 22050, dur: float = 2.5) -> Tuple[np.ndarray, int]:
    """O8a: Exact silence."""
    return np.zeros(int(round(dur * sr)), dtype=np.float64), sr


def oracle_near_zero(sr: int = 22050, dur: float = 2.5, amp: float = 1e-10) -> Tuple[np.ndarray, int]:
    """O8b: Sub-floor near-zero signal."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    return amp * np.sin(2.0 * np.pi * 440.0 * t), sr


def oracle_clipped(sr: int = 22050, dur: float = 2.5) -> Tuple[np.ndarray, int]:
    """O9: Hard-clipped harmonic waveform at +/-1.0 rails."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    raw = 2.2 * np.sin(2.0 * np.pi * 110.0 * t) + 0.8 * np.sin(2.0 * np.pi * 330.0 * t)
    return np.clip(raw, -1.0, 1.0), sr


def oracle_high_freq_44k(sr: int = 44100, dur: float = 2.5) -> Tuple[np.ndarray, int]:
    """O10: 44.1 kHz signal containing partials above 11.025 kHz."""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    y = (
        0.5 * np.cos(2.0 * np.pi * 12500.0 * t)
        + 0.35 * np.cos(2.0 * np.pi * 15800.0 * t)
        + 0.25 * np.cos(2.0 * np.pi * 440.0 * t)
    )
    peak = float(np.max(np.abs(y))) or 1.0
    if peak > 0.9:
        y = y * (0.9 / peak)
    return y, sr


def oracle_multi_component_mixture(sr: int = 22050, dur: float = 6.0) -> Tuple[np.ndarray, int]:
    """O11: Multi-component mix combining damped harmonic bass, vibrato glide lead, drums, and noise."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)

    # (a) Damped harmonic bass string on 1.5s intervals
    for t0 in np.arange(0.0, dur - 0.1, 1.5):
        dt = np.maximum(t - t0, 0.0)
        gate = (t >= t0).astype(np.float64)
        for m in range(1, 5):
            y += (0.28 / m) * gate * np.exp(-(1.2 + 0.3 * m) * dt) * np.cos(
                2.0 * np.pi * (82.41 * m) * dt
            )

    # (b) Continuous vibrato/glide lead in [0.5, dur - 0.3]
    lead_start, lead_end = 0.5, max(1.0, dur - 0.3)
    lead_span = max(lead_end - lead_start, 1e-6)
    lead_u = np.clip((t - lead_start) / lead_span, 0.0, 1.0)
    f_lead = 330.0 + 110.0 * lead_u + 14.0 * np.sin(2.0 * np.pi * 5.5 * t)
    lead_gate = ((t >= lead_start) & (t <= lead_end)).astype(np.float64)
    lead_env = lead_gate * np.sin(np.pi * lead_u) ** 0.25
    y += 0.25 * lead_env * np.cos(2.0 * np.pi * np.cumsum(f_lead) / sr)

    # (c) Percussive hits every 0.75s
    hit_times = tuple(float(x) for x in np.arange(0.0, dur - 0.1, 0.75))
    hits, _ = oracle_percussive_hit(sr=sr, dur=dur, hit_times=hit_times)
    y += 0.45 * hits

    # (d) Shaped hi-hat noise bursts on offbeats
    rng = np.random.default_rng(707)
    sos_hat = signal.butter(4, [4500.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    hat_noise = signal.sosfilt(sos_hat, rng.standard_normal(n))
    hat_pk = float(np.max(np.abs(hat_noise))) or 1.0
    hat_noise = hat_noise / hat_pk
    for ht in np.arange(0.375, dur - 0.05, 0.75):
        dt = np.maximum(t - ht, 0.0)
        gate = (t >= ht).astype(np.float64)
        y += 0.16 * gate * np.exp(-38.0 * dt) * hat_noise

    peak = float(np.max(np.abs(y))) or 1.0
    if peak > 0.92:
        y = y * (0.92 / peak)
    return y, sr
