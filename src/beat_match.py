"""Does it have the same beat? An independent check of a recreation.

Everything here listens to audio only. None of it reads the beat equations or
shares code with the extractor, so a wrong grid cannot grade itself: hits come
from librosa's onset detector, the bass pitch from the spectrum of the
low-passed sound, the drop from the loudness curve.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim == 2 else x


def _hits(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    return librosa.onset.onset_detect(y=x, sr=sr, hop_length=256, units="time")


def _found(a: np.ndarray, b: np.ndarray, tol: float) -> float:
    """Share of the hits in ``a`` that have a hit in ``b`` within ``tol``."""
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.mean(np.min(np.abs(a[:, None] - b[None, :]), axis=1) <= tol))


def _bass_track(x: np.ndarray, sr: int) -> tuple:
    """Strongest frequency below 150 Hz every 50 ms, with its strength."""
    k = sr // 1000
    m = 1 << int(np.ceil(np.log2(x.size)))
    f = np.fft.rfftfreq(m, 1.0 / sr)
    low = np.fft.irfft(np.fft.rfft(x, m) * (f < 170.0), m)[: x.size: k]
    fs = sr / k
    win, hop = int(0.16 * fs), int(0.05 * fs)
    w = np.hanning(win)
    grid = np.fft.rfftfreq(8192, 1.0 / fs)
    band = (grid >= 28.0) & (grid <= 150.0)
    freqs, power = [], []
    for i in range(0, low.size - win, hop):
        mag = np.abs(np.fft.rfft(low[i:i + win] * w, 8192)) * band
        freqs.append(grid[int(np.argmax(mag))])
        power.append(float(mag.max()) ** 2)
    return np.array(freqs), np.array(power)


def _low_corr(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Waveform correlation below 150 Hz: kick, bass and their timing."""
    f = np.fft.rfftfreq(a.size, 1.0 / sr)
    q = (f > 20.0) & (f < 150.0)
    x, y = np.fft.rfft(a)[q], np.fft.rfft(b)[q]
    size = np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real)
    return float(np.vdot(x, y).real / size) if size > 0.0 else 0.0


def _loudness(x: np.ndarray, sr: int, step: float = 0.05) -> np.ndarray:
    k = int(step * sr)
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    i = np.arange(0, x.size - k, k)
    e = (c[i + k] - c[i]) / k
    return 10.0 * np.log10(e + 1e-4 * (e.max() + 1e-12))


def bass_entries(x: np.ndarray, sr: int) -> list:
    """``(seconds, dB)`` where the bass comes in hard and stays at the song's
    full level, strongest first. A song may have several such moments."""
    from scipy.signal import find_peaks

    x = _mono(x)
    m = 1 << int(np.ceil(np.log2(x.size)))
    f = np.fft.rfftfreq(m, 1.0 / sr)
    low = np.fft.irfft(np.fft.rfft(x, m) * (f < 150.0), m)[: x.size]
    k = int(0.02 * sr)
    c = np.concatenate([[0.0], np.cumsum(low ** 2)])[::k] / k
    before, after, lead = 25, 150, 200           # 0.5 s against 3 s, after 4 s of music
    if c.size < lead + after + 2:
        return []
    i = np.arange(lead, c.size - after - 1)
    later = 10.0 * np.log10((c[i + after] - c[i]) / after + 1e-12)
    soon = 10.0 * np.log10((c[i + 15] - c[i]) / 15 + 1e-12)
    earlier = 10.0 * np.log10((c[i] - c[i - before]) / before + 1e-12)
    jump = np.where(later >= later.max() - 3.0, np.minimum(later, soon) - earlier, 0.0)
    pk, _ = find_peaks(np.concatenate([[0.0], jump, [0.0]]), height=4.0, distance=50)
    pk = pk[np.argsort(-jump[pk - 1])] - 1
    return [(round(float(i[q] * k / sr), 2), float(jump[q])) for q in pk]


def match_report(original: np.ndarray, recreation: np.ndarray, sr: int, tol: float = 0.03) -> Dict[str, Any]:
    """How much of the beat survived, measured from the two sounds."""
    a, b = _mono(original), _mono(recreation)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    ha, hb = _hits(a, sr), _hits(b, sr)
    fa, pa = _bass_track(a, sr)
    fb, _ = _bass_track(b, sr)
    m = min(fa.size, fb.size)
    fa, pa, fb = fa[:m], pa[:m], fb[:m]
    # Pitch is judged on held notes: while a kick slides from 150 to 40 Hz a
    # few milliseconds read as "out of tune". The slides are judged by the
    # waveform instead. Frames count by their energy, as they do for the ear.
    step = np.abs(1200.0 * np.log2(np.maximum(fa[1:], 1.0) / np.maximum(fa[:-1], 1.0)))
    held = np.zeros(m, dtype=bool)
    if m > 2:
        held[1:-1] = (step[:-1] < 40.0) & (step[1:] < 40.0)
    held &= pa > 0.01 * (np.percentile(pa, 95) if m else 0.0) + 1e-15
    cents = np.abs(1200.0 * np.log2(np.maximum(fb[held], 1.0) / np.maximum(fa[held], 1.0)))
    weight = pa[held]
    la, lb = _loudness(a, sr), _loudness(b, sr)
    k = min(la.size, lb.size)
    curve = float(np.corrcoef(la[:k], lb[:k])[0, 1]) if k > 2 and la[:k].std() > 1e-9 and lb[:k].std() > 1e-9 else 0.0
    # The original names the drop; the recreation must have one there too.
    ea, eb = bass_entries(a, sr), bass_entries(b, sr)
    da = ea[0][0] if ea else None
    db = min((t for t, _ in eb), key=lambda t: abs(t - da), default=None) if ea else None
    return {
        "hits_original": int(ha.size),
        "hits_recreated": int(hb.size),
        "hits_kept_pct": round(100.0 * _found(ha, hb, tol), 1),
        "hits_true_pct": round(100.0 * _found(hb, ha, tol), 1),
        "held_bass_in_tune_pct": round(100.0 * float(weight[cents <= 50.0].sum() / weight.sum()), 1) if cents.size else None,
        "held_bass_cents_off": round(float(np.sum(np.minimum(cents, 200.0) * weight) / weight.sum()), 1) if cents.size else None,
        "bass_waveform_corr": round(_low_corr(a, b, sr), 3),
        "loudness_curve_corr": round(curve, 3),
        "drop_original_s": da,
        "drop_recreated_s": db,
        "drop_error_ms": round(1000.0 * abs(da - db)) if da is not None and db is not None else None,
    }


__all__ = ["match_report", "bass_entries"]
