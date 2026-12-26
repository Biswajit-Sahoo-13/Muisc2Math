"""A song as text, one sound on each line (``.m2m`` kind ``T``).

    0.183*exp(-7.1*(t-0.512))*cos(2*pi*48.4*(t-0.512)+1.57)*(0.512<t<0.862)  # pan 0.2
    0.021*exp(-38*(t-1.204))*noise(5200,9500)*(1.204<t<1.31)
    re(0.183*exp((-7.1+304.11i)*(t-0.512)+1.57i))*(0.512<t<0.862)

The website writes these texts (``site/home/pen.js``). This reads the same three
forms and gives the same samples; ``tests/test_score_text.py`` holds the two
together. The website also plays free formulas; those are refused here.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

SR = 44100
LOOP = 1 << 17                                                  # samples of noise before it repeats
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_ADD = r"[-+](?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_WHEN = rf"\*\(({_NUM})<t<({_NUM})\)(?:#pan({_NUM}))?$"
_STRUCK = re.compile(rf"^({_NUM})\*exp\(({_NUM})\*\(t-({_NUM})\)\)\*cos\(2\*pi\*({_NUM})\*\(t-({_NUM})\)({_ADD})?\){_WHEN}")
_NOISE = re.compile(rf"^({_NUM})\*exp\(({_NUM})\*\(t-({_NUM})\)\)\*noise\(({_NUM}),({_NUM})\){_WHEN}")
_TWIN = re.compile(rf"^re\(({_NUM})\*exp\(\(({_NUM})({_ADD})i\)\*\(t-({_NUM})\)({_ADD})i\)\){_WHEN}")
_BEND = 0.5 - 0.5 * np.cos(math.pi * np.arange(1025) / 1024)


def read(text: str) -> Tuple[List[Dict[str, float]], float, str]:
    """``(lines, seconds, name)``; raises ``ValueError`` for anything but the three forms."""
    lines: List[Dict[str, float]] = []
    for raw in text.splitlines():
        s = re.sub(r"\s+", "", raw)
        if not s or s.startswith("#"):
            continue
        if m := _STRUCK.match(s):
            a, k, t0, f, t2, p, _, t1, pan = m.groups()
            lines.append(dict(a=float(a), k=-float(k), t0=float(t0), f=float(f), t1=float(t1), pan=float(pan or 0),
                              p=float(p or 0) - 2 * math.pi * float(f) * (float(t2) - float(t0))))
        elif m := _NOISE.match(s):
            a, k, t0, lo, hi, _, t1, _ = m.groups()
            lines.append(dict(a=float(a), k=-float(k), t0=float(t0), lo=float(lo), hi=float(hi), t1=float(t1)))
        elif m := _TWIN.match(s):
            a, k, w, t0, p, _, t1, pan = m.groups()
            lines.append(dict(a=float(a), k=-float(k), t0=float(t0), f=float(w) / (2 * math.pi), t1=float(t1),
                              pan=float(pan or 0), p=float(p)))
        else:
            raise ValueError(f"this line is a free formula, which only the website plays: {raw.strip()[:70]}")
    if not lines:
        raise ValueError("there is no equation in this text")
    told = re.search(r"^#\s*length\s+([\d.]+)", text, re.I | re.M)
    title = re.search(r"^#\s*name\s+(.+)$", text, re.I | re.M)
    return lines, float(told[1]) if told else max(line["t1"] for line in lines) + 0.3, title[1].strip()[:80] if title else ""


@lru_cache(maxsize=16)
def hiss(lo: float, hi: float) -> np.ndarray:
    """Noise between two pitches, the same grains every time, RMS 1."""
    first, last = max(1, math.floor(lo * LOOP / SR + 0.5)), min(LOOP // 2 - 1, math.floor(hi * LOOP / SR + 0.5))
    s, turn = (1 + math.floor(lo + 0.5) * 65537 + math.floor(hi + 0.5)) & 0xFFFFFFFF, np.zeros(max(0, last - first))
    for i in range(len(turn)):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        turn[i] = s
    x = np.zeros(LOOP, complex)
    x[first:last] = np.exp(2j * math.pi * turn / 2 ** 32)
    x[LOOP - np.arange(first, last)] = np.conj(x[first:last])
    y = np.fft.fft(x).real
    return (y / math.sqrt(np.mean(y * y) + 1e-30)).astype(np.float32)


def _gate(t: np.ndarray, a: float, b: float, w: float) -> np.ndarray:
    def bend(x: np.ndarray) -> np.ndarray:
        return _BEND[np.floor(np.clip(x, 0, 1) * 1024 + 0.5).astype(int)]
    return bend((t - a) / w + 0.5) * bend((b - t) / w + 0.5)


def render(text: str) -> Tuple[np.ndarray, int]:
    """The text as stereo sound."""
    lines, seconds, _ = read(text)
    n = max(SR // 2, math.ceil(seconds * SR))
    y = np.zeros((n, 2))
    for q in lines:
        w = 0.002 if "lo" in q else 0.012 if q["f"] < 330 else 0.005 if q["f"] < 1350 else 0.003
        i = np.arange(max(0, math.ceil((q["t0"] - w / 2) * SR)), min(n - 1, math.floor((q["t1"] + w / 2) * SR)) + 1)
        if not len(i):
            continue
        t = i / SR
        v = q["a"] * np.exp(-q["k"] * (t - q["t0"])) * _gate(t, q["t0"], q["t1"], w)
        if "lo" in q:
            y[i] += (v * hiss(q["lo"], q["hi"])[i & (LOOP - 1)])[:, None]
        else:
            v = v * np.cos(2 * math.pi * q["f"] * (t - q["t0"]) + q["p"])
            y[i, 0] += v * (1 - q["pan"])
            y[i, 1] += v * (1 + q["pan"])
    top = float(np.abs(y).max())
    return (y * (0.95 / top) if top > 0.98 else y).astype(np.float32), SR
