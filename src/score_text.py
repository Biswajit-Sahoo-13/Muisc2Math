"""A song as text, one sound on each line (``.m2m`` kind ``T``).

    0.183*exp(-7.1*(t-0.512))*cos(2*pi*48.4*(t-0.512)+1.57)*(0.512<t<0.862)  # pan 0.2
    0.021*exp(-38*(t-1.204))*noise(5200,9500)*(1.204<t<1.31)
    re(0.183*exp((-7.1+304.11i)*(t-0.512)+1.57i))*(0.512<t<0.862)

Or all of a song, one moment on each line:

    mid(t-1.486077)*(812cos48-455cos59+312cos70)
    re(side(t-1.486077)*(14e^(48i)-14e^(59i)))

``812cos48`` is ``812*cos(2*pi*48*u)`` with ``u = t - 1.486077``, and ``mid(u)``
is a hill of 93 ms, ``unit*sin(pi/2*sin(pi*(10.7666*u+1/4))^2)``: the moments
start 2048 samples apart and overlap, so that their sum is the song. ``side`` is
added on the left and taken away on the right. Sample ``n`` is the sound at
``t = (n + 1/2) / 44100``.

The website writes these texts (``site/home/pen.js``). This reads the same
forms and gives the same samples; ``tests/test_score_text.py`` holds the two
together. The website also plays free formulas; those are refused here.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.fft import dct

SR = 44100
MOMENT = 2048                                                   # samples from one moment to the next
TONE = SR / (2 * MOMENT)                                        # a moment's pitches are (k + 1/2) * TONE
LOOP = 1 << 17                                                  # samples of noise before it repeats
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_ADD = r"[-+](?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_WHEN = rf"\*\(({_NUM})<t<({_NUM})\)(?:#pan({_NUM}))?$"
_STRUCK = re.compile(rf"^({_NUM})\*exp\(({_NUM})\*\(t-({_NUM})\)\)\*cos\(2\*pi\*({_NUM})\*\(t-({_NUM})\)({_ADD})?\){_WHEN}")
_NOISE = re.compile(rf"^({_NUM})\*exp\(({_NUM})\*\(t-({_NUM})\)\)\*noise\(({_NUM}),({_NUM})\){_WHEN}")
_TWIN = re.compile(rf"^re\(({_NUM})\*exp\(\(({_NUM})({_ADD})i\)\*\(t-({_NUM})\)({_ADD})i\)\){_WHEN}")
_BEND = 0.5 - 0.5 * np.cos(math.pi * np.arange(1025) / 1024)
_START = re.compile(r"^(mid|side)\(t-([\d.]+(?:e-?\d+)?)\)\*\(")
_WAVE = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+))\*?(?:cos\(?(\d+\.?\d*)\)?|e\^\((\d+\.?\d*)i\))")
_UNIT = re.compile(r"^#\s*mid\(u\)\s*=\s*([\d.]+(?:e-?\d+)?)\*", re.I | re.M)
_PROGRAM = re.compile(r"^const song = `\r?\n", re.M)


def _moment(s: str) -> Dict[str, Any]:
    """One moment: its start, and the strengths and pitches of its waves."""
    arrow = s.startswith("re(")
    core = s[3:-1] if arrow else s
    m = _START.match(core)
    if not m or not core.endswith(")") or (arrow and not s.endswith(")")):
        raise ValueError(f"this line cannot be read: {s[:70]}")
    body = core[m.end():-1]
    found = _WAVE.findall(body)
    if len("".join(_WAVE.split(body)[::4])) or any(bool(q[2]) != arrow for q in found):
        raise ValueError(f"this line cannot be read: {s[:70]}")
    return dict(side=m[1] == "side", t0=float(m[2]), a=np.array([q[0] for q in found], float),
                f=np.array([q[1] or q[2] for q in found], float))


def inside(text: str) -> str:
    """The plain text of a song that the page saved as a program.

    A saved ``.txt`` can be pasted into dollchan.net/bytebeat, a player that is
    not ours, as it is: comments with ``//``, the lines between two backticks,
    and the code that adds them up. Any other text comes back unchanged.
    """
    m = _PROGRAM.search(text[:5000])
    if not m:
        return text
    head = ["#" + q[2:] for q in text[:m.start()].splitlines() if q.startswith("//") and not q.startswith("// To hear this text")]
    end = text.find("\n`", m.end() - 1)
    return "\n".join(head) + "\n" + (text[m.end():end] if end >= 0 else text[m.end():]) + "\n"


def read(text: str) -> Tuple[List[Dict[str, Any]], float, str]:
    """``(lines, seconds, name)``; raises ``ValueError`` for anything but the forms above."""
    text = inside(text)
    lines: List[Dict[str, Any]] = []
    for raw in text.splitlines():
        s = re.sub(r"\s+", "", raw)
        if not s or s.startswith("#"):
            continue
        if s.startswith(("mid(", "side(", "re(mid(", "re(side(")):
            lines.append(_moment(s))
        elif m := _STRUCK.match(s):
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
    return lines, float(told[1]) if told else max(line["t1"] + 0.3 if "t1" in line else line["t0"] + 0.07 for line in lines), title[1].strip()[:80] if title else ""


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


def _moments(lines: List[Dict[str, Any]], unit: float, y: np.ndarray) -> None:
    """Adds the moments to ``y``. A pitch or a start between the usual ones is played as its formula says."""
    n = len(y)
    x = {side: np.zeros((math.ceil((n + MOMENT // 2) / MOMENT), MOMENT)) for side in {q["side"] for q in lines}}
    j = (np.arange(2 * MOMENT) + 0.5) / (2 * MOMENT)
    hill = np.sin(math.pi / 2 * np.sin(math.pi * j) ** 2)
    for q in lines:
        both = np.array([1.0, -1.0 if q["side"] else 1.0])
        b, k = math.floor(q["t0"] * SR / MOMENT + 0.5), np.floor(q["f"] / TONE).astype(int)
        usual = (np.abs((k + 0.5) * TONE - q["f"]) <= 0.51) & (k < MOMENT) & (abs(q["t0"] * SR / MOMENT - b) < 0.002)
        if b < len(x[q["side"]]):
            np.add.at(x[q["side"]][b], k[usual], q["a"][usual] * unit * MOMENT / 64)
        for a, f in zip(q["a"][~usual] * unit, q["f"][~usual]):
            i = np.arange(max(0, math.ceil(q["t0"] * SR - 1024.5)), n)[:2 * MOMENT]
            u = (i + 0.5) / SR - q["t0"]
            at = np.clip(u * TONE + 0.25, 0, 1)
            y[i] += (a * np.sin(math.pi / 2 * np.sin(math.pi * at) ** 2) * np.cos(2 * math.pi * f * u))[:, None] * both
    for side, strengths in x.items():
        z = dct(strengths, type=4, norm="ortho", axis=1)
        # a cosine sum goes on past its block: mirrored before it, mirrored and upside down after it
        waves = np.concatenate([z[:, MOMENT // 2 - 1::-1], z, -z[:, :MOMENT // 2 - 1:-1]], 1) * hill
        out = np.zeros((len(z) + 1) * MOMENT)
        out[:-MOMENT] += waves[:, :MOMENT].ravel()
        out[MOMENT:] += waves[:, MOMENT:].ravel()
        y += out[MOMENT // 2:MOMENT // 2 + n, None] * np.array([1.0, -1.0 if side else 1.0])


def render(text: str) -> Tuple[np.ndarray, int]:
    """The text as stereo sound."""
    text = inside(text)
    lines, seconds, _ = read(text)
    n = max(SR // 2, math.floor(seconds * SR + 0.5))
    y = np.zeros((n, 2))
    if whole := [q for q in lines if "side" in q]:
        told = _UNIT.search(text)
        _moments(whole, float(told[1]) if told else 0.0003, y)
    for q in lines:
        if "side" in q:
            continue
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
