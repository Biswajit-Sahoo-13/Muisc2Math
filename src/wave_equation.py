"""A song as a sum of short cosine waves: the high-quality equations.

Beat equations (:mod:`src.beat_equation`) describe what a song does on its
beat. This module writes down the sound itself. The song is cut into blocks
of 128 to 4096 samples, and in every block

    y(t) = w(t) * sum_k A_k * cos(2*pi*f_k*t),      f_k = (k + 1/2) * sr / (2N)

where ``t`` runs from the start of the block, ``N`` is its length and ``w`` is
a smooth window that hands over to the next block. With every ``A_k`` kept the
sum *is* the recording, to the last digit (:func:`forward`, :func:`inverse`).
A file keeps far fewer:

* an ear model says how much error each band can hide at each moment, and the
  strengths are rounded that coarsely, no more;
* where the song itself is noise (cymbals, breath, rain) the waves are
  replaced by seeded noise with the measured level and shape. Only bands that
  pass a flatness test qualify: noise in the place of a tone is what makes a
  small file sound like a cheap amplifier;
* a context-mixing arithmetic coder charges only for what the neighbouring
  waves did not already give away.

Nothing here needs a beat, a tempo or a kind of music. Rounded waves of a loud
master add up to more than full scale; such a song is turned down as a whole,
and the wave is never bent.

``site/beat.html`` carries the same decoder. The coder is integer-only, so both
sides read the same numbers (tests/test_beat_player_parity.py).
"""
from __future__ import annotations

import json
import math
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

import numba as nb
import numpy as np
from scipy.fft import dct, rfft
from scipy.signal import butter, sosfiltfilt

FORMAT = "m2m-wave"
VERSION = 1
FULL = 2                         # version 2: a second stream holds what lies above TOP
SR = 44100
SIZES = (4096, 2048, 1024, 512, 256, 128)
UNIT = 17                       # level index v stands for 2^(v/4 - UNIT): steps of 1.5 dB
GRID = 256                      # samples per cell of the texture envelope
SLOTS = 48                      # frequency memory, half a Bark each
TOP = 16000.0                   # Hz; nothing is written above this
TEXTURE_FROM = 2000.0           # Hz; texture above this follows the envelope
CEILING = 0.995                 # peaks stay under this
RIDE, RIDE_REACH = 64, 8        # volume control: samples per cell, cells to each side
LIFT = 0.8                      # share of the dropped waves' power given to the kept ones
FILL = np.array([0.0, 0.14, 0.26, 0.40])        # noise in the gaps between waves, RMS in steps
# Allowed noise against the masking threshold, in dB. Lower is better and larger.
QUALITY = {"small": 4.0, "good": -1.0, "best": -6.0, "clear": -26.0, "studio": -38.0}
WIDE = -12.0                     # dB; from here on the file is version 2, up to 22 kHz


# ------------------------------------------------------------ integer tables
def _tables() -> Tuple[np.ndarray, ...]:
    squash = np.clip([round(65536 / (1 + math.exp(-v / 256))) for v in range(-2048, 2048)], 24, 65512)
    stretch = np.clip([round(256 * math.log((i + 0.5) / (4095.5 - i))) for i in range(4096)], -2047, 2047)
    rate = [65536 // (2 * n + 3) for n in range(251)]
    log16 = [-28] + [round(16 * math.log2(m)) for m in range(1, 1024)]
    lin = [max(1, round(16 * 2 ** (r / 16))) for r in range(-128, 129)]
    size = [0] + [min(2 * (i.bit_length() - 1) + ((i >> (i.bit_length() - 2)) & 1 if i > 1 else 0), 27)
                  for i in range(1, 1 << 15)]
    return tuple(np.array(t, np.int64) for t in (squash, stretch, rate, log16, lin, size))


SQUASH, STRETCH, RATE, LOG16, LIN, SIZE = _tables()
LIMIT = len(RATE) - 1
COST = np.array([12.0] + [-math.log2(i / 4096) for i in range(1, 4097)])         # bits


def bark(f: Any) -> np.ndarray:
    f = np.asarray(f, float)
    return 13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2)


_BAND_BARK = {4096: 0.65, 2048: 0.65, 1024: 0.9, 512: 1.25, 256: 1.8, 128: 2.4}


def _edges(n: int) -> List[int]:
    z, last, e = bark(np.arange(n + 1) * SR / (2 * n)), int(round(TOP * 2 * n / SR)), [0]
    while e[-1] < last:
        j = max(int(np.searchsorted(z, z[e[-1]] + _BAND_BARK[n])), e[-1] + 4)
        j = min((j + 1) // 2 * 2, last)
        e.append(last if last - j < 3 else j)
    return e


_E = [_edges(n) for n in SIZES]
BANDS = max(len(e) for e in _E)
EDGE = np.zeros((len(SIZES), BANDS + 1), np.int64)              # wave numbers where bands start
COUNT = np.array([len(e) - 1 for e in _E], np.int64)
CENTRE = np.zeros((len(SIZES), BANDS))
SLOT, SLOT0, SLOT1 = (np.zeros((len(SIZES), BANDS), np.int64) for _ in range(3))
for _i, _e in enumerate(_E):
    _f = np.array(_e) * SR / (2 * SIZES[_i])
    EDGE[_i, :len(_e)] = _e
    CENTRE[_i, :len(_e) - 1] = 0.5 * (_f[1:] + _f[:-1])
    SLOT[_i, :len(_e) - 1] = np.minimum(bark(CENTRE[_i, :len(_e) - 1]) * 2, SLOTS - 1)
    SLOT0[_i, :len(_e) - 1] = np.minimum(bark(_f[:-1]) * 2, SLOTS - 1)
    SLOT1[_i, :len(_e) - 1] = np.minimum(bark(_f[1:]) * 2, SLOTS - 1)


# --------------------------------------------- sound <-> windowed cosine waves
def _slope(h: int) -> Tuple[np.ndarray, np.ndarray]:
    """The window around a block border, inside and outside; squares add to 1."""
    w = np.sin(np.pi / 2 * np.sin(np.pi / 2 * (np.arange(2 * h) + 0.5) / (2 * h)) ** 2)
    return w[h:, None], w[:h][::-1, None]


def _fold(y: np.ndarray, bounds: np.ndarray, back: bool) -> np.ndarray:
    sizes, slopes = np.diff(bounds), {}
    for i in range(1, len(sizes)):
        b, h = bounds[i], int(min(sizes[i - 1], sizes[i])) // 2
        if h not in slopes:
            slopes[h] = tuple(v.astype(y.dtype) for v in _slope(h))
        c, s = slopes[h]
        left, right = y[b - h:b][::-1].copy(), y[b:b + h].copy()
        if back:
            y[b - h:b], y[b:b + h] = (c * left + s * right)[::-1], c * right - s * left
        else:
            y[b - h:b], y[b:b + h] = (c * left - s * right)[::-1], s * left + c * right
    return y


def _cosines(y: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    sizes = np.diff(bounds)
    for n in np.unique(sizes):
        at = bounds[:-1][sizes == n]
        for i in range(0, len(at), 512):
            ix = at[i:i + 512, None] + np.arange(n)
            y[ix] = dct(y[ix], type=4, norm="ortho", axis=1)
    return y


def forward(y: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Strengths of all cosine waves of ``y`` (samples, channels). Exact."""
    return _cosines(_fold(y.copy(), bounds, False), bounds)


def inverse(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """The sum of the waves: the sound again. Exact."""
    return _fold(_cosines(x.copy(), bounds), bounds, True)


# ---------------------------------------------------------------- bit coder
INPUTS = 6
_SZ = (16 * 28, 16 * 28 * 28, 16 * 512, 16 * 32 * 14, 16 * 16 * 28, 16 * 6 * 28 * 4)
OFF = np.concatenate([[0], np.cumsum(_SZ)]).astype(np.int64)
HASH, HASH_BITS = int(OFF[-1]), 18
_ROWS = 16 * 28 + 10 * 8
_LEARN_WAVE, _LEARN_SIDE = 6, 14


def _state(data: np.ndarray, reading: bool) -> Tuple[np.ndarray, ...]:
    n = HASH + (1 << HASH_BITS)
    r = np.array([0, 0xFFFFFFFF, 0, 0], np.int64)
    if reading:
        for _ in range(4):
            r[2] = (r[2] << 8) | (int(data[r[3]]) if r[3] < len(data) else 0)
            r[3] += 1
    return (np.full(n, 1 << 21, np.int64), np.zeros(n, np.int64),
            np.full((_ROWS, INPUTS), int(65536 * 0.24), np.int64), r, data)


@nb.njit(cache=True)
def _range(r, data, p16, bit, dec):
    """32-bit binary arithmetic coder; ``p16`` is the chance of a one, of 65536."""
    lo, hi = r[0], r[1]
    d = hi - lo
    mid = lo + (d >> 16) * p16 + (((d & 0xFFFF) * p16) >> 16)
    if dec:
        bit = 1 if r[2] <= mid else 0
    if bit:
        hi = mid
    else:
        lo = mid + 1
    while ((lo ^ hi) & 0xFF000000) == 0:
        if dec:
            r[2] = ((r[2] << 8) & 0xFFFFFFFF) | (data[r[3]] if r[3] < len(data) else 0)
        else:
            data[r[3]] = hi >> 24
        r[3] += 1
        lo = (lo << 8) & 0xFFFFFFFF
        hi = ((hi << 8) & 0xFFFFFFFF) | 255
    r[0], r[1] = lo, hi
    return bit


@nb.njit(cache=True, inline="always")
def _predict(cells, weights, row, cx, inp):
    dot = 0
    for i in range(INPUTS):
        s = STRETCH[cells[cx[i]] >> 10]
        inp[i] = s
        dot += weights[row, i] * s
    d = dot >> 16
    return SQUASH[(2047 if d > 2047 else (-2047 if d < -2047 else d)) + 2048]


@nb.njit(cache=True)
def _bit(st, row, cx, inp, bit, dec, learn):
    cells, seen, weights, r, data = st
    p = _predict(cells, weights, row, cx, inp)
    bit = _range(r, data, p, bit, dec)
    err = ((bit << 16) - p) * learn
    for i in range(INPUTS):
        weights[row, i] += (inp[i] * err + (1 << 17)) >> 18
        c = cx[i]
        k = seen[c]
        v = cells[c] + (((((bit << 22) - cells[c]) >> 6) * RATE[k]) >> 9)
        cells[c] = 64 if v < 64 else (4194240 if v > 4194240 else v)
        if k < LIMIT:
            seen[c] = k + 1
    return bit


@nb.njit(cache=True)
def _side(st, kind, node, ct, cx, inp, bit, dec):
    """One yes/no of the side information; its contexts share a hashed table."""
    for i in range(INPUTS):
        h = (ct[i] + 2048) + 4096 * (node + 64 * (i + 8 * kind))
        cx[i] = HASH + (((h * 2654435769) & 0xFFFFFFFF) >> (32 - HASH_BITS))
    return _bit(st, 16 * 28 + kind * 8 + min(node, 7), cx, inp, bit, dec, _LEARN_SIDE)


@nb.njit(cache=True)
def _num(st, kind, ct, cx, inp, v, dec):
    """A small signed number: zero?, sign, then its size step by step."""
    if _side(st, kind, 0, ct, cx, inp, 1 if v == 0 else 0, dec):
        return 0
    neg = _side(st, kind, 1, ct, cx, inp, 1 if v < 0 else 0, dec)
    m, k = (-v if v < 0 else v), 1
    while k < 127 and not _side(st, kind, min(2 + 2 * k, 60) + neg, ct, cx, inp, 1 if m == k else 0, dec):
        k += 1
    return -k if neg else k


# ------------------------------------------------------------ wave strengths
@nb.njit(cache=True, inline="always")
def _lin(level, own):
    r = level - own
    return LIN[(128 if r > 128 else (-128 if r < -128 else r)) + 128]


@nb.njit(cache=True, inline="always")
def _cell(cx, m, t, f1, f2, f3, f4, f5):
    cx[0] = m * 28 + t
    cx[1] = OFF[1] + m * 784 + f1
    cx[2] = OFF[2] + m * 512 + f2
    cx[3] = OFF[3] + m * 448 + f3
    cx[4] = OFF[4] + m * 448 + f4
    cx[5] = OFF[5] + m * 672 + f5


@nb.njit(cache=True)
def _waves(mode, st, x, step, own, on, si, last, older, mid, ch, lam, land, q, level):
    """All strengths of one block. mode 0 chooses them (size against error, with
    the predictor frozen), 1 writes them, 2 reads them.

    A strength is predicted from its neighbours below, from the same place in
    the last two blocks and, for the side channel, from the middle channel.
    """
    cells, seen, weights, r, data = st
    n, dec, sz = len(q), mode == 2, min(si, 5)
    inp, cx = np.zeros(INPUTS, np.int64), np.zeros(INPUTS, np.int64)
    for b in range(COUNT[si]):
        if not on[b]:
            continue
        sb, z = own[b], SLOT[si, b] >> 1
        for k in range(EDGE[si, b], EDGE[si, b + 1]):
            c1 = _lin(level[k - 1], sb) if k > 0 else 8
            c2 = _lin(level[k - 2], sb) if k > 1 else 8
            c3 = _lin(level[k - 3], sb) if k > 2 else 8
            p0 = _lin(last[k], sb)
            pa = _lin(last[k - 1], sb) if k > 0 else p0
            pb = _lin(last[k + 1], sb) if k + 1 < n else p0
            pc = _lin(last[k + 2], sb) if k + 2 < n else pb
            pd = _lin(last[k - 2], sb) if k > 1 else pa
            r0 = _lin(older[k], sb)
            cur, prv = 2 * c1 + c2, pa + 2 * p0 + pb
            t, far = SIZE[((cur + prv) * 2) // 3], SIZE[c3 + c2 + pc + pd + 2 * r0]
            if ch:
                o = 2 * mid[k] + (mid[k - 1] if k else 0) + (mid[k + 1] if k + 1 < n else 0)
                other = 8 + min(o, 7)
            else:
                other = min(SIZE[r0] >> 1, 7)
            f1 = SIZE[cur] * 28 + SIZE[prv]
            f2 = ((min(max(SIZE[c1] - 5, 0), 7) * 8 + min(max(SIZE[c2] - 5, 0), 7)) * 8 + min(max(SIZE[p0] - 5, 0), 7))
            f3, f4, f5 = z * 14 + (t >> 1), other * 28 + t, (sz * 28 + far) * 4 + min(t >> 3, 3)
            best, neg = 0, 0
            if mode == 0:
                y = abs(x[k]) / step[b]
                top = min(int(y + 0.5), 900)
                if top > 0:
                    _cell(cx, 0, t, f1, f2, f3, f4, f5)
                    p = _predict(cells, weights, t, cx, inp) >> 4
                    cheapest, spent = y * y + lam * COST[4096 - p], COST[p] + 1.0
                    for m in range(1, top + 1):
                        if m < 15:
                            _cell(cx, m, t, f1, f2, f3, f4, f5)
                            p = _predict(cells, weights, m * 28 + t, cx, inp) >> 4
                            stop, go = COST[4096 - p], COST[p]
                        else:
                            stop, go = 2.0, 0.3
                        if m >= top - 1:
                            d = y - (m - land[min(m, 3) - 1])
                            if d * d + lam * (spent + stop) < cheapest:
                                cheapest, best = d * d + lam * (spent + stop), m
                        spent += go
                q[k] = best if x[k] >= 0 else -best
            else:
                want = abs(q[k])
                _cell(cx, 0, t, f1, f2, f3, f4, f5)
                if _bit(st, t, cx, inp, 1 if want else 0, dec, _LEARN_WAVE):
                    neg, m = _range(r, data, 32768, 1 if q[k] < 0 else 0, dec), 1
                    while m < 15:
                        _cell(cx, m, t, f1, f2, f3, f4, f5)
                        if not _bit(st, m * 28 + t, cx, inp, 1 if want > m else 0, dec, _LEARN_WAVE):
                            break
                        m += 1
                    if m == 15:                                    # rare and large: size, then the bits
                        rest, w, v = want - 14, 0, 1
                        while w < 12 and _range(r, data, 32768, 1 if rest >> (w + 1) else 0, dec):
                            w += 1
                        for i in range(w - 1, -1, -1):
                            v = (v << 1) | _range(r, data, 32768, (rest >> i) & 1, dec)
                        m = 14 + v
                    best = m
                if dec:
                    q[k] = -best if neg else best
            level[k] = sb + LOG16[min(best, 1023)]


@nb.njit(cache=True)
def _resize(level, n0, n, out):
    """Levels of a block of ``n0`` waves, seen by a block of ``n``."""
    if n0 >= n:
        r = n0 // n
        for k in range(n):
            m = level[k * r]
            for j in range(1, r):
                m = max(m, level[k * r + j])
            out[k] = m
    else:
        for k in range(n):
            out[k] = level[k // (n // n0)]


@nb.njit(cache=True)
def _strengths(q, on, v, gap, si, land, x, z, seed, first):
    """Numbers to strengths: waves and gap noise in ``x``, texture above
    wave ``first`` in ``z``.

    Dropping weak waves would make a band quieter, and unevenly so. How much
    the dropped ones held depends on how many were kept (measured: 0.045 to
    0.17 squared steps each), so the kept ones are raised to carry it.
    Texture gets exactly the level that was measured.
    """
    n, r3 = len(q), math.sqrt(3.0)
    for b in range(COUNT[si]):
        a, e = EDGE[si, b], EDGE[si, b + 1]
        amp = 2.0 ** (v[b] / 4 - UNIT) if (v[b] > 0 or on[b]) else 0.0
        out = z if (a >= first and not on[b]) else x
        power, lift = 1e-20, 1.0
        if on[b]:
            used, held = 0, 1e-20
            for k in range(a, e):
                m = abs(q[k])
                if m:
                    used, held = used + 1, held + (m - land[min(m, 3) - 1]) ** 2
            lost = (e - a - used) * (min(0.17, 0.045 + 0.55 * used / (e - a)) - FILL[gap] ** 2)
            lift = min(1.41, math.sqrt(1.0 + LIFT * max(lost, 0.0) / held))
        for k in range(a, e):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            u = (seed / 2147483648.0 - 1.0) * r3
            if on[b]:
                m = abs(q[k])
                if m:
                    w = (m - land[min(m, 3) - 1]) * amp * lift
                    out[k] = w if q[k] > 0 else -w
                else:                                              # quieter right beside a wave
                    lone = (k == 0 or q[k - 1] == 0) and (k + 1 >= n or q[k + 1] == 0)
                    out[k] = u * amp * FILL[gap] * (1.0 if lone else 0.5)
            else:
                out[k] = u
                power += u * u
        if not on[b]:
            amp /= math.sqrt(power / (e - a))
            for k in range(a, e):
                out[k] *= amp
    return seed


@nb.njit(cache=True)
def _texture_level(power, kept, step, n, slack):
    """Level index for texture; keeps the last one where the ear could not tell."""
    if power < 1e-13:
        return 0
    w = max(1, min(120, int(round(4 * (0.5 * math.log2(power) + UNIT)))))
    if kept > 0 and abs(w - kept) <= slack + (1 if n <= 12 else 0):
        return kept
    if power * 12 < 0.5 * step * step and kept > 0 and 4.0 ** (kept / 4 - UNIT) * 12 < 0.5 * step * step:
        return kept
    return w


@nb.njit(cache=True)
def _pairing(pair, e0, e1, step, was, noise):
    """``(apart, finer)``: is the band cheaper as left and right than as middle
    and side, and how many level units may the first channel's step move?

    Both forms are compared at the same error in each ear. An error of the
    middle reaches both ears at half its power, so while the side holds
    nothing the middle may be 3 dB coarser; a sound that sits on one side
    (side = lean * middle) puts it all into one ear and needs it finer.
    """
    hidden = step * step / 12
    mm, ms = 1e-20, 0.0
    for k in range(e0, e1):
        mm, ms = mm + pair[k, 0] * pair[k, 0], ms + pair[k, 0] * pair[k, 1]
    lean = max(-8, min(8, int(round(8 * ms / mm)))) / 8
    rest = 0.0
    for k in range(e0, e1):
        d = pair[k, 1] - lean * pair[k, 0]
        rest += d * d
    share = (2 - min(1.0, rest / (e1 - e0) / hidden)) / (1 + abs(lean)) ** 2
    finer = int(round(2 * math.log2(share)))
    if noise:
        return 0, finer
    first = step * 2.0 ** (finer / 4)
    together = separate = 0.0
    for k in range(e0, e1):
        m, d = pair[k, 0], pair[k, 1] - lean * pair[k, 0]
        l, r = (m + pair[k, 1]) * 0.7071067811865476, (m - pair[k, 1]) * 0.7071067811865476
        together += math.log2(1 + (m / first) ** 2) + math.log2(1 + (d / step) ** 2)
        separate += math.log2(1 + (l / step) ** 2) + math.log2(1 + (r / step) ** 2)
    if separate + (-4.0 if was else 8.0) < together:
        return 1, 0
    return 0, finer


@nb.njit(cache=True)
def _walk(dec, st, plan, x_in, waves, texture, want, may, shape, par, land, stats):
    """Every block of the song, in order; one function for both directions.

    Writing: ``x_in`` holds the exact strengths, ``want`` the rounding step and
    ``may`` whether texture is allowed, per band. Both directions fill
    ``waves`` and ``texture`` with what a receiver uses, and reading also fills
    ``plan`` (block sizes) and ``shape`` (texture envelope). Returns the number
    of blocks.
    """
    lam, pk, gap_k, tiny, flat = par
    n_all, chans = waves.shape
    first_v = np.zeros(chans, np.int64)
    memory = np.full((chans, 2, SIZES[0]), -999, np.int64)          # levels of the last two blocks
    length = np.full((chans, 2), SIZES[0], np.int64)
    kept = np.full((chans, 3, SLOTS), 40, np.int64)                 # last step, texture level, side-from-mid
    kept[:, 2] = 0
    was_on = np.zeros((chans, SLOTS), np.int64)
    was_gap = np.ones(chans, np.int64)
    was_apart = np.zeros(SLOTS, np.int64)
    half = math.sqrt(0.5)
    cx, inp, ct = np.zeros(INPUTS, np.int64), np.zeros(INPUTS, np.int64), np.zeros(INPUTS, np.int64)
    seed, was_shaped, at, a, j, before = 12345, 0, 0, 0, 0, 1
    todo = np.zeros(16, np.int64)
    while a < n_all:
        # -- how this stretch of 4096 samples is cut
        depth, todo[0], jj = 1, 0, j
        while depth:
            depth -= 1
            si = todo[depth]
            split = 0
            if si < 5:
                ct[:] = 0
                ct[1], ct[2], ct[3] = si, si * 8 + before, before
                split = _side(st, 8, 0, ct, cx, inp, 1 if (not dec and plan[jj] > si) else 0, dec)
            if split:
                todo[depth] = todo[depth + 1] = si + 1
                depth += 2
            else:
                plan[jj] = before = si
                jj += 1
        for j in range(j, jj):
            si = plan[j]
            n, bands, first = SIZES[si], COUNT[si], int(TEXTURE_FROM * 2 * SIZES[si] / SR)
            cells = n // GRID
            if cells >= 2:                                         # envelope of the texture, 3 dB steps
                s0, flag = a // GRID, 0
                if not dec:
                    for i in range(cells):
                        flag |= 1 if shape[s0 + i] else 0
                ct[:] = 0
                ct[1], ct[2] = was_shaped, si
                was_shaped = _side(st, 6, 0, ct, cx, inp, flag, dec)
                p1 = p2 = 0
                if was_shaped:
                    for i in range(cells):
                        ct[0], ct[1], ct[2], ct[3], ct[4], ct[5] = 0, p1, i, p1 * 32 + p2, 0, 1
                        shape[s0 + i] = w = max(-8, min(5, p1 + _num(st, 7, ct, cx, inp, shape[s0 + i] - p1, dec)))
                        p1, p2 = w, p1
            # A wide sound costs less as left and right than as middle and side.
            pair, apart, finer = np.zeros((n, chans)), np.zeros(BANDS, np.int64), np.zeros(BANDS, np.int64)
            if not dec:
                for ch in range(chans):
                    for k in range(n):
                        pair[k, ch] = x_in[a + k, ch]
            if chans == 2:
                o1 = 0
                for b in range(bands):
                    e0, e1, sl = EDGE[si, b], EDGE[si, b + 1], SLOT[si, b]
                    if not dec:
                        apart[b], finer[b] = _pairing(pair, e0, e1, 2.0 ** (want[at + b] / 4 - UNIT), was_apart[sl], may[at + b])
                    w0 = was_apart[sl]
                    ct[0], ct[1], ct[2] = w0 * 2 + o1, sl * 4 + w0 * 2 + o1, si * 4 + w0 * 2 + o1
                    ct[3], ct[4], ct[5] = was_apart[SLOT1[si, b]] * 4 + w0 * 2 + o1, w0, was_on[0, sl] * 2 + w0
                    o1 = apart[b] = _side(st, 9, 0, ct, cx, inp, apart[b], dec)
                    for i in range(SLOT0[si, b], SLOT1[si, b] + 1):
                        was_apart[i] = o1
                    if not dec and o1:
                        for k in range(e0, e1):
                            l, r = (pair[k, 0] + pair[k, 1]) * half, (pair[k, 0] - pair[k, 1]) * half
                            pair[k, 0], pair[k, 1] = l, r
            moved = np.zeros(BANDS, np.int64)
            mid, mid_on = np.zeros(n, np.int64), np.zeros(BANDS, np.int64)
            for ch in range(chans):
                x, q, step = np.zeros(n), np.zeros(n, np.int64), np.zeros(BANDS)
                on, v, own, lean = (np.zeros(BANDS, np.int64), np.zeros(BANDS, np.int64),
                                    np.zeros(BANDS, np.int64), np.zeros(BANDS, np.int64))
                level, last, older = np.full(n, -999, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
                _resize(memory[ch, 0], length[ch, 0], n, last)
                _resize(memory[ch, 1], length[ch, 1], n, older)
                gap = 0
                if not dec:
                    for k in range(n):
                        x[k] = pair[k, ch]
                    for b in range(bands):
                        e0, e1, sl = EDGE[si, b], EDGE[si, b + 1], SLOT[si, b]
                        if ch:                                     # what the middle already says about the side
                            num, den, own_p = 0.0, 1e-20, 1e-20
                            for k in range(e0, e1):
                                m = waves[a + k, 0] + texture[a + k, 0] if mid_on[b] else pair[k, 0]
                                num, den, own_p = num + x[k] * m, den + m * m, own_p + x[k] * x[k]
                            w, w0 = max(-8, min(8, int(round(8 * num / den)))), kept[ch, 2, sl]
                            if apart[b]:
                                num, w, w0 = 0.0, 0, 0
                            left = own_p - w / 4 * num + (w / 8) ** 2 * den
                            left0 = own_p - w0 / 4 * num + (w0 / 8) ** 2 * den
                            hidden = 2.0 ** (want[at + b] / 2 - 2 * UNIT) / 12 * (e1 - e0)
                            if left0 <= left + hidden or (si > 3 and not apart[b]):
                                w = w0
                            elif own_p <= left + hidden:
                                w = 0
                            lean[b] = w
                            for k in range(e0, e1):
                                x[k] -= w / 8 * (waves[a + k, 0] + texture[a + k, 0] if mid_on[b] else pair[k, 0])
                        s, s0 = want[at + b] + (finer[b] if ch == 0 else 0), kept[ch, 0, sl]
                        if abs(s - s0) <= 1 + (0 if si < 2 else (1 if si < 4 else 2)):
                            s = s0
                        top, power = 0.0, 0.0
                        for k in range(e0, e1):
                            top, power = max(top, abs(x[k])), power + x[k] * x[k]
                        s = max(1, min(120, s))
                        while top > 250 * 2.0 ** (s / 4 - UNIT) and s < 120:       # 48 dB under a pure tone is plenty
                            s += 1
                        step[b], own[b], v[b] = 2.0 ** (s / 4 - UNIT), 4 * s, s
                        power /= e1 - e0
                        noise = may[at + b]
                        if noise:                                  # flat like noise, or it stays waves
                            lg = 0.0
                            for k in range(e0, e1):
                                lg += math.log10(x[k] * x[k] + 1e-6 * power + 1e-30)
                            crest = 10 * (math.log10(power + 1e-30) - lg / (e1 - e0))
                            noise = crest <= 5.5 + min(5.0, flat / math.sqrt(e1 - e0))
                        on[b] = 1 if (top > pk * step[b] and not noise) else 0
                        if not on[b]:
                            v[b] = _texture_level(power, kept[ch, 1, sl], step[b], e1 - e0,
                                                  (0 if CENTRE[si, b] > 4000 else 1) + (0 if si < 3 else 1))
                            for k in range(e0, e1):
                                level[k] = 4 * v[b] - 5 if v[b] else -999
                    _waves(0, st, x, step, own, on, si, last, older, mid, ch, lam, land, q, level)
                    rest, holes = 0.0, 1e-9
                    for b in range(bands):
                        if on[b]:
                            e0, e1, used, zero, power = EDGE[si, b], EDGE[si, b + 1], 0, 0.0, 0.0
                            for k in range(e0, e1):
                                power += x[k] * x[k]
                                if q[k]:
                                    used += 1
                                else:
                                    zero += x[k] * x[k]
                            if used == 0:
                                on[b] = 0
                                v[b] = _texture_level(power / (e1 - e0), kept[ch, 1, SLOT[si, b]], step[b], e1 - e0,
                                                      (0 if CENTRE[si, b] > 4000 else 1) + (0 if si < 3 else 1))
                            else:
                                rest, holes = rest + zero / (step[b] * step[b]), holes + e1 - e0 - used
                    r = gap_k * math.sqrt(rest / holes)
                    gap = 0 if r < 0.07 else (1 if r < 0.20 else (2 if r < 0.33 else 3))
                # -- side information: which bands are waves, how coarse, how loud
                start, g0 = st[3][3], was_gap[ch]
                if si <= 3:
                    ct[0], ct[1], ct[2], ct[3], ct[4], ct[5] = 0, g0, g0 * 8 + si, ch, ch * 4 + g0, 0
                    hi = _side(st, 4, 0, ct, cx, inp, gap >> 1, dec)
                    ct[5] = hi
                    gap = was_gap[ch] = hi * 2 + _side(st, 4, 1 + hi, ct, cx, inp, gap & 1, dec)
                else:
                    gap = 1
                on1 = d1 = d2 = 0
                for b in range(bands):
                    sl = SLOT[si, b]
                    t0, t1 = was_on[ch, sl], was_on[ch, SLOT1[si, b]]
                    ct[0], ct[1], ct[2] = t0 * 4 + on1 * 2 + t1, sl * 4 + t0 * 2 + on1, si * 4 + t0 * 2 + on1
                    ct[3], ct[4], ct[5] = (mid_on[b] if ch else 2) * 4 + t0 * 2 + on1, sl * 8 + si, ch * 2 + t0
                    on[b] = o = _side(st, ch, 0, ct, cx, inp, on[b], dec)
                    if ch and apart[b]:
                        lean[b] = 0
                    elif ch and si > 3:
                        lean[b] = kept[ch, 2, sl]
                    elif ch:
                        w0 = kept[ch, 2, sl]
                        ct[0], ct[1], ct[2], ct[3] = w0, o * 32 + w0, sl, si * 2 + o
                        ct[4], ct[5] = (lean[b - 1] if b else 0) * 32 + w0, 0
                        lean[b] = max(-8, min(8, w0 + _num(st, 5, ct, cx, inp, lean[b] - w0, dec)))
                    s0 = kept[ch, 0 if o else 1, sl]
                    da, db = max(-9, min(9, d1)), max(-9, min(9, d2))
                    lo = max(-12, min(12, v[b - 1] - s0 if b and on[b - 1] == o else 99))
                    ct[0], ct[1], ct[2] = da * 2 + o, (da * 32 + lo) * 2 + o, sl * 2 + o
                    ct[3], ct[4], ct[5] = (moved[b] * 32 + da) * 2 + o, (db * 32 + da) * 2 + o, (si * 32 + da) * 2 + o
                    d = _num(st, 3 - o, ct, cx, inp, v[b] - s0, dec)
                    v[b] = max(0, min(120, s0 + d))
                    d1, d2, moved[b], on1 = d, d1, max(-9, min(9, d)), o
                    step[b], own[b] = 2.0 ** (v[b] / 4 - UNIT), 4 * v[b]
                    for i in range(SLOT0[si, b], SLOT1[si, b] + 1):
                        kept[ch, 0 if o else 1, i], was_on[ch, i] = v[b], o
                        if not apart[b]:
                            kept[ch, 2, i] = lean[b]
                    if not o:
                        for k in range(EDGE[si, b], EDGE[si, b + 1]):
                            level[k] = 4 * v[b] - 5 if v[b] else -999
                stats[0] += st[3][3] - start
                _waves(2 if dec else 1, st, x, step, own, on, si, last, older, mid, ch, lam, land, q, level)
                xx, zz = np.zeros(n), np.zeros(n)
                seed = _strengths(q, on, v, gap, si, land, xx, zz, seed, first)
                if ch:
                    for b in range(bands):
                        if lean[b]:
                            for k in range(EDGE[si, b], EDGE[si, b + 1]):
                                xx[k] += lean[b] / 8 * waves[a + k, 0]
                                zz[k] += lean[b] / 8 * texture[a + k, 0]
                for k in range(n):
                    waves[a + k, ch], texture[a + k, ch] = xx[k], zz[k]
                    stats[1] += 1 if q[k] else 0
                memory[ch, 1, :length[ch, 0]] = memory[ch, 0, :length[ch, 0]]
                length[ch, 1], length[ch, 0] = length[ch, 0], n
                memory[ch, 0, :n] = level
                if ch == 0:
                    mid_on = on
                    for k in range(n):
                        mid[k] = abs(q[k])
            for b in range(bands):
                if apart[b]:                                       # left and right, back to middle and side
                    for k in range(a + EDGE[si, b], a + EDGE[si, b + 1]):
                        l, r, zl, zr = waves[k, 0], waves[k, 1], texture[k, 0], texture[k, 1]
                        waves[k, 0], waves[k, 1] = (l + r) * half, (l - r) * half
                        texture[k, 0], texture[k, 1] = (zl + zr) * half, (zl - zr) * half
            at += bands
            a += n
        j = jj
    first_v[0] = j
    return first_v[0]


def _rebuild(waves: np.ndarray, texture: np.ndarray, plan: np.ndarray, shape: np.ndarray, n: int) -> np.ndarray:
    """Waves plus shaped texture, as left and right."""
    sizes = np.array(SIZES)[plan]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    y, z = inverse(waves, bounds), inverse(texture, bounds)
    gain = np.ones(len(shape), y.dtype)
    for a, size in zip(bounds[:-1] // GRID, sizes // GRID):
        if size >= 2 and shape[a:a + size].any():
            e = 2.0 ** shape[a:a + size]
            gain[a:a + size] = np.sqrt(e / e.mean())
    if (gain != 1).any():                                           # cells join with a ramp of 64 samples
        ramp = ((np.arange(64) + 0.5) / 64).astype(y.dtype)
        for c in range(z.shape[1]):
            z[:, c] *= np.repeat(gain, GRID)
        for i in np.flatnonzero(np.diff(gain)):
            k = slice((i + 1) * GRID - 32, (i + 1) * GRID + 32)
            held = np.where(np.arange(64) < 32, gain[i], gain[i + 1])
            z[k] *= ((gain[i] * (1 - ramp) + gain[i + 1] * ramp) / held)[:, None]
    y += z
    if y.shape[1] == 2:
        y = np.stack([y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]], 1) * y.dtype.type(math.sqrt(0.5))
    return y[:n]


def ride(y: np.ndarray, top: float = CEILING) -> np.ndarray:
    """Keep peaks under full scale by moving the volume, never by bending the wave.

    Rounded waves of a loud master add up to peaks above 1. The volume dips
    around each such peak along a smooth curve some 25 ms long.
    """
    cells = -(-len(y) // RIDE)
    peaks = np.abs(y).max(1) if len(y) else np.zeros(0)
    peaks = np.pad(peaks, (0, cells * RIDE - len(y))).reshape(cells, RIDE).max(1) if cells else peaks
    if not (peaks > top).any():
        return y
    need = np.pad(np.minimum(1.0, top / np.maximum(peaks, 1e-9)), RIDE_REACH + 1 + RIDE_REACH, constant_values=1.0)
    held = np.min(np.lib.stride_tricks.sliding_window_view(need, 2 * RIDE_REACH + 3), axis=1)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(2 * RIDE_REACH + 1) + 1) / (2 * RIDE_REACH + 2))
    volume = np.lib.stride_tricks.sliding_window_view(held, len(w)) @ (w / w.sum())
    curve = np.interp(np.arange(len(y)), np.arange(cells) * RIDE + (RIDE - 1) / 2, volume)
    return (y * curve[:, None]).astype(y.dtype)


# ----------------------------------------------------------------- ear model
_HALF = 0.5
_ff = np.linspace(0, SR / 2, 20001)
_FE = np.interp(np.arange(0, bark(SR / 2) + _HALF, _HALF), bark(_ff), _ff)
FM = 0.5 * (_FE[1:] + _FE[:-1])                                      # centres of the half-Bark zones
ZONES = len(FM)


def _zone_powers(x: np.ndarray, width: int, hop: int, count: int, tonal: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Power density per zone (and how tone-like it is) from Hann spectra."""
    pad = np.concatenate([np.zeros(width, x.dtype), x, np.zeros(2 * width, x.dtype)])
    window = np.hanning(width + 1)[:-1]
    f = np.arange(width // 2 + 1) * SR / width
    lo, hi = np.searchsorted(f, _FE[:-1]), np.searchsorted(f, _FE[1:])
    lone = np.minimum(np.round(FM * width / SR).astype(int), len(f) - 1)
    lo, hi = np.where(hi > lo, lo, lone), np.where(hi > lo, hi, lone + 1)
    reach = np.maximum(8, np.diff(_FE) * width / SR)
    near_hi = np.minimum(len(f), FM * width / SR + reach + 1).astype(int)
    near_lo = np.minimum(np.maximum(1, FM * width / SR - reach).astype(int), near_hi - 8)
    power, ton = np.zeros((count, ZONES)), np.zeros((count, ZONES)) if tonal else None
    for i in range(0, count, 256):
        at = np.arange(i, min(i + 256, count)) * hop + hop // 2 + width // 2
        p = np.abs(rfft(pad[at[:, None] + np.arange(width)] * window, axis=1)) ** 2 / (window ** 2).sum()
        c = np.pad(np.cumsum(p, 1), ((0, 0), (1, 0)))
        power[i:i + 256] = (c[:, hi] - c[:, lo]) / (hi - lo) + 1e-12
        if tonal:
            g = np.pad(np.cumsum(np.log(p + 1e-12), 1), ((0, 0), (1, 0)))
            w = near_hi - near_lo
            flat = 10 * np.log10((c[:, near_hi] - c[:, near_lo]) / w + 1e-20)
            flat -= (g[:, near_hi] - g[:, near_lo]) / w * 10 / math.log(10)
            ton[i:i + 256] = np.clip((flat - 4) / 16, 0, 1)          # noise reads 2.5 dB, a tone 20 or more
    return power, ton


def hearing(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(allowed noise, power, tonality)`` per 256 samples and half-Bark zone.

    Tones hide less noise than noise does (14.5 dB + 1 dB per Bark against
    5.5 dB), masking spreads upwards by 13 dB and downwards by 27 dB per Bark
    and fades over some 20 ms, and bass keeps at least 20 dB of accuracy.
    """
    n = len(x)
    count = n // GRID
    slow, ton = _zone_powers(x, 4096, 1024, n // 1024, True)
    fast, _ = _zone_powers(x, 512, GRID, count, False)
    h = np.hanning(18)[1:-1]
    smooth = np.stack([np.convolve(v, h / h.sum(), "same") for v in fast.T], 1)
    slow, ton = np.repeat(slow, 4, 0)[:count], np.repeat(ton, 4, 0)[:count]
    power = slow * np.clip(fast / (smooth + 1e-12), 1e-4, 30) ** np.clip((FM - 150) / 350, 0, 1)
    z, width = np.arange(ZONES) * _HALF, np.diff(_FE)
    dz = z[:, None] - z[None]
    spread = 10 ** (np.where(dz >= 0, -13 * dz, 27 * dz) / 10)
    offset = ton * (14.5 + z) + (1 - ton) * 5.5
    allowed = ((power * width * 10 ** (-offset / 10)) @ (spread.T / spread.sum(1))) / width
    least = 10 ** (-np.interp(z, [0, 4, 9, 13], [20, 17, 9, 5]) / 10)
    allowed = np.minimum(allowed, np.maximum(power * least, allowed * 1e-3))
    for i in range(1, count):
        allowed[i] = np.maximum(allowed[i], allowed[i - 1] * 0.55)
    k = np.maximum(FM, 20) / 1000
    quiet = 10 ** ((3.64 * k ** -0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4 - 96) / 10) * 800 / width
    return np.maximum(allowed, np.minimum(quiet, 1e-4)), power, ton


class _Ear:
    """What the ear model says about a whole song, for blocks of any size."""

    def __init__(self, y: np.ndarray) -> None:
        a = [hearing(y[:, c]) for c in range(y.shape[1])]
        self.allowed = np.mean([v[0] for v in a], 0)
        # A block may not hide noise in its quiet part: the mean leans to the minima.
        self.sum_a = np.pad(np.cumsum(self.allowed ** -0.3, 0), ((1, 0), (0, 0)))
        self.sum_t = np.pad(np.cumsum(np.max([v[2] for v in a], 0), 0), ((1, 0), (0, 0)))
        self.zone = [np.clip(np.searchsorted(_FE, CENTRE[i, :COUNT[i]], side="right") - 1, 0, ZONES - 1)
                     for i in range(len(SIZES))]

    def block(self, start: np.ndarray, si: int) -> Tuple[np.ndarray, np.ndarray]:
        n = SIZES[si]
        i0 = np.maximum(0, (start - n // 4) // GRID)
        i1 = np.maximum(np.minimum(len(self.allowed), -(-(start + n + n // 4) // GRID)), i0 + 1)
        d = (i1 - i0)[:, None]
        z = self.zone[si]
        return (((self.sum_a[i1] - self.sum_a[i0]) / d) ** (-1 / 0.3))[:, z], ((self.sum_t[i1] - self.sum_t[i0]) / d)[:, z]


def _texture_floor(gdb: float) -> float:
    """Texture is allowed above this frequency; the better the quality, the higher."""
    return 10000.0 * 2.0 ** (-gdb / 6.0)


def _choose_blocks(x: np.ndarray, ear: _Ear, gdb: float) -> np.ndarray:
    """The cheapest way to cut every 4096 samples into blocks, by estimated bits."""
    n, g, cost = len(x), 10 ** (gdb / 10), []
    for si, size in enumerate(SIZES):
        m, c = n // size, np.zeros(n // size)
        allowed, ton = ear.block(np.arange(m) * size, si)
        p = forward(x, np.arange(0, n + 1, size)).reshape(m, size, -1) ** 2
        for b in range(COUNT[si]):
            light = (CENTRE[si, b] > _texture_floor(gdb)) & (ton[:, b] < 0.35)
            bits = np.log2(1 + p[:, EDGE[si, b]:EDGE[si, b + 1]] / (12 * g * allowed[:, b, None, None])).sum((1, 2)) * 0.5
            c += np.where(light, 0.15, 1.0) * bits + 10.0              # 10 bits of bookkeeping per band
        cost.append(c)
    best, plan = cost[-1], [[len(SIZES) - 1]] * len(cost[-1])
    for si in range(len(SIZES) - 2, -1, -1):
        halves = best[0::2] + best[1::2]
        plan = [[si] if cost[si][i] <= halves[i] else plan[2 * i] + plan[2 * i + 1] for i in range(len(halves))]
        best = np.minimum(cost[si], halves)
    return np.array([s for p in plan for s in p], np.int64)


# ------------------------------------------------------------- whole songs
_PAR = np.array([0.15, 0.62, 0.5, 0.0, 28.0])                          # lambda, peak, gap, -, flatness
_LAND = np.array([-0.03, -0.01, -0.02])                               # where 1, 2 and larger numbers land
_HEAD = "<BBIHH"                                                      # version, channels, samples, gain, meta length


def encode(y: np.ndarray, quality: Any = "best", meta: Optional[Dict[str, Any]] = None,
           progress: Optional[Callable[[str], None]] = None) -> Tuple[bytes, np.ndarray, Dict[str, Any]]:
    """``(payload, what a receiver hears, details)`` for sound at 44.1 kHz.

    ``quality`` is a name from :data:`QUALITY` or the allowed noise in dB
    against the masking threshold.
    """
    say = progress or (lambda text: None)
    gdb = float(QUALITY[quality]) if isinstance(quality, str) else float(quality)
    y = np.asarray(y, np.float32)
    y = np.nan_to_num(y[:, None] if y.ndim == 1 else y[:, :2], posinf=1.0, neginf=-1.0)
    if y.shape[1] == 2 and np.array_equal(y[:, 0], y[:, 1]):
        y = y[:, :1]
    n, chans = y.shape
    full = np.zeros((max(1, -(-n // SIZES[0])) * SIZES[0], chans), np.float32)
    full[:n] = y
    body, out, blocks, stats, above = _write(full, gdb, say, gdb <= WIDE)
    if gdb <= WIDE:
        say("Writing the highest part")
        high, extra, _, more, _ = _write(_mirror(above), gdb + 10.0, lambda text: None, False)
        out, stats, body = out + _mirror(extra), stats + more, struct.pack("<I", len(body)) + body + high
    out = out[:n]
    peak = float(np.abs(out).max()) if n else 0.0
    # A loud master is turned down as a whole, as streaming services do. Riding
    # only catches the last half dB, or it would pump on every beat.
    gain = min(65535, int(65535 * 1.05 / peak)) if peak > 1.05 else 65535
    text = json.dumps(meta or {}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload = struct.pack(_HEAD, FULL if gdb <= WIDE else VERSION, chans, n, gain, len(text)) + text + body
    seconds = max(n / SR, 1e-9)
    return payload, ride(out * np.float32(gain / 65535), 1.0 if gdb <= WIDE else CEILING), {
        "blocks": blocks, "waves": int(stats[1]), "kbps": 8 * len(payload) / seconds / 1000,
        "side_kbps": 8 * stats[0] / seconds / 1000, "gain": gain / 65535}


def _mirror(y: np.ndarray) -> np.ndarray:
    """The spectrum upside down: 22 kHz becomes 0 and 16 kHz becomes 6. Twice is the same sound."""
    y = y.copy()
    y[1::2] *= -1
    return y


def _write(full: np.ndarray, gdb: float, say: Callable[[str], None], above: bool
           ) -> Tuple[bytes, np.ndarray, int, np.ndarray, Optional[np.ndarray]]:
    """One stream: ``(bits, what a receiver hears, blocks, counts, the sound above TOP)``."""
    chans = full.shape[1]
    say("Listening")
    ear = _Ear(full)
    high = sosfiltfilt(butter(4, 3500, "highpass", fs=SR, output="sos"), full, axis=0)
    high = (high ** 2).sum(1).reshape(-1, GRID).sum(1) + 1e-9
    x = full if chans == 1 else np.stack([full[:, 0] + full[:, 1], full[:, 0] - full[:, 1]], 1) * np.float32(math.sqrt(0.5))
    say("Cutting it into blocks")
    plan = _choose_blocks(x, ear, gdb)
    bounds = np.concatenate([[0], np.cumsum(np.array(SIZES)[plan])])
    want, may, shape = [None] * len(plan), [None] * len(plan), np.zeros(len(high), np.int64)
    for si in np.unique(plan):
        at = np.flatnonzero(plan == si)
        allowed, ton = ear.block(bounds[at], si)
        steps = np.round(4 * (0.5 * np.log2(12 * 10 ** (gdb / 10) * allowed) + UNIT)).astype(np.int64)
        noise = ((CENTRE[si, :COUNT[si]] > _texture_floor(gdb)) & (ton < 0.35)).astype(np.int64)
        for i, k in enumerate(at):
            want[k], may[k] = steps[i], noise[i]
    for a, si in zip(bounds[:-1] // GRID, plan):
        cells = SIZES[si] // GRID
        if cells >= 2:
            e = high[a:a + cells]
            e = np.clip(np.round(np.log2(e / e.mean())), -8, 5).astype(np.int64)
            shape[a:a + cells] = e if e.max() - e.min() >= 2 else 0
    say("Writing the waves")
    data = np.zeros(len(full) * chans * 3 + 1024, np.uint8)
    st = _state(data, False)
    waves, texture, stats = np.zeros_like(x), np.zeros_like(x), np.zeros(2)
    _walk(False, st, plan, forward(x, bounds), waves, texture, np.concatenate(want), np.concatenate(may), shape,
          _PAR, _LAND, stats)
    r, end = st[3], int(st[3][3])
    data[end:end + 4] = np.frombuffer(struct.pack(">I", int(r[1])), np.uint8)     # any value inside the last interval
    body = bytes(data[:end + 4])
    rest = None
    if above:
        rest = forward(x, bounds)
        for a, si in zip(bounds[:-1], plan):
            rest[a:a + EDGE[si, COUNT[si]]] = 0
        rest = inverse(rest, bounds)
        if chans == 2:
            rest = np.stack([rest[:, 0] + rest[:, 1], rest[:, 0] - rest[:, 1]], 1) * np.float32(math.sqrt(0.5))
    return body, _rebuild(waves, texture, plan, shape, len(full)), len(plan), stats, rest


def read_head(payload: bytes) -> Dict[str, Any]:
    """Length, channels and the song's own notes, without decoding the sound."""
    size = struct.calcsize(_HEAD)
    if len(payload) < size:
        raise ValueError("this wave file is cut short")
    version, chans, n, gain, length = struct.unpack(_HEAD, payload[:size])
    if version not in (VERSION, FULL) or chans not in (1, 2):
        raise ValueError(f"this wave file needs a newer reader (version {version})")
    meta = json.loads(payload[size:size + length].decode("utf-8"))
    body = payload[size + length:]
    high = b""
    if version == FULL:
        cut = 4 + struct.unpack("<I", body[:4])[0] if len(body) >= 4 else 4
        body, high = body[4:cut], body[cut:]
    return {"format": FORMAT, "v": version, "sr": SR, "n": n, "channels": chans, "gain": gain / 65535,
            "name": str(meta.get("name", "")), "meta": meta, "_body": body, "_high": high}


def _read(payload: bytes, part: str = "_body") -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(head, waves, texture, plan, shape)`` from one stream of a file."""
    head = read_head(payload)
    body = head[part]
    del head["_body"], head["_high"]
    n, chans = head["n"], head["channels"]
    total = max(1, -(-n // SIZES[0])) * SIZES[0]
    if total > SR * 3600 * 4:
        raise ValueError("this wave file claims to be longer than four hours")
    st = _state(np.frombuffer(body, np.uint8).copy(), True)
    plan, shape = np.zeros(total // SIZES[-1], np.int64), np.zeros(total // GRID, np.int64)
    waves, texture, stats = np.zeros((total, chans), np.float32), np.zeros((total, chans), np.float32), np.zeros(2)
    none = np.zeros(1, np.int64)
    blocks = _walk(True, st, plan, waves, waves, texture, none, none, shape, _PAR, _LAND, stats)
    head["blocks"], head["waves"] = int(blocks), int(stats[1])
    return head, waves, texture, plan[:blocks], shape


def decode(payload: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """``(sound, head)``: the sum of the waves in a file, ``(n, channels)``."""
    head, waves, texture, plan, shape = _read(payload)
    y = _rebuild(waves, texture, plan, shape, head["n"])
    if head["v"] == FULL:
        y = y + _mirror(_rebuild(*_read(payload, "_high")[1:], head["n"]))
    return ride(y * np.float32(head["gain"]), 1.0 if head["v"] == FULL else CEILING), head


def equation_text(payload: bytes, strongest: int = 6) -> str:
    """The equations written out: the strongest waves of every block.

    A song holds a million waves or so; the file has them all, this has the
    ones that carry the sound. Amplitudes are those of the middle, (L + R) / 2.
    """
    head, waves, _, plan, _ = _read(payload)
    out = [f"# {head['name']} - {head['waves']:,} cosine waves in {head['blocks']:,} blocks", "# y(t) = w(t) * (sum of the waves), t in seconds from the start of the block,",
           "# w = the window that joins the blocks", ""]
    at, scale = 0, head["gain"] * (math.sqrt(0.5) if head["channels"] == 2 else 1.0)
    for si in plan:
        n = SIZES[si]
        x = waves[at:at + n, 0].astype(float) * math.sqrt(2 / n) * scale
        top = [k for k in np.argsort(-np.abs(x))[:strongest] if abs(x[k]) > 1e-5]
        text = " ".join(f"{'-' if x[k] < 0 else '+'} {abs(x[k]):.5f}*cos(2*pi*{(k + 0.5) * SR / (2 * n):.2f}*t)" for k in top)
        rest = int(np.count_nonzero(x)) - len(top)
        out.append(f"{at / SR:.4f} s, {n} samples: y = w * ({text.removeprefix('+ ') or '0'}{f' + {rest} more' if rest > 0 else ''})")
        at += n
    return "\n".join(out) + "\n"


__all__ = ["QUALITY", "SR", "encode", "decode", "read_head", "equation_text", "forward", "inverse", "hearing", "ride"]
