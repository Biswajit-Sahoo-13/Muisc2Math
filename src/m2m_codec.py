"""The bit coder behind ``.m2m`` files: small integers, predicted from the song.

Beat equations are tables of small integers that mostly repeat: the hat of
this bar is the hat of the last bar. Each integer is split into yes/no
decisions, several predictors guess every decision (from the step before, the
same step one beat, one bar and two bars ago, the band below), and an
arithmetic coder charges only for the surprise.

The arithmetic is integer-only on purpose. A decoder must reproduce the
encoder's guesses exactly, and ``exp`` differs in the last digit between
Python and browsers; integers do not. ``site/beat.html`` carries the same
coder in JavaScript, and tests/test_beat_player_parity.py holds the two
together.

The design is the logistic mixing of the PAQ family (Mahoney, 2005), reduced
to what a few kilobytes need.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

_SQUASH = (1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546,
           2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068,
           4079, 4085, 4089, 4092, 4093, 4094)


def squash(d: int) -> int:
    """Logistic curve in integers: stretch domain to a 12-bit probability."""
    if d > 2047:
        return 4095
    if d < -2047:
        return 0
    w = d & 127
    i = (d >> 7) + 16
    return (_SQUASH[i] * (128 - w) + _SQUASH[i + 1] * w + 64) >> 7


def _stretch_table() -> List[int]:
    table, pi = [0] * 4096, 0
    for x in range(-2047, 2048):
        v = squash(x)
        for i in range(pi, v + 1):
            table[i] = x
        pi = v + 1
    for i in range(pi, 4096):
        table[i] = 2047
    return table


_STRETCH = _stretch_table()
_LIMIT = 60                                     # adaptation floor: 1/(n+1.5)
_RATE = [65536 * 2 // (2 * n + 3) for n in range(_LIMIT + 1)]
_LEARN = 10


class _Model:
    """Shared by the encoder and the decoder: predict a bit, then learn it."""

    def __init__(self) -> None:
        self.slots: Dict[Tuple[int, ...], List[int]] = {}
        self.weights: Dict[Tuple[int, int], List[int]] = {}

    def predict(self, kind: int, contexts: Sequence[Tuple[int, ...]]) -> int:
        slots = self.slots
        cells = []
        inputs = []
        for c in contexts:
            cell = slots.get(c)
            if cell is None:
                cell = slots[c] = [32768, 0]
            cells.append(cell)
            st = _STRETCH[cell[0] >> 4]
            inputs.append(st)
            # A context seen often deserves a louder voice than a new one.
            inputs.append(st * min(cell[1], 12) // 12)
        key = (kind, len(inputs))
        w = self.weights.get(key)
        if w is None:
            w = self.weights[key] = [65536 * 6 // (10 * len(contexts))] * len(inputs)
        dot = 0
        for a, b in zip(w, inputs):
            dot += a * b
        p = squash(dot >> 16)
        self._cells, self._inputs, self._w, self._p = cells, inputs, w, p
        return min(max(p, 1), 4094)

    def update(self, bit: int) -> None:
        err = ((bit << 12) - self._p) * _LEARN
        w = self._w
        for i, x in enumerate(self._inputs):
            w[i] += (x * err + 0x2000) >> 14
        for cell in self._cells:
            target = 65535 if bit else 0
            cell[0] += ((target - cell[0]) * _RATE[cell[1]]) >> 16
            if cell[1] < _LIMIT:
                cell[1] += 1


class Encoder:
    """32-bit binary arithmetic encoder over :class:`_Model`."""

    decoding = False

    def __init__(self) -> None:
        self.model = _Model()
        self.lo, self.hi = 0, 0xFFFFFFFF
        self.out = bytearray()

    def bit(self, kind: int, contexts: Sequence[Tuple[int, ...]], bit: int) -> int:
        p = self.model.predict(kind, contexts)
        mid = self.lo + ((self.hi - self.lo) >> 12) * p
        if bit:
            self.hi = mid
        else:
            self.lo = mid + 1
        self.model.update(bit)
        while (self.lo ^ self.hi) & 0xFF000000 == 0:
            self.out.append(self.hi >> 24)
            self.lo = (self.lo << 8) & 0xFFFFFFFF
            self.hi = ((self.hi << 8) & 0xFFFFFFFF) | 255
        return bit

    def finish(self) -> bytes:
        # Enough of ``lo`` to land inside the interval once zeros follow it.
        self.out.append(((self.lo >> 24) + 1) & 255 if self.lo else 0)
        while self.out and self.out[-1] == 0:
            self.out.pop()
        return bytes(self.out)


class Decoder:
    """The mirror image; reading past the end yields zeros."""

    decoding = True

    def __init__(self, data: bytes) -> None:
        self.model = _Model()
        self.data, self.pos = data, 0
        self.lo, self.hi, self.x = 0, 0xFFFFFFFF, 0
        for _ in range(4):
            self.x = (self.x << 8) | self._byte()

    def _byte(self) -> int:
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def bit(self, kind: int, contexts: Sequence[Tuple[int, ...]], bit: int = 0) -> int:
        p = self.model.predict(kind, contexts)
        mid = self.lo + ((self.hi - self.lo) >> 12) * p
        got = 1 if self.x <= mid else 0
        if got:
            self.hi = mid
        else:
            self.lo = mid + 1
        self.model.update(got)
        while (self.lo ^ self.hi) & 0xFF000000 == 0:
            self.lo = (self.lo << 8) & 0xFFFFFFFF
            self.hi = ((self.hi << 8) & 0xFFFFFFFF) | 255
            self.x = ((self.x << 8) & 0xFFFFFFFF) | self._byte()
        return got


def code_int(coder, kind: int, contexts: Sequence[Tuple[int, ...]], value: int = 0) -> int:
    """Code a signed integer: zero?, sign, then size and its low bits.

    ``kind`` separates the tables of different quantities; each context is
    extended with the position in the decision tree.
    """
    def ask(node: int, bit: int) -> int:
        return coder.bit(kind, [(kind, i, node, *c) for i, c in enumerate(contexts)], bit)

    if ask(0, 1 if value == 0 else 0):
        return 0
    neg = ask(1, 1 if value < 0 else 0)
    mag = abs(value)
    # Small sizes one by one (they are the common ones), then by doubling.
    for k in range(1, 7):
        if ask(1 + 2 * k + neg, 1 if mag == k else 0):
            return -k if neg else k
    rest = mag - 7
    width = 0
    while not ask(20 + width, 1 if rest < (1 << (width + 1)) - 1 else 0):
        width += 1
        if width > 20:
            raise ValueError("corrupt .m2m data")
    base = (1 << width) - 1
    low = rest - base
    got = 0
    for k in range(width - 1, -1, -1):
        got = (got << 1) | coder.bit(kind, [(kind, 99, width, k)], (low >> k) & 1)
    mag = 7 + base + got
    return -mag if neg else mag


__all__ = ["Encoder", "Decoder", "code_int", "squash"]
