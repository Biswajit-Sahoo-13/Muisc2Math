"""The exact mode: equations + the stored remainder = the original, bit for bit.

100% comes from identity and exact coding of the residual, never from
modeling. After the equations fit the song, ``y - render`` is FLAC-compressed
in memory; reconstruction is render + decoded residual.

Two modes, chosen by what the source is:

- ``pcm`` - the source sits on an integer PCM grid (any decoded WAV, FLAC or
  MP3). Source and render are both taken to that grid and the residual is an
  integer difference modulo the word size, so it always fits the word and
  adding it back is exact. A CRC of the source travels with it.
- ``scaled`` - a floating-point source, or a deliberately lossy bit depth.
  The residual is scaled to its own peak; the error is bounded by
  ``peak / 2^(bits-1)`` but it is not lossless, and the payload says so.

The first version used ``scaled`` for everything. A residual that peaks above
full scale then gets a step wider than the source's own: on a real 15 s run
44.6% of the samples came back up to 2 LSB wrong (D14,
tests/test_exact_codec.py).

What this is not: a way to beat FLAC. An independent render is mostly
unrelated to the source sample by sample, so the residual costs about as many
bits as the source did - see tools/size_report.py, which prints both.
"""
from __future__ import annotations

import io
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

_GRID_TOL = 1e-6  # how far off an integer a PCM sample may sit (float noise)


class ExactReconstructionError(ValueError):
    """The render is not the one this residual was made for."""


def _quantize(residual: np.ndarray, bits: int):
    # Scale by 2^(bits-1) so the FLAC PCM round-trip is EXACT: writing
    # q/2^(bits-1) as PCM_bits and reading it back returns q/2^(bits-1)
    # with no second rounding (a 32767 scale would not survive the
    # container's 32768 grid).
    peak = float(np.max(np.abs(residual))) if residual.size else 0.0
    if peak <= 1e-12:
        peak = 1e-12
    scale = float(2 ** (bits - 1))
    q = np.clip(np.round(residual / peak * scale), -scale, scale - 1)
    return q.astype(np.int64), peak, scale


def _flac_subtype(bits: int) -> str:
    return "PCM_S8" if bits == 8 else f"PCM_{bits}"


def _flac_int(q: np.ndarray, bits: int, sr: int) -> bytes:
    """FLAC of integers that fit ``bits``. Written as int32, never via float."""
    buf = io.BytesIO()
    sf.write(buf, (q.astype(np.int64) << (32 - bits)).astype(np.int32), sr,
             format="FLAC", subtype=_flac_subtype(bits))
    return buf.getvalue()


def _unflac_int(data: bytes, bits: int) -> np.ndarray:
    dec, _ = sf.read(io.BytesIO(data), dtype="int32")
    return dec.astype(np.int64) >> (32 - bits)


def _pcm_grid(x: np.ndarray, bits: int) -> Optional[Tuple[int, np.ndarray]]:
    """``(bits, integers)`` for the coarsest PCM grid the source sits on."""
    for b in (16, 24):
        if b > bits:
            break
        scaled = x * float(2 ** (b - 1))
        ints = np.round(scaled)
        if np.all(np.abs(scaled - ints) <= _GRID_TOL * 2 ** (b - 16)) and (
            ints.size == 0
            or (ints.min() >= -(2 ** (b - 1)) and ints.max() < 2 ** (b - 1))
        ):
            return b, ints.astype(np.int64)
    return None


def _to_grid(x: np.ndarray, bits: int) -> np.ndarray:
    full = 2 ** (bits - 1)
    return np.clip(np.round(x * float(full)), -full, full - 1).astype(np.int64)


def _wrap(q: np.ndarray, bits: int) -> np.ndarray:
    """Into [-2^(bits-1), 2^(bits-1)) modulo 2^bits."""
    full = 2 ** (bits - 1)
    return ((q + full) & (2 * full - 1)) - full


def _crc(ints: np.ndarray) -> int:
    return zlib.crc32(ints.astype("<i4").tobytes())


def encode_exact_residual(
    y: np.ndarray,
    recon: np.ndarray,
    sr: int,
    bits: int = 16,
) -> Dict[str, Any]:
    """FLAC-compress the residual; return the payload and honest stats.

    ``flac_bytes`` is the entire cost of the exact mode beyond the equations
    themselves. ``lossless`` is True only when reconstruction returns the
    source's own samples.
    """
    x = np.asarray(y, dtype=np.float64)
    r = np.asarray(recon, dtype=np.float64)
    n = min(x.size, r.size)
    residual = x[:n] - r[:n]
    raw_bytes = int(n * (bits // 8))
    out: Dict[str, Any] = {
        "sr": sr,
        "n_samples": int(n),
        "bits": bits,
        "raw_residual_bytes": raw_bytes,
    }
    grid = _pcm_grid(x[:n], bits)
    if grid is not None:
        pcm_bits, y_int = grid
        q = _wrap(y_int - _to_grid(r[:n], pcm_bits), pcm_bits)
        flac_bytes = _flac_int(q, pcm_bits, sr)
        out.update({
            "mode": "pcm", "lossless": True, "pcm_bits": pcm_bits,
            "crc32": _crc(y_int), "flac_bytes": flac_bytes,
            "residual_peak": float(np.max(np.abs(residual))) if n else 0.0,
            "quantization_error_max": 0.0,
        })
    else:
        q, peak, scale = _quantize(residual, bits)
        flac_bytes = _flac_int(q, bits, sr)
        err = float(np.max(np.abs(residual - q / scale * peak))) if n else 0.0
        out.update({
            "mode": "scaled", "lossless": False, "flac_bytes": flac_bytes,
            "residual_peak": peak, "quantization_error_max": round(err, 10),
        })
    out["flac_vs_raw_pct"] = round(100.0 * len(flac_bytes) / max(raw_bytes, 1), 1)
    return out


def exact_reconstruct(
    recon: np.ndarray,
    payload: Dict[str, Any],
) -> np.ndarray:
    """Reconstruct y = render + decoded residual.

    In ``pcm`` mode the result is the source, checked against its CRC:
    a render from other equations, or from an engine version that rounds
    differently, raises :class:`ExactReconstructionError` instead of
    returning noise.
    """
    r = np.asarray(recon, dtype=np.float64)
    out = r.copy()
    if payload.get("mode") == "pcm":
        bits = int(payload["pcm_bits"])
        q = _unflac_int(payload["flac_bytes"], bits)
        if r.size < q.size:
            raise ExactReconstructionError(
                f"the render has {r.size} samples, the residual {q.size}"
            )
        y_int = _wrap(_to_grid(r[: q.size], bits) + q, bits)
        if _crc(y_int) != int(payload["crc32"]):
            raise ExactReconstructionError(
                "this residual was made for a different render, so adding it "
                "cannot restore the source"
            )
        out[: q.size] = y_int / float(2 ** (bits - 1))
        return out
    bits = int(payload.get("bits", 16))
    dec = _unflac_int(payload["flac_bytes"], bits) / float(2 ** (bits - 1))
    n = min(r.size, dec.size)
    out[:n] = out[:n] + dec[:n] * float(payload["residual_peak"])
    return out
