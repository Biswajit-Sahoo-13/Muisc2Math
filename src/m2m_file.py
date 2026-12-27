"""``.m2m``: one small file that a receiver can turn back into sound.

    bytes = "M2M" + kind + CRC-32 of the rest + payload

Kinds:

- ``W`` a song as a sum of cosine waves (:mod:`src.wave_equation`), bit-coded;
- ``B`` beat equations of a song (:mod:`src.beat_equation`), bit-coded;
- ``T`` a song as text, one sound on each line (:mod:`src.score_text`), deflated;
- ``P`` a Math-DAW project (music written as equations), deflated JSON;
- ``R`` a RES ledger, every parameter its renderer reads;
- ``X`` a RES ledger plus the exact residual: the original PCM, bit for bit.

``unpack`` checks the CRC, so a truncated or edited file is refused instead of
played as noise. ``render_file`` is the whole receiver: bytes in, audio out.
"""
from __future__ import annotations

import json
import lzma
import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src import beat_equation as beat
from src import score_text
from src import wave_equation as wave
from src.m2m_codec import Decoder, Encoder, code_int

MAGIC = b"M2M"


class M2MFormatError(ValueError):
    """Not an .m2m file, or one that was damaged on the way."""


def _wrap(kind: bytes, payload: bytes) -> bytes:
    return MAGIC + kind + struct.pack("<I", zlib.crc32(payload)) + payload


def _open(data: bytes) -> Tuple[bytes, bytes]:
    if len(data) < 9 or data[:3] != MAGIC:
        raise M2MFormatError("this is not an .m2m file")
    kind, crc, payload = data[3:4], struct.unpack("<I", data[4:8])[0], data[8:]
    if zlib.crc32(payload) != crc:
        raise M2MFormatError("this .m2m file is damaged (checksum mismatch)")
    return kind, payload


# ------------------------------------------------------------ beat equations
_HEAD = "<BIIiBBhHB"    # version, sr, n, bpm*1e4, spb, div, tune*10, steps, bands
_FAR = 99               # "there is no such earlier step"


def _clip(v: int, m: int = 14) -> int:
    return max(-m, min(m, v))


def _semi_range(edges: List[int]) -> Tuple[int, int]:
    lo = int(np.ceil(12 * np.log2(edges[0] / 440.0))) - 1
    hi = int(np.floor(12 * np.log2(edges[-1] / 440.0))) + 1
    return lo, hi


def _code_bass(coder, kind: int, src: List[List[int]], spb: int, count: int) -> List[List[int]]:
    """One bass voice: ``[level, end level, phase step, pitch, end pitch]``."""
    rows: List[List[int]] = []
    p_beat, p_bar = beat.BASS_SUB * spb, beat.BASS_SUB * spb * 4
    k_ref = -28
    for j in range(count):
        want = src[j] if src else [0] * 5
        prev = rows[j - 1] if j else [0, 0, 0, -28, -28]
        b1, b4, b8 = (rows[j - p] if j >= p else None for p in (p_beat, p_bar, 2 * p_bar))
        r1, r4, r8 = (_clip(q[0] - prev[1], 20) if q else _FAR for q in (b1, b4, b8))
        quiet = prev[1] == 0
        level = prev[1] + code_int(coder, kind, [
            (quiet,), (r4,), (r1, r4), (r4, r8), (j % p_beat, r1, quiet),
            (_clip(prev[0] - prev[1]), j % beat.BASS_SUB, quiet),
        ], want[0] - prev[1])
        row = [level, 0, 0, k_ref, k_ref]
        if level > beat.FLOOR:
            q1, q4 = (_clip(q[1] - q[0], 20) if q else _FAR for q in (b1, b4))
            jump = _clip(level - prev[1], 6)
            row[1] = level + code_int(coder, kind + 1, [
                (), (q4,), (q1, q4), (jump,), (j % p_beat, q1), (_clip(prev[1] - prev[0]), jump),
            ], want[1] - want[0])
            g1, g4 = (_clip(q[3] - k_ref, 90) if q else _FAR for q in (b1, b4))
            row[3] = k_ref + code_int(coder, kind + 2, [
                (), (g4,), (g1, g4), (jump,), (j % p_beat, g1),
            ], want[3] - k_ref)
            h1, h4 = (_clip(q[4] - q[3], 90) if q else _FAR for q in (b1, b4))
            dk = _clip(row[3] - k_ref, 9)
            row[4] = row[3] + code_int(coder, kind + 3, [
                (), (h4,), (h1, h4), (dk, jump), (_clip(prev[4] - prev[3], 9), dk),
            ], want[4] - want[3])
            d1, d4 = (q[2] if q else _FAR for q in (b1, b4))
            row[2] = code_int(coder, kind + 4, [
                (), (jump,), (d4, jump), (d1, d4), (dk,),
            ], want[2])
            k_ref = row[4]
        rows.append(row)
    return rows


def _code_beat(coder, r: Dict[str, Any], n_steps: int, n_bands: int) -> Dict[str, Any]:
    """Code the tables of a recipe. One walk serves both directions: while
    encoding ``r`` supplies the values, while decoding they come out."""
    enc = not coder.decoding
    spb, fine = int(r["spb"]), int(r["div"]) // 12
    bar = 4 * spb
    lev = [[0] * n_bands for _ in range(n_steps)]
    end = [[0] * n_bands for _ in range(n_steps)]
    zeros = [0] * n_bands
    count = n_steps * beat.BASS_SUB
    bass = _code_bass(coder, 1, r["bass"] if enc else [], spb, count)
    kick = _code_bass(coder, 11, r["kick"] if enc else [], spb, count)

    # -- bands: start and end level per step
    for s in range(n_steps):
        before = end[s - 1] if s else zeros
        up = 0
        for b in range(n_bands):
            ref = before[b]
            v1, v4, v8 = (_clip(lev[s - k][b] - ref, 18) if s >= k else _FAR
                          for k in (spb, bar, 2 * bar))
            level = ref + code_int(coder, 6, [
                (b,), (v4,), (v4, v8), (v1, v4), (up, v4), (up, b), (s % bar, v1),
            ], (r["lev"][s][b] - ref) if enc else 0)
            lev[s][b] = level
            up = _clip(level - ref, 8)
            fall = 0
            if level > beat.FLOOR:
                e1, e4 = (_clip(end[s - k][b] - lev[s - k][b], 18) if s >= k else _FAR
                          for k in (spb, bar))
                near = _clip(end[s][b - 1] - lev[s][b - 1], 9) if b else _FAR
                fall = code_int(coder, 7, [
                    (b,), (e4,), (e1, e4), (near, up), (near, e4), (up, b),
                ], (r["end"][s][b] - r["lev"][s][b]) if enc else 0)
            end[s][b] = level + fall

    # -- tones: which semitones sound, their fine pitch, and their share
    lo, hi = _semi_range(r["edges"])
    tones: List[List[List[int]]] = []
    maps: List[Dict[int, Tuple[int, int]]] = []
    nothing: Dict[int, Tuple[int, int]] = {}
    for s in range(n_steps):
        want = {i // fine: (i % fine, q) for i, q in r["tones"][s]} if enc else nothing
        p1 = maps[s - 1] if s else nothing
        p4 = maps[s - bar] if s >= bar else nothing
        p2 = maps[s - spb] if s >= spb else nothing
        now: Dict[int, Tuple[int, int]] = {}
        for k in range(lo, hi + 1):
            was, bar_ago, beat_ago = k in p1, k in p4, k in p2
            side = (k - 1 in now) * 2 + ((k + 1) in p1)
            chord = (k - 12 in now) * 2 + ((k - 19) in now)
            state = was * 4 + bar_ago * 2 + beat_ago
            on = coder.bit(8, [
                (80, k), (81, state, side), (82, state, min(len(now), 9)),
                (83, was, k), (84, bar_ago, was, chord), (85, state, p1[k][1] if was else 15),
            ], 1 if k in want else 0)
            if not on:
                continue
            f_want, q_want = want.get(k, (0, 0))
            f_got = 0
            if fine > 1:
                hint = p1[k][0] if was else (p4[k][0] if bar_ago else 9)
                hi_bit = coder.bit(9, [(90, hint), (91, k, hint)], f_want >> 1)
                f_got = hi_bit * 2 + coder.bit(9, [(92, hint, hi_bit), (93, k, hint, hi_bit)], f_want & 1)
            q_ref = p1[k][1] if was else (p4[k][1] if bar_ago else 4)
            q = q_ref + code_int(coder, 10, [
                (state,), (q_ref, was), (k // 6, state), (p4[k][1] - q_ref if bar_ago else _FAR,),
            ], q_want - q_ref)
            now[k] = (f_got, q)
        maps.append(now)
        tones.append([[k * fine + f, q] for k, (f, q) in now.items()])
    return {"bass": bass, "kick": kick, "lev": lev, "end": end, "tones": tones}


def _pack_beat(r: Dict[str, Any]) -> bytes:
    name = r.get("name", "").encode("utf-8")[:255]
    head = struct.pack(_HEAD, beat.VERSION, r["sr"], r["n"], round(r["bpm"] * 1e4),
                       r["spb"], r["div"], round(r["tune"] * 10), len(r["lev"]),
                       len(r["edges"]) - 1)
    wide = list(r["wide"]) + [0] * (len(r["wide"]) % 2)
    head += bytes(a | (b << 4) for a, b in zip(wide[::2], wide[1::2]))
    head += struct.pack("<iH", round(r["t0"] * 1e5), len(r["shift"]))
    head += b"".join(struct.pack("<Hb", step, ms) for step, ms in r["shift"])
    head += bytes([len(name)]) + name
    coder = Encoder()
    _code_beat(coder, r, len(r["lev"]), len(r["edges"]) - 1)
    return head + coder.finish()


def _unpack_beat(p: bytes) -> Dict[str, Any]:
    size = struct.calcsize(_HEAD)
    ver, sr, n, bpm, spb, div, tune, steps, bands = struct.unpack(_HEAD, p[:size])
    if ver != beat.VERSION:
        raise M2MFormatError(f"beat equations version {ver} is newer than this player")
    packed = p[size:size + (bands + 1) // 2]
    wide = [v for q in packed for v in (q & 15, q >> 4)][:bands]
    size += len(packed)
    t0, moves = struct.unpack("<iH", p[size:size + 6])
    size += 6
    shift = [list(struct.unpack("<Hb", p[size + 3 * i:size + 3 * i + 3])) for i in range(moves)]
    size += 3 * moves
    k = size + 1 + p[size]
    r: Dict[str, Any] = {
        "format": beat.FORMAT, "v": ver, "name": p[size + 1:k].decode("utf-8", "replace"),
        "sr": sr, "n": n, "bpm": bpm / 1e4, "t0": t0 / 1e5, "spb": spb,
        "edges": list(beat.EDGES[:bands + 1]), "div": div, "tune": tune / 10,
        "wide": wide, "shift": shift,
    }
    r.update(_code_beat(Decoder(p[k:]), r, steps, bands))
    return r


# ------------------------------------------------------------------- projects
def _deflate(obj: Any) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) + c.flush()


def _inflate(data: bytes) -> Any:
    return json.loads(zlib.decompress(data, -15).decode("utf-8"))


# ---------------------------------------------------------------- RES ledgers
# What res_synthesis._render_partial reads. The rest of a partial is the
# analyser's notes to itself and does not travel.
_NUMBERS = (
    "frequency", "amplitude", "phase", "envelope_decay", "envelope_t0",
    "start_time", "end_time", "projection_gain", "phase_ref_hz", "window_end", "seed",
)
_LISTS = ("band_centers", "band_mags", "band_edges", "lpc_coeffs")
_MODELS = ("constant", "damped", "glide", "filtered_noise", "lpc_noise", "damped_cosine")
_LZMA = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


class _Columns:
    """Numbers kept exactly, stored by kind instead of by equation.

    The engine rounds what it writes to a few decimals, so a column is whole
    numbers once scaled, and dividing back returns the very same floats. That
    matters twice: the render is identical, and the exact mode depends on it.
    """

    def __init__(self) -> None:
        self.data: Dict[str, List[float]] = {}

    def put(self, name: str, values) -> None:
        self.data.setdefault(name, []).extend(values)

    def pack(self) -> Tuple[list, bytes]:
        index, blobs = [], []
        for name, values in self.data.items():
            x = np.asarray(values, dtype=np.float64)
            for digits in range(10):
                ints = np.round(x * 10.0 ** digits)
                if np.array_equal(ints / 10.0 ** digits, x) and np.all(np.abs(ints) < 2 ** 31):
                    break
            else:
                blob = lzma.compress(x.tobytes(), lzma.FORMAT_RAW, filters=_LZMA)
                index.append([name, -1, 0, len(values), len(blob)])
                blobs.append(blob)
                continue
            best = None
            for order in (0, 1, 2):
                d = ints.astype(np.int64)
                for _ in range(order):
                    d = np.diff(d, prepend=0)
                z = ((d << 1) ^ (d >> 63)).astype(np.uint64)
                raw = z.astype("<u8").view(np.uint8).reshape(-1, 8).T.tobytes()
                blob = lzma.compress(raw, lzma.FORMAT_RAW, filters=_LZMA)
                if best is None or len(blob) < len(best[1]):
                    best = (order, blob)
            index.append([name, digits, best[0], len(values), len(best[1])])
            blobs.append(best[1])
        return index, b"".join(blobs)

    @classmethod
    def unpack(cls, index: list, data: bytes) -> "_Columns":
        out, at = cls(), 0
        for name, digits, order, count, size in index:
            raw = lzma.decompress(data[at:at + size], lzma.FORMAT_RAW, filters=_LZMA)
            at += size
            if digits < 0:
                x = np.frombuffer(raw, dtype=np.float64)
            else:
                z = np.frombuffer(raw, dtype=np.uint8).reshape(8, count).T.copy().view("<u8").ravel()
                d = (z >> np.uint64(1)).astype(np.int64) ^ -(z & np.uint64(1)).astype(np.int64)
                for _ in range(order):
                    d = np.cumsum(d)
                x = d / 10.0 ** digits
            out.data[name] = iter(x.tolist())
        return out

    def take(self, name: str, count: int) -> List[float]:
        it = self.data[name]
        return [next(it) for _ in range(count)]


def _pack_sections(cols: _Columns, sections: List[Dict[str, Any]], sr: int) -> list:
    out = []
    for sec in sections:
        shape = []
        for p in sec["partials"]:
            has = [k for k in _NUMBERS if p.get(k) is not None]
            for k in has:
                cols.put(k, [float(p[k])])
            lists = {k: len(p[k]) for k in _LISTS if p.get(k)}
            for k in lists:
                cols.put(k, p[k])
            traj = p.get("trajectory")
            if traj:
                for k in ("t", "f_hz", "a"):
                    if k in traj:
                        cols.put("traj." + k, traj[k])
            bands = p.get("band_traj")
            if bands:
                cols.put("bands.t", bands["t"])
                for row in bands["a"]:
                    cols.put("bands.a", row)
            shape.append([
                _MODELS.index(p["model"]), sum(1 << _NUMBERS.index(k) for k in has),
                int(bool(p.get("unit_step"))), lists,
                [len(traj["t"]), int("f_hz" in traj)] if traj else 0,
                [len(bands["t"]), len(bands["a"])] if bands else 0,
            ])
        a = int(sec.get("start_sample", round(float(sec["start"]) * sr)))
        out.append([a, int(sec.get("end_sample", round(float(sec["end"]) * sr))),
                    int(sec.get("lag_samples", 0)), float(sec["start"]), shape])
    return out


def _unpack_sections(cols: _Columns, sections: list, sr: int) -> List[Dict[str, Any]]:
    out = []
    for a, b, lag, start, shape in sections:
        partials = []
        for model, has, step, lists, traj, bands in shape:
            p: Dict[str, Any] = {"model": _MODELS[model]}
            for i, k in enumerate(_NUMBERS):
                if has >> i & 1:
                    p[k] = cols.take(k, 1)[0]
            if "seed" in p:
                p["seed"] = int(p["seed"])
            if step:
                p["unit_step"] = True
            for k, count in lists.items():
                p[k] = cols.take(k, count)
            if traj:
                p["trajectory"] = {k: cols.take("traj." + k, traj[0])
                                   for k in (("t", "f_hz", "a") if traj[1] else ("t", "a"))}
            if bands:
                p["band_traj"] = {"t": cols.take("bands.t", bands[0]),
                                  "a": [cols.take("bands.a", bands[0]) for _ in range(bands[1])]}
            partials.append(p)
        out.append({"start": start, "end": b / sr, "start_sample": a, "end_sample": b,
                    "lag_samples": lag, "partial_count": len(partials), "partials": partials})
    return out


def _pack_ledger(ledger: Dict[str, Any]) -> bytes:
    sr = int(ledger["sample_rate"])
    cols = _Columns()
    head: Dict[str, Any] = {
        "sr": sr, "n": int(ledger["n_samples"]),
        "parity": (ledger.get("energy_parity") or {}).get("gains") or []
        if (ledger.get("energy_parity") or {}).get("applied") else [],
        "render": ledger.get("render") or {},
    }
    stems = ledger.get("stems")
    if isinstance(stems, dict) and stems:
        head["stems"] = [
            [name, stem.get("stft_half_window_s"), _pack_sections(cols, stem.get("sections") or [], sr)]
            for name, stem in stems.items()
        ]
    else:
        head["hw"] = float(ledger.get("stft_half_window_s", 0.0))
        head["sections"] = _pack_sections(cols, ledger["sections"], sr)
    head["columns"], blob = cols.pack()
    top = lzma.compress(json.dumps(head, separators=(",", ":")).encode("utf-8"), lzma.FORMAT_RAW, filters=_LZMA)
    return struct.pack("<I", len(top)) + top + blob


def _unpack_ledger(p: bytes) -> Dict[str, Any]:
    size = struct.unpack("<I", p[:4])[0]
    head = json.loads(lzma.decompress(p[4:4 + size], lzma.FORMAT_RAW, filters=_LZMA))
    cols = _Columns.unpack(head["columns"], p[4 + size:])
    sr = head["sr"]
    out: Dict[str, Any] = {
        "sample_rate": sr, "n_samples": head["n"], "duration": round(head["n"] / sr, 3),
        "render": head["render"],
        "energy_parity": {"applied": bool(head["parity"]), "gains": head["parity"]},
    }
    if "stems" in head:
        out["schema"] = "res/2.0-multitrack"
        out["stems"] = {
            name: {**({} if hw is None else {"stft_half_window_s": hw}),
                   "sections": _unpack_sections(cols, sections, sr)}
            for name, hw, sections in head["stems"]
        }
    else:
        out["schema"] = "res/1.1"
        out["stft_half_window_s"] = head["hw"]
        out["sections"] = _unpack_sections(cols, head["sections"], sr)
    return out


# ----------------------------------------------------------------- public API
def pack(obj: Dict[str, Any], exact: Optional[np.ndarray] = None) -> bytes:
    """Any model this project makes, as ``.m2m`` bytes.

    ``exact`` is the original at the ledger's sample rate; with it a RES
    ledger is packed together with its residual, and the receiver gets the
    original's own samples back.
    """
    fmt = obj.get("format")
    if fmt == beat.FORMAT:
        return _wrap(b"B", _pack_beat(obj))
    if fmt == wave.FORMAT:
        return _wrap(b"W", obj["payload"])
    if fmt == "m2m-score":
        z = zlib.compressobj(9, zlib.DEFLATED, -15)
        return _wrap(b"T", b"\x01" + z.compress(obj["text"].encode("utf-8")) + z.flush())
    if fmt == "math-daw-project":
        return _wrap(b"P", _deflate(obj))
    if str(obj.get("schema", "")).startswith("res/"):
        body = _pack_ledger(obj)
        if exact is None:
            return _wrap(b"R", body)
        from src.exact_codec import encode_exact_residual
        from src.res_loop import render_shipped

        # The residual is taken against what the receiver will render.
        r = encode_exact_residual(exact, render_shipped(_unpack_ledger(body)), int(obj["sample_rate"]))
        if not r["lossless"]:
            raise ValueError("the original is not PCM audio, so it cannot be stored exactly")
        return _wrap(b"X", struct.pack("<IBI", len(body), r["pcm_bits"], r["crc32"]) + body + r["flac_bytes"])
    raise ValueError(f"nothing here knows how to pack {fmt or obj.get('schema')!r}")


def _unpack_exact(p: bytes) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    size, bits, crc = struct.unpack("<IBI", p[:9])
    return _unpack_ledger(p[9:9 + size]), {
        "mode": "pcm", "pcm_bits": bits, "crc32": crc, "flac_bytes": p[9 + size:]}


def unpack(data: bytes) -> Dict[str, Any]:
    """The model inside an ``.m2m`` file, ready for its renderer."""
    kind, payload = _open(data)
    if kind == b"B":
        return _unpack_beat(payload)
    if kind == b"W":
        try:
            head = wave.read_head(payload)
        except (ValueError, UnicodeDecodeError) as exc:
            raise M2MFormatError(str(exc)) from None
        head.pop("_body")
        head.pop("_high")
        return {**head, "payload": payload}
    if kind == b"T":
        if payload[:1] != b"\x01":
            raise M2MFormatError("this file was made by a newer version")
        text = zlib.decompress(payload[1:], -15).decode("utf-8")
        return {"format": "m2m-score", "text": text}
    if kind == b"P":
        return _inflate(payload)
    if kind == b"R":
        return _unpack_ledger(payload)
    if kind == b"X":
        return _unpack_exact(payload)[0]
    raise M2MFormatError(f"unknown .m2m kind {kind!r}")


def render_file(data: bytes) -> Tuple[np.ndarray, int]:
    """The whole receiver: ``.m2m`` bytes in, ``(audio, sample rate)`` out."""
    kind, payload = _open(data)
    if kind == b"B":
        r = _unpack_beat(payload)
        return beat.render(r), int(r["sr"])
    if kind == b"W":
        return wave.decode(payload)[0].astype(np.float64), wave.SR
    if kind == b"T":
        y, sr = score_text.render(unpack(data)["text"])
        return y.astype(np.float64), sr
    if kind == b"P":
        from src.math_track_engine import Project, render

        project = Project.from_dict(_inflate(payload))
        return render(project)[0], int(project.sr)
    from src.res_loop import render_shipped

    if kind == b"X":
        from src.exact_codec import exact_reconstruct

        ledger, residual = _unpack_exact(payload)
        return exact_reconstruct(render_shipped(ledger), residual), int(ledger["sample_rate"])
    ledger = unpack(data)
    return render_shipped(ledger), int(ledger["sample_rate"])


__all__ = ["pack", "unpack", "render_file", "M2MFormatError"]
