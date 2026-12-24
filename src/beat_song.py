"""From a song on disk to a few kilobytes of beat equations, and back.

The one path the command line, the local server and ``recreate-song`` share:
load, measure, pack, unpack, render, and grade what a receiver will hear.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from src import beat_equation as beat
from src import wave_equation as wave
from src.beat_match import match_report
from src.m2m_file import pack, unpack

PLAYER = Path(__file__).resolve().parents[1] / "site" / "beat.html"
_SLOT = re.compile(r'(<script id="embedded" type="text/plain">)[^<]*(</script>)')


def load_song(
    path: Union[str, Path], start: float = 0.0, duration: Optional[float] = None, sr: int = beat.SR
) -> Tuple[np.ndarray, int]:
    """Stereo audio at ``sr`` from any sound or video file.

    libsndfile reads WAV, FLAC, MP3 and OGG; everything else (M4A, MP4, a
    downloaded reel) goes through ffmpeg.
    """
    import soundfile as sf

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    try:
        with sf.SoundFile(str(path)) as f:
            f.seek(min(int(start * f.samplerate), f.frames))
            count = -1 if duration is None else int(duration * f.samplerate)
            y, native = f.read(count, dtype="float64", always_2d=True), f.samplerate
    except sf.LibsndfileError:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(f"{path.name} needs ffmpeg to be read; install it or convert the file to WAV") from None
        cmd = [ffmpeg, "-v", "error", "-ss", str(start), "-i", str(path)]
        cmd += [] if duration is None else ["-t", str(duration)]
        got = subprocess.run(cmd + ["-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
        y, native = np.frombuffer(got.stdout, dtype="<f4").reshape(-1, 2).astype(np.float64), sr
        if got.returncode or y.size == 0:
            raise ValueError(f"no sound could be read from {path.name}") from None
    y = y[:, :2]
    if native != sr:
        import librosa

        y = librosa.resample(y.T, orig_sr=native, target_sr=sr).T
    return y, sr


def song_to_beat(
    y: np.ndarray, sr: int, name: str = "song", quality: str = "normal", bpm: Optional[float] = None
) -> Dict[str, Any]:
    """``{recipe, data, audio, report}`` for a song.

    ``audio`` and ``report`` come from the packed bytes, not from what the
    encoder had in memory, so they describe what a receiver gets.
    """
    if quality in wave.QUALITY:
        return song_to_waves(y, sr, name, quality, bpm)
    if quality not in beat.QUALITY:
        raise ValueError(f"unknown quality {quality!r} ({', '.join([*wave.QUALITY, *beat.QUALITY])})")
    voices, thrift = beat.QUALITY[quality]
    data = pack(beat.analyze(y, sr, name, bpm=bpm, voices=voices, thrift=thrift))
    recipe = unpack(data)
    audio = beat.render(recipe)
    report = match_report(y, audio, sr)
    report.update({
        "bytes": len(data), "seconds": round(len(y) / sr, 2),
        "bits_per_second": round(8.0 * len(data) / (len(y) / sr)),
        "bpm": recipe["bpm"], "quality": quality,
    })
    return {"recipe": recipe, "data": data, "audio": audio, "report": report}


CONFIDENT = 0.18      # below this the tempo finder is guessing (rain 0.12, solo piano 0.14, a beat 0.2 to 0.75)


def song_notes(y: np.ndarray, sr: int, bpm: Optional[float] = None) -> Dict[str, Any]:
    """Tempo and drops for the player's display. Songs without a beat get none."""
    from scipy.signal import butter, sosfiltfilt

    mono = y.mean(axis=1) if y.ndim == 2 else y
    if len(mono) < 8 * sr or float(np.max(np.abs(mono))) < 1e-4:
        return {}
    grid = beat.find_grid(mono, sr, bpm)
    if grid["confidence"] < CONFIDENT and not bpm:
        return {}
    r = {"bpm": grid["bpm"], "t0": grid["t0"] % (60.0 / grid["bpm"]), "spb": 4,
         "shift": [[int(b * 4), 1000.0 * s] for b, s in grid["moves"]]}
    steps = int((len(mono) / sr - r["t0"]) * r["bpm"] * r["spb"] / 60)
    if steps < 16 * r["spb"]:
        return {"bpm": round(float(r["bpm"]), 2)}
    low = np.cumsum(np.concatenate([[0.0], sosfiltfilt(butter(4, 150, fs=sr, output="sos"), mono) ** 2]))
    at = np.clip((beat.part_lines(beat.step_lines(r, steps), beat.BASS_SUB) * sr).astype(int), 0, len(mono))
    power = np.diff(low[at]) / np.maximum(np.diff(at), 1)
    level = np.maximum(0, np.round((10 * np.log10(power + 1e-12) - beat._REF_DB) / beat.LEVEL_DB) + 1).astype(int)
    r["bass"], r["kick"] = [[int(v), int(v)] for v in level], [[0, 0]] * len(level)
    return {"bpm": round(float(r["bpm"]), 2), "drops": [round(d, 2) for d in beat.find_drops(r)]}


def song_to_waves(y: np.ndarray, sr: int, name: str = "song", quality: str = "best",
                  bpm: Optional[float] = None) -> Dict[str, Any]:
    """The same as :func:`song_to_beat`, as cosine waves: any song, high quality."""
    if sr != wave.SR:
        raise ValueError(f"waves are written at {wave.SR} Hz, not {sr}")
    payload, audio, info = wave.encode(y, quality, {"name": name, **song_notes(y, sr, bpm)})
    data = pack({"format": wave.FORMAT, "payload": payload})
    ref = y if y.ndim == 2 else y[:, None]
    out = audio if audio.shape[1] == ref.shape[1] else np.repeat(audio, ref.shape[1], axis=1)
    both, power = float(np.sum(ref * out)), float(np.sum(ref ** 2)) * float(np.sum(out.astype(np.float64) ** 2))
    seconds = max(len(y) / sr, 1e-9)
    return {"recipe": unpack(data), "data": data, "audio": audio, "report": {
        "bytes": len(data), "seconds": round(seconds, 2), "bits_per_second": round(8 * len(data) / seconds),
        "waves": info["waves"], "waveform_match_pct": round(100 * both * both / power, 1) if power > 0 else 100.0,
        "volume": round(info["gain"], 3), "quality": quality}}


def player_page(data: bytes) -> str:
    """The player with a song inside: one file that plays with a double-click."""
    html = PLAYER.read_text(encoding="utf-8")
    text = base64.b64encode(data).decode("ascii")
    out, n = _SLOT.subn(lambda m: m.group(1) + text + m.group(2), html)
    if n != 1:
        raise RuntimeError("site/beat.html has no slot for a song")
    return out


def write_song(result: Dict[str, Any], out_dir: Union[str, Path], stem: str) -> Dict[str, str]:
    """Write the song next to its player, its equations and its report.

    There is no ``page`` when the player itself is missing, which is the case
    in an installed wheel: only a checkout has ``site/``.
    """
    import soundfile as sf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "m2m": out / f"{stem}.m2m", "page": out / f"{stem}.html", "wav": out / f"{stem}_equations.wav",
        "text": out / f"{stem}_equations.txt", "report": out / f"{stem}_report.json",
    }
    paths["m2m"].write_bytes(result["data"])
    if PLAYER.is_file():
        paths["page"].write_text(player_page(result["data"]), encoding="utf-8", newline="\n")
    else:
        del paths["page"]
    sf.write(str(paths["wav"]), result["audio"], int(result["recipe"]["sr"]), subtype="PCM_24")
    recipe = result["recipe"]
    text = wave.equation_text(recipe["payload"]) if recipe["format"] == wave.FORMAT else beat.equation_text(recipe)
    paths["text"].write_text(text, encoding="utf-8", newline="\n")
    paths["report"].write_text(json.dumps(result["report"], indent=2), encoding="utf-8", newline="\n")
    return {k: str(v) for k, v in paths.items()}


__all__ = ["load_song", "song_to_beat", "song_to_waves", "song_notes", "player_page", "write_song"]
