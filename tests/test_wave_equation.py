"""Any sound as a sum of cosine waves: exact when all are kept, clean when few are."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import wave_equation as wave
from src.beat_song import song_notes, song_to_beat
from src.m2m_file import M2MFormatError, pack, render_file, unpack

ROOT, SR, NODE = Path(__file__).resolve().parents[1], wave.SR, shutil.which("node")
T = np.arange(int(1.5 * SR)) / SR


def wide() -> np.ndarray:
    rng = np.random.default_rng(3)
    left = np.sin(2 * np.pi * 330 * T) * np.exp(-3 * (T % 0.5)) + 0.05 * rng.standard_normal(T.size)
    right = np.sin(2 * np.pi * 554 * T) * 0.6 * (T > 0.7) + 0.3 * rng.standard_normal(T.size) * np.exp(-60 * (T % 0.25))
    return 0.8 * np.stack([left, right], 1)


def test_all_the_waves_together_are_the_recording() -> None:
    sizes = [4096, 2048, 128, 128, 256, 512, 1024, 4096]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    y = np.random.default_rng(0).standard_normal((bounds[-1], 2))
    x = wave.forward(y, bounds)
    assert np.max(np.abs(wave.inverse(x, bounds) - y)) < 1e-12
    assert np.sum(x ** 2) == pytest.approx(np.sum(y ** 2), rel=1e-12)


def test_one_number_is_one_cosine_wave() -> None:
    """The equation in the docstring, checked against what is played."""
    bounds, n, k = np.array([0, 2048, 4096, 6144]), 2048, 37
    x = np.zeros((6144, 1))
    x[2048 + k] = 1.0
    t = (np.arange(n) + 0.5) / SR
    f = (k + 0.5) * SR / (2 * n)
    got = wave.inverse(x, bounds)[2048:4096, 0]
    assert np.max(np.abs(got - np.sqrt(2 / n) * np.cos(2 * np.pi * f * t) * _window(n))) < 1e-12


def _window(n: int) -> np.ndarray:
    """Between two blocks of the same length ``n`` the slopes are ``n`` long."""
    slope = np.sin(np.pi / 2 * np.sin(np.pi / 2 * (np.arange(n) + 0.5) / n) ** 2)[n // 2:]
    return np.concatenate([slope, slope[::-1]])


SOUNDS = {
    "silence": np.zeros((30000, 2)), "nothing": np.zeros((0, 2)), "one sample": np.full((1, 1), 0.5),
    "mono": 0.9 * np.sin(2 * np.pi * (200 * T + 300 * T * T)), "wide": wide(),
    "loud": np.clip(np.random.default_rng(1).standard_normal((40000, 2)), -1, 1),
    "click": np.eye(1, 40000, 20000)[0], "not a number": np.where(np.arange(9000) == 50, np.nan, 0.1),
}


@pytest.mark.parametrize("name", SOUNDS)
@pytest.mark.parametrize("quality", ["small", "best", "studio"])
def test_a_receiver_hears_what_the_writer_heard(name: str, quality: str) -> None:
    payload, heard, _ = wave.encode(SOUNDS[name], quality, {"name": name})
    data = pack({"format": wave.FORMAT, "payload": payload})
    assert unpack(data)["name"] == name
    sound, sr = render_file(data)
    assert sr == SR and sound.shape[0] == len(SOUNDS[name]) and np.array_equal(sound, heard)
    assert sound.size == 0 or np.max(np.abs(sound)) <= (1.0 if quality == "studio" else wave.CEILING) + 1e-6


def test_better_quality_is_bigger_and_closer() -> None:
    y, size, off = wide(), [], []
    for q in ("small", "good", "best"):
        payload, heard, info = wave.encode(y, q)
        size.append(len(payload))
        off.append(np.mean((heard / (info["gain"] or 1) - y) ** 2))
    assert size[0] < size[1] < size[2] and off[0] > off[1] > off[2]


def test_a_clean_tick_never_becomes_noise() -> None:
    """D17: a thin 12 kHz tick came back as a burst of noise from 12 to 14 kHz."""
    tick = 0.2 * np.sin(2 * np.pi * 12000 * T) * np.exp(-30 * (T % 0.25))
    y = tick + 0.3 * np.sin(2 * np.pi * 110 * T)
    _, heard, _ = wave.encode(y, "good")
    spectrum = np.abs(np.fft.rfft(heard[:, 0])) ** 2
    f = np.fft.rfftfreq(len(heard), 1 / SR)
    near, beside = spectrum[(f > 11800) & (f < 12200)].sum(), spectrum[(f > 12500) & (f < 14500)].sum()
    assert beside < 0.01 * near, f"noise beside the tick: {10 * np.log10(beside / near):.0f} dB"


def test_noise_becomes_texture_of_the_same_loudness() -> None:
    y = 0.1 * np.random.default_rng(5).standard_normal(3 * SR)
    payload, heard, info = wave.encode(y, "small")
    assert 8 * len(payload) / 3 < 20000, "noise must not be stored wave by wave"
    f = np.fft.rfftfreq(len(y), 1 / SR)
    for lo, hi in ((7000, 10000), (10000, 15000)):
        band = (f > lo) & (f < hi)
        a, b = (np.sum(np.abs(np.fft.rfft(v)[band]) ** 2) for v in (y, heard[:, 0] / info["gain"]))
        assert abs(10 * np.log10(b / a)) < 0.7


def test_music_without_a_beat_works_too() -> None:
    rng = np.random.default_rng(7)
    y = np.zeros(4 * SR)
    for start in np.sort(rng.uniform(0, 3.5, 9)):                # free timing, overlapping notes
        t = np.arange(len(y)) / SR - start
        y += (t > 0) * 0.15 * np.exp(-2 * np.maximum(t, 0)) * np.sin(2 * np.pi * rng.uniform(150, 1500) * t)
    r = song_to_beat(np.stack([y, y], 1), SR, "free", "best")
    assert r["report"]["waveform_match_pct"] > 99.5 and "drops" not in r["recipe"]["meta"]
    assert song_notes(rng.standard_normal(9 * SR) * 0.1, SR) == {}


def test_damaged_waves_are_refused() -> None:
    data = bytearray(pack({"format": wave.FORMAT, "payload": wave.encode(wide(), "small")[0]}))
    data[200] ^= 1
    with pytest.raises(M2MFormatError, match="damaged"):
        unpack(bytes(data))
    with pytest.raises(ValueError, match="cut short"):
        wave.decode(b"\x01")


def test_the_text_names_the_waves_that_sound() -> None:
    y = 0.5 * np.sin(2 * np.pi * 440 * T)
    text = wave.equation_text(wave.encode(y, "good", {"name": "a4"})[0])
    line = text.splitlines()[12]
    strongest = float(line.split("cos(2*pi*")[1].split("*t")[0])
    assert abs(strongest - 440) < 12 and "a4" in text


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
@pytest.mark.parametrize("name", ["wide", "mono", "loud", "click", "one sample"])
def test_the_page_plays_the_same_waves(name: str, tmp_path) -> None:
    payload, heard, info = wave.encode(SOUNDS[name], "good", {"name": "caf\u00e9", "bpm": 120, "drops": [0.5]})
    song, raw = tmp_path / "s.m2m", tmp_path / "s.raw"
    song.write_bytes(pack({"format": wave.FORMAT, "payload": payload}))
    r = subprocess.run([NODE, str(ROOT / "tools" / "beat_player_core.cjs"), str(song), str(raw)],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    got, sound = json.loads(r.stdout), np.fromfile(raw).reshape(-1, 2)
    assert got["waves"] == info["waves"] and got["blocks"] == info["blocks"]
    assert got["song"]["name"] == "caf\u00e9" and got["song"]["bpm"] == 120
    assert np.max(np.abs(sound - heard)) < 5e-6                 # single precision against double


def test_no_table_entry_sits_on_a_rounding_edge() -> None:
    """Both languages build these tables with exp and log, whose last digit differs."""
    import math

    exact = [65536 / (1 + math.exp(-v / 256)) for v in range(-2048, 2048)]
    exact += [256 * math.log((i + 0.5) / (4095.5 - i)) for i in range(4096)]
    exact += [16 * math.log2(m) for m in range(1, 1024)] + [16 * 2 ** (r / 16) for r in range(-79, 129)]
    assert min(abs(abs(v % 1) - 0.5) for v in exact) > 1e-7
