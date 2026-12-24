"""Beat equations: the song's own tempo, hits, pitches and drop.

The song here is synthetic, so every answer is known before the extractor
runs: 128 BPM starting at 0.31 s, eight beats of quiet hats and a pad, then a
drop with a kick on every beat over held bass notes.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import beat_equation as beat
from src.beat_match import match_report
from src.m2m_file import M2MFormatError, pack, unpack

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM
START = 0.31
QUIET = 16                      # beats before the drop
BASS = [55.0, 55.0, 43.65, 49.0]    # one held note per bar: A1, A1, F1, G1


def _add(y: np.ndarray, t: float, x: np.ndarray) -> None:
    i = int(round(t * SR))
    m = min(x.size, y.size - i)
    if m > 0:
        y[i:i + m] += x[:m]


def make_song(beats: np.ndarray, quiet: int = QUIET) -> np.ndarray:
    rng = np.random.default_rng(5)
    y = np.zeros(int((beats[-1] + BEAT) * SR))
    d = np.arange(int(0.32 * SR)) / SR      # long enough to fade out by itself
    kick = 0.7 * np.exp(-22 * d) * np.sin(2 * np.pi * (60 * d + 4.0 * (1 - np.exp(-40 * d))))
    h = np.arange(int(0.05 * SR)) / SR
    for i, t in enumerate(beats[:-1]):
        gap = beats[i + 1] - t
        for k in (0.0, 0.5):
            _add(y, t + k * gap, 0.12 * rng.standard_normal(h.size) * np.exp(-90 * h))
        tone = np.arange(int(gap * SR)) / SR
        _add(y, t, 0.05 * np.sin(2 * np.pi * 440.0 * tone))
        if i >= quiet:
            _add(y, t, kick)
            if (i - quiet) % 4 == 0:
                length = np.arange(int(4 * gap * SR) - 400) / SR
                f = BASS[((i - quiet) // 4) % len(BASS)]
                _add(y, t, 0.3 * np.sin(2 * np.pi * f * length) * np.minimum(1.0, length * 200))
    return y


@pytest.fixture(scope="module")
def song():
    beats = START + np.arange(QUIET + 17) * BEAT
    y = make_song(beats)
    return {"y": y, "beats": beats, "recipe": beat.analyze(y, SR, "known song")}


def test_the_tempo_is_the_song_s_tempo(song) -> None:
    assert song["recipe"]["bpm"] == BPM
    assert song["recipe"]["shift"] == []


def test_every_beat_sits_on_a_grid_line(song) -> None:
    lines = beat.step_lines(song["recipe"], len(song["recipe"]["lev"]))
    off = np.min(np.abs(lines[:, None] - song["beats"][None, :-1]), axis=0)
    assert off.max() < 0.004, f"a beat is {1000 * off.max():.1f} ms from its line"


def test_the_drop_is_found_where_it_is(song) -> None:
    assert beat.find_drops(song["recipe"]) == pytest.approx([song["beats"][QUIET]], abs=0.010)


def test_a_song_that_drops_twice_has_two_drops(song) -> None:
    r = song["recipe"]
    twice = {**r, "bass": r["bass"] * 2, "kick": r["kick"] * 2}
    once, again = beat.find_drops(r)[0], len(r["lev"]) * BEAT / r["spb"]
    assert beat.find_drops(twice) == pytest.approx([once, once + again], abs=0.010)


def test_held_bass_notes_have_the_exact_pitch(song) -> None:
    """Judged late in each bar, where only the held note sounds."""
    low = beat.bass_segments(song["recipe"])
    for bar in range(4):
        t = song["beats"][QUIET + 4 * bar] + 2.62 * BEAT
        g = next(q for q in low if q["a"] <= t < q["b"])
        cents = 1200 * np.log2(0.5 * (g["f0"] + g["f1"]) / BASS[bar])
        assert abs(cents) < 20.0, f"bar {bar}: {cents:+.0f} cents"


def test_an_independent_listener_agrees(song) -> None:
    """Graded by detectors that share no code with the extractor."""
    r = match_report(song["y"], beat.render(song["recipe"]), SR)
    assert r["hits_kept_pct"] >= 95.0
    assert r["hits_true_pct"] >= 95.0
    assert r["held_bass_in_tune_pct"] >= 95.0
    assert r["bass_waveform_corr"] >= 0.95
    assert r["loudness_curve_corr"] >= 0.95
    assert r["drop_error_ms"] <= 40


def test_a_file_gives_back_exactly_the_same_song(song) -> None:
    data = pack(song["recipe"])
    assert unpack(data) == song["recipe"]
    assert np.array_equal(beat.render(unpack(data)), beat.render(song["recipe"]))
    seconds = song["y"].size / SR
    assert 8 * len(data) / seconds < 1500, "a simple loop must stay small"


def test_a_damaged_file_is_refused(song) -> None:
    data = pack(song["recipe"])
    for bad in (data[:-20], data[:40] + bytes([data[40] ^ 1]) + data[41:], b"RIFF" + data[4:], b""):
        with pytest.raises(M2MFormatError):
            unpack(bad)


def test_the_grid_follows_a_cut() -> None:
    """A video edit removes 71 ms after beat 16: the lines move with it."""
    beats = START + np.arange(33) * BEAT
    beats[16:] -= 0.071
    r = beat.analyze(make_song(beats, quiet=0), SR)
    assert r["bpm"] == BPM
    # Lines repeat every sixteenth, so a shift is only known up to one.
    step = 1000.0 * BEAT / 4
    left = (sum(ms for _, ms in r["shift"]) + 71 + step / 2) % step - step / 2
    assert r["shift"] and abs(left) <= 4
    lines = beat.step_lines(r, len(r["lev"]))
    off = np.min(np.abs(lines[:, None] - beats[None, :-1]), axis=0)
    assert np.median(off) < 0.004 and np.sort(off)[-3] < 0.012
    assert unpack(pack(r)) == r


def test_stereo_width_survives_and_the_mono_sum_does_not_change() -> None:
    rng = np.random.default_rng(2)
    n = 3 * SR
    pulse = np.exp(-12 * ((np.arange(n) / SR) % 0.5))
    mid, side = 0.05 * rng.standard_normal((2, n)) * pulse
    r = beat.analyze(np.stack([mid + 0.5 * side, mid - 0.5 * side], 1), SR)
    assert all(3 <= w <= 5 for w in r["wide"]), r["wide"]      # 0.5 is 4 units
    out = beat.render(r)
    assert out.shape == (n, 2)
    alone = beat.render({**r, "wide": [0] * len(r["wide"])})
    assert np.max(np.abs(out)) < beat.CEILING                  # so neither was turned down
    assert np.allclose(out.mean(axis=1), alone, atol=1e-9)


def test_a_loud_mix_is_turned_down_and_never_bent() -> None:
    """D16: rounding off the peaks made loud songs sound like a cheap amplifier."""
    y = 1.8 * np.sin(np.arange(4410) * 0.1)
    out = beat.master(y)
    assert np.max(np.abs(out)) <= beat.CEILING + 1e-12
    assert np.allclose(out / np.max(np.abs(out)), y / np.max(np.abs(y)), atol=1e-12)
    assert np.array_equal(beat.master(0.5 * y), 0.5 * y)


def test_quality_is_a_real_dial(song) -> None:
    y = song["y"][int(5 * SR): int(11 * SR)]
    sizes = [len(pack(beat.analyze(y, SR, bpm=BPM, voices=v, thrift=t)))
             for v, t in (beat.QUALITY[q] for q in ("tiny", "normal", "high"))]
    assert sizes[0] < sizes[1] < sizes[2]


def test_the_written_equations_name_the_beat(song) -> None:
    text = beat.equation_text(song["recipe"], start=4 * QUIET, steps=4)
    assert "128 BPM" in text and "drop at" in text
    assert "sin(2*pi*(" in text and "hiss[" in text


def test_nothing_to_measure_is_said_plainly() -> None:
    with pytest.raises(ValueError, match="silent"):
        beat.analyze(np.zeros(SR), SR)
    with pytest.raises(ValueError, match="shorter"):
        beat.analyze(np.ones(100), SR)
