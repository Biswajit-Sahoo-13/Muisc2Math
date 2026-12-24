"""The browser player and the Python renderer are the same instrument.

``site/beat.html`` carries its own decoder and synthesizer. These tests run
that code in Node and compare it with ``src/`` number by number and sample by
sample, the way tests/test_res_replica.py holds the analyser and the renderer
together.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import beat_equation as beat
from src.m2m_file import pack, unpack
from src.math_track_engine import Project, Track, render
from src.viral_math_reels import build_math_remix_project, build_reel_equation_project
from tests.test_beat_equation import SR, START, BEAT, make_song

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def play(data: bytes, tmp_path: Path):
    """``(what it decoded, stereo samples)`` from the page's own code."""
    song, raw = tmp_path / "song.m2m", tmp_path / "out.raw"
    song.write_bytes(data)
    r = subprocess.run([NODE, str(ROOT / "tools" / "beat_player_core.cjs"), str(song), str(raw)],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout), np.fromfile(raw).reshape(-1, 2)


@needs_node
def test_a_song_decodes_and_sounds_the_same(tmp_path) -> None:
    beats = START + np.arange(29) * BEAT
    beats[20:] += 0.031                                     # exercises grid shifts too
    y = make_song(beats, quiet=10)
    rng = np.random.default_rng(1)
    r = beat.analyze(np.stack([y, y + 0.02 * rng.standard_normal(y.size)], 1), SR, "caf\u00e9 \u2013 test")
    assert r["shift"] and any(r["wide"])
    # Played twice over, so that it drops twice. Packing settles what a silent
    # segment leaves open: its pitch is whatever sounded last.
    r = unpack(pack({**r, "n": 2 * r["n"], **{k: r[k] * 2 for k in ("bass", "kick", "lev", "end", "tones")}}))
    got, sound = play(pack(r), tmp_path)
    for key in ("name", "sr", "n", "bpm", "t0", "spb", "div", "tune", "shift", "edges",
                "wide", "bass", "kick", "lev", "end", "tones"):
        assert got["song"][key] == r[key], key
    assert len(got["drops"]) == 2 and got["drops"] == pytest.approx(beat.find_drops(r))
    assert np.max(np.abs(sound - beat.render(r))) < 1e-7


@needs_node
@pytest.mark.parametrize("which", ["A", "B", "C"])
def test_the_reel_s_equations_sound_the_same(which: str, tmp_path) -> None:
    p = build_reel_equation_project(which)
    p.duration = 1.5
    _, sound = play(pack(p.to_dict()), tmp_path)
    assert np.max(np.abs(sound[:, 0] - render(p)[0])) < 1e-9


@needs_node
def test_every_operator_means_the_same_in_the_page(tmp_path) -> None:
    """Python's precedence, floor division, modulo signs and branches."""
    for eq in ("-2**2*u + 7//2 - (-7)//2 + (-7)%3 + 2**-1",
               "sinc(3*(u-0.5)) + clip(4*u-2,-1,1) + sign(u-0.5)*abs(sin(ph))",
               "(u if u<0.25 else 1-u) + (0.1 if (u>0.5 and not u>0.75) or s==1 else 0)",
               "tanh(2*sin(2*pi*n*t)) * g * (0.2 < u <= 0.8) + mod(-t,0.3) + 1e-1*floor(3.7*u)"):
        p = Project(bpm=120.0, duration=1.2, sr=8000)
        p.tracks.append(Track("t", eq, [45, None, 57]))
        p.tracks.append(Track("fine", "0.2*exp(-4*u)*sin(ph)", [60, None, 64, None, None, 67], steps_per_beat=4))
        _, sound = play(pack(p.to_dict()), tmp_path)
        assert np.max(np.abs(sound[:, 0] - render(p)[0])) < 1e-9, eq


@needs_node
def test_noise_is_the_only_thing_that_differs(tmp_path) -> None:
    """The page draws its own white noise for hand-written songs."""
    p = build_math_remix_project()
    p.duration = 6.0
    _, sound = play(pack(p.to_dict()), tmp_path)
    assert np.corrcoef(sound[:, 0], render(p)[0])[0, 1] > 0.98


@needs_node
@pytest.mark.parametrize("attack", [
    "alert(1)", "constructor.constructor('return 1')()", "t;globalThis.x=1", "`${1}`",
    "t=>t", "[].at(0)", "__proto__", "toString()", "u if u", "sin(",
])
def test_a_shared_file_cannot_run_code(attack: str, tmp_path) -> None:
    """A song file may come from anyone: only maths gets through."""
    p = Project(bpm=120.0, duration=0.2, sr=8000)
    p.tracks.append(Track("t", attack))
    with pytest.raises(RuntimeError, match="cannot be read"):
        play(pack(p.to_dict()), tmp_path)


def test_the_example_songs_in_the_page_are_current() -> None:
    from tools.build_beat_page import PAGE, with_demos

    html = PAGE.read_text(encoding="utf-8")
    assert with_demos(html) == html, "run: python tools/build_beat_page.py"
