"""D15: 16-step patterns play sixteenth notes, and every kick is the same kick.

Measured before the fix: the engine advanced one pattern step per BEAT, so
the "four on the floor" kick of the phonk suite hit every 1.71 s at 140 BPM
instead of every 0.43 s - four times too slow - and the Metre recreation
hit every 2.03 s instead of 0.51 s. The kick's pitch sweep was also written
as ``sin(2*pi*(50 + 80*exp(-25*u))*t)`` with ABSOLUTE time ``t``: the sweep's
instantaneous frequency then grows with ``t``, so no two kicks matched.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.math_track_engine import Project, Track, render
from src.song_recreation import build_recreated_project_for_metre_lost
from src.viral_math_reels import build_viral_math_phonk_project

SR = 22050
BUILDERS = [build_viral_math_phonk_project, build_recreated_project_for_metre_lost]


def test_default_grid_is_still_one_step_per_beat() -> None:
    p = Project(bpm=120.0, duration=2.0, sr=SR)
    p.add("a", "g*u", pattern=[60, None, 62, None])
    _, tracks = render(p)
    assert [round(h[0], 3) for h in p.hits(p.tracks[0])] == [0.0, 1.0]
    assert float(np.max(tracks[0][1][int(0.6 * SR): int(0.9 * SR)])) == 0.0  # rest = silence


def test_sixteenth_grid_puts_hits_on_sixteenths() -> None:
    p = Project(bpm=120.0, duration=1.0, sr=SR)
    p.tracks.append(Track("a", "exp(-8*u)", [60, None, None, 62], steps_per_beat=4))
    assert [round(h[0], 4) for h in p.hits(p.tracks[0])] == [0.0, 0.375, 0.5, 0.875]
    _, tracks = render(p)
    y = tracks[0][1]
    jumps = np.flatnonzero(np.diff(y) > 0.3) + 1
    assert np.allclose(jumps / SR, [0.375, 0.5, 0.875], atol=2 / SR)


def test_a_hit_rings_until_the_next_hit() -> None:
    """On a sub-beat grid an empty step means "no new hit", not "cut the
    sound": u keeps counting beats since the last hit."""
    p = Project(bpm=60.0, duration=1.0, sr=SR)
    p.tracks.append(Track("a", "u", [60, None, None, None], steps_per_beat=4))
    _, tracks = render(p)
    assert np.allclose(tracks[0][1], np.arange(SR) / SR, atol=1e-9)


@pytest.mark.parametrize("build", BUILDERS)
def test_four_on_the_floor_is_one_kick_per_beat(build) -> None:
    p = build(duration=8.0, sr=SR)
    times = np.array([h[0] for h in p.hits(p.tracks[0])])
    assert np.allclose(np.diff(times), 60.0 / p.bpm, atol=1e-6)


@pytest.mark.parametrize("build", BUILDERS)
def test_every_kick_is_the_same_kick(build) -> None:
    p = build(duration=8.0, sr=SR)
    _, tracks = render(p)
    y, beat = tracks[0][1], 60.0 / p.bpm
    n = int(0.9 * beat * SR)
    first = y[:n]
    for k in (3, 9, 13):
        i = int(np.ceil(k * beat * SR))
        assert np.corrcoef(first, y[i: i + n])[0, 1] > 0.99, f"kick {k} differs"


def test_grid_survives_saving_and_loading() -> None:
    p = build_viral_math_phonk_project(duration=2.0, sr=SR)
    q = Project.from_dict(p.to_dict())
    assert [t.steps_per_beat for t in q.tracks] == [t.steps_per_beat for t in p.tracks]
    assert np.array_equal(render(p)[0], render(q)[0])
