"""The whole trip: a song on disk, its .m2m file, and what a receiver hears."""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.beat_song import load_song, player_page, song_to_beat, write_song
from src.m2m_file import render_file
from tests.test_beat_equation import BEAT, SR, START, make_song

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def trip(tmp_path_factory):
    out = tmp_path_factory.mktemp("trip")
    y = make_song(START + np.arange(17) * BEAT, quiet=4)
    sf.write(str(out / "my song.wav"), np.stack([y, y], 1), SR, subtype="PCM_16")
    audio, sr = load_song(out / "my song.wav")
    done = song_to_beat(audio, sr, name="my song")
    return out, done, write_song(done, out / "made", "my song")


def test_every_promised_file_is_written(trip) -> None:
    _, done, paths = trip
    assert Path(paths["m2m"]).read_bytes() == done["data"]
    assert json.loads(Path(paths["report"]).read_text(encoding="utf-8"))["bytes"] == len(done["data"])
    assert "BPM" in Path(paths["text"]).read_text(encoding="utf-8")


def test_the_page_carries_the_song_inside(trip) -> None:
    """One file, no network: every byte of the song is in the page."""
    _, done, paths = trip
    html = Path(paths["page"]).read_text(encoding="utf-8")
    inside = re.search(r'<script id="embedded" type="text/plain">([^<]*)</script>', html).group(1)
    assert base64.b64decode(inside) == done["data"]
    assert not re.search(r'(?:src|href)="(?!#)[^"]+"', html), "the page must not need other files"
    assert player_page(done["data"]) == html


def test_one_page_can_carry_several_songs(trip) -> None:
    """The page to put on the web: every song on its shelf, still one file."""
    from tools.build_beat_page import album_page

    _, done, paths = trip
    waves = song_to_beat(*load_song(trip[0] / "my song.wav"), name="my song", quality="good")
    better = write_song(waves, trip[0] / "waves", "my song.good")
    html = album_page([paths["m2m"], better["m2m"]])
    shelf = json.loads(re.search(r'<script id="album-data" type="application/json">(.*?)</script>', html).group(1))
    assert [s["title"] for s in shelf] == ["my song"], "one song, two qualities"
    grades = shelf[0]["grades"]
    assert list(grades) == ["good", "normal"]
    assert base64.b64decode(grades["normal"]["m2m"]) == done["data"]
    assert base64.b64decode(grades["good"]["m2m"]) == waves["data"]
    assert grades["normal"]["report"]["hits_kept_pct"] == done["report"]["hits_kept_pct"]
    assert not re.search(r'(?:src|href)="(?!#)[^"]+"', html), "the page must not need other files"
    folder = trip[0] / "songs"
    folder.mkdir()
    html = album_page([paths["m2m"], better["m2m"]], folder)
    assert '"url":"songs/my-song-good.m2m"' in html and (folder / "my-song-good.m2m").read_bytes() == waves["data"]


def test_a_song_s_name_cannot_break_the_page(trip, tmp_path) -> None:
    from src.m2m_file import pack
    from tools.build_beat_page import album_page

    song = tmp_path / "x.m2m"
    song.write_bytes(pack({**trip[1]["recipe"], "name": "</script><b>"}))
    html = album_page([song])
    assert "</script><b>" not in html and "\\u003c/script>\\u003cb>" in html


def test_an_installed_copy_without_the_player_still_works(trip, tmp_path, monkeypatch) -> None:
    import src.beat_song as mod

    monkeypatch.setattr(mod, "PLAYER", tmp_path / "missing.html")
    paths = write_song(trip[1], tmp_path, "song")
    assert "page" not in paths and Path(paths["m2m"]).is_file()


def test_unpack_rebuilds_the_sound_from_the_file_alone(trip) -> None:
    out, _, paths = trip
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "unpack", "-i", paths["m2m"], "-o", str(out / "back.wav")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr
    assert (out / "back.wav").read_bytes() == Path(paths["wav"]).read_bytes()


def test_a_part_of_a_song_can_be_asked_for(trip) -> None:
    out, _, _ = trip
    whole, _ = load_song(out / "my song.wav")
    part, _ = load_song(out / "my song.wav", start=1.0, duration=2.0)
    assert np.array_equal(part, whole[SR: 3 * SR])


def test_the_report_describes_the_file_not_the_encoder(trip) -> None:
    _, done, _ = trip
    audio, _ = render_file(done["data"])
    assert np.array_equal(audio, done["audio"])
    assert done["report"]["hits_kept_pct"] >= 90.0


def test_a_missing_or_soundless_file_is_named(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing.mp3"):
        load_song(tmp_path / "nothing.mp3")
    (tmp_path / "notes.txt").write_text("not a song")
    with pytest.raises(ValueError, match="notes.txt"):
        load_song(tmp_path / "notes.txt")


def test_recreate_song_follows_the_song_it_is_given(tmp_path) -> None:
    """It used to render one fixed composition for every input."""
    from src.song_recreation import recreate_and_evaluate_song

    beat = 60.0 / 100.0
    beats = 0.2 + np.arange(13) * beat
    sf.write(str(tmp_path / "slow.wav"), make_song(beats, quiet=2), SR)
    r = recreate_and_evaluate_song(tmp_path / "slow.wav", tmp_path / "out", duration=7.0)
    assert r["bpm"] == 100.0
    assert r["report"]["hits_kept_pct"] >= 90.0
    for key in ("m2m", "page", "recreated_wav", "comparison_plot"):
        assert Path(r[key]).is_file(), key
