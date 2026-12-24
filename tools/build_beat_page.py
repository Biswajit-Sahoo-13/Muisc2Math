"""Put the equation songs into the player page.

``site/beat.html`` works from a double-click, with no server and no other
file, so its example songs live inside it as packed ``.m2m`` data. Run this
after changing one of the projects below; tests/test_beat_player_parity.py
fails when the page is out of date.

    python tools/build_beat_page.py

Given songs made by ``m2m beat``, it writes a copy of the player with all of
them on the top shelf instead. That one file is a web page to put anywhere.

    python tools/build_beat_page.py out/beat/*.m2m -o out/beat/songs.html

With --beside the songs go into a folder next to the page, for a web server.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.m2m_file import pack, unpack  # noqa: E402
from src.math_track_engine import Project, Track, demo_sinc_drop  # noqa: E402
from src.viral_math_reels import (  # noqa: E402
    build_math_remix_project,
    build_reel_equation_project,
    build_viral_math_phonk_project,
)

PAGE = ROOT / "site" / "beat.html"
_SLOT = r'(<script id="%s" type="application/json">).*?(</script>)'


# The fraction of a huge multiple of a sine: fully determined, and it hisses.
NOISE = "2*mod(43758.5453*sin(12.9898*floor(44100*t)), 1) - 1"


def noise_song(name: str, equation: str, seconds: float = 8.0) -> Project:
    p = Project(bpm=60.0, duration=seconds, name=name)
    p.tracks.append(Track(name.lower(), equation))
    return p


def demos() -> list:
    songs = [
        ("Math remix, with the drop", "The reel's drop with every sound an equation", build_math_remix_project()),
        ("Reel equation A", "The first equation in the reel", build_reel_equation_project("A")),
        ("Reel equation B", "The one under the drop", build_reel_equation_project("B")),
        ("Reel equation C", "The three-part one", build_reel_equation_project("C")),
        ("Sinc drop", "A sinc pulse as the kick", demo_sinc_drop()),
        ("White noise", "Noise is an equation too: this one line never repeats itself", noise_song("White noise", NOISE)),
        ("Rain", "The same noise, let through in drops", noise_song(
            "Rain", f"(0.12 + 1.6*mod(43758.5453*sin(78.233*floor(70*t)), 1)**6*exp(-6*mod(70*t, 1)))*({NOISE})")),
        ("Ocean waves", "Slower noise that swells", noise_song(
            "Ocean waves", f"(0.08 + 0.92*maximum(0, sin(2*pi*t/8))**2)*({NOISE.replace('44100', '6000')})", 16.0)),
        ("Math phonk", "Ten reel equations in one song", build_viral_math_phonk_project(duration=13.714)),
    ]
    for title, _, p in songs:
        if p.name == "Untitled":
            p.name = title
    return [
        {"title": title, "note": note,
         "m2m": base64.b64encode(pack(p.to_dict())).decode("ascii")}
        for title, note, p in songs
    ]


def _fill(html: str, slot: str, songs: list) -> str:
    # "<" is escaped so that no title can end the script element it sits in
    data = json.dumps(songs, separators=(",", ":")).replace("<", "\\u003c")
    out, n = re.subn(_SLOT % slot, lambda m: m.group(1) + data + m.group(2), html, flags=re.S)
    if n != 1:
        raise SystemExit(f"site/beat.html has no {slot} slot")
    return out


def with_demos(html: str) -> str:
    return _fill(html, "demo-data", demos())


def album_page(files: list, beside: Path | None = None) -> str:
    """The player with these ``.m2m`` songs on its top shelf, first one open.

    Files of the same song in several qualities become one entry with a
    quality switch. ``beside`` is a folder for the songs, to be served next to
    the page; without it they all sit inside the page.
    The numbers come from the ``_report.json`` that ``m2m beat`` leaves beside
    each song, and only those the page shows are put in it.
    """
    shelf: dict = {}
    for f in map(Path, files):
        data = f.read_bytes()
        head = unpack(data)
        title = head.get("name") or f.stem
        grade, song = ("best" if head["format"] == "m2m-wave" else "normal"), {}
        report = f.with_name(f.stem + "_report.json")
        entry = shelf.setdefault(title, {"title": title, "grades": {}})
        if report.is_file():
            r = json.loads(report.read_text(encoding="utf-8"))
            grade = r["quality"] if head["format"] == "m2m-wave" else "normal"
            song["report"] = {k: r[k] for k in ("hits_kept_pct", "held_bass_in_tune_pct", "held_bass_cents_off",
                                                "waveform_match_pct") if k in r}
            source = r.get("source") or {}
            if source.get("start_s") == 0 and source.get("duration_s") is None:   # not a cut of a longer file
                entry["source"] = source["bytes"]
        if beside:
            name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "song"
            (beside / f"{name}-{grade}.m2m").write_bytes(data)
            song["url"] = f"{beside.name}/{name}-{grade}.m2m"
        else:
            song["m2m"] = base64.b64encode(data).decode("ascii")
        entry["grades"][grade] = song
    for entry in shelf.values():
        entry["grades"] = {k: entry["grades"][k] for k in ("best", "good", "small", "normal") if k in entry["grades"]}
    return _fill(PAGE.read_text(encoding="utf-8"), "album-data", list(shelf.values()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Put songs into the beat-equation player page.")
    ap.add_argument("songs", nargs="*", help=".m2m files for a page of their own (default: refresh the examples)")
    ap.add_argument("--beside", action="store_true", help="keep the songs in a folder next to the page, not inside it")
    ap.add_argument("-o", "--output", type=Path, default=ROOT / "out" / "beat" / "songs.html")
    args = ap.parse_args()
    if args.songs:
        files = [f for a in args.songs for f in (sorted(glob.glob(a)) or [a])]   # PowerShell does not expand *
        args.output.parent.mkdir(parents=True, exist_ok=True)
        folder = args.output.parent / "songs" if args.beside else None
        if folder:
            folder.mkdir(exist_ok=True)
        args.output.write_text(album_page(files, folder), encoding="utf-8", newline="\n")
        print(f"{args.output}: {len(files)} songs, page is {args.output.stat().st_size:,} bytes")
        return
    html = PAGE.read_text(encoding="utf-8")
    new = with_demos(html)
    PAGE.write_text(new, encoding="utf-8", newline="\n")
    print(f"{PAGE.relative_to(ROOT)}: {len(demos())} songs, page is {len(new.encode('utf-8')):,} bytes"
          + ("" if new != html else " (already up to date)"))


if __name__ == "__main__":
    main()
