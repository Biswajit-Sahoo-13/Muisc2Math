"""The sound behind a YouTube link, fetched in the background on this computer.

yt-dlp does the work. It is a separate program: this project neither contains nor
installs it, and without it the route says so. It runs only for the person at this
computer, never on a public server. YouTube's terms allow a copy with permission,
such as of your own or of Creative Commons videos; keeping to that is up to the user.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

MOST_MB = 60                                 # about an hour of sound
_HOSTS = {"youtube.com", "youtube-nocookie.com"}
_QUIET: Dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}   # no black window flashes up
_KINDS = {".webm": "audio/webm", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".opus": "audio/ogg", ".ogg": "audio/ogg", ".mp3": "audio/mpeg"}


def video_id(link: str) -> str:
    """The eleven characters that name a video. Anything else is refused: nothing a page
    sends ever reaches the command line but these."""
    link = link.strip()
    url = urlparse(link if "://" in link else f"https://{link}")
    host = re.sub(r"^(www|m|music)\.", "", (url.hostname or "").lower())
    found = ""
    if url.scheme in ("http", "https"):
        if host == "youtu.be":
            found = url.path[1:]
        elif host in _HOSTS:
            short = re.match(r"^/(?:shorts|live|embed)/([^/]+)", url.path)
            found = parse_qs(url.query).get("v", [""])[0] or (short.group(1) if short else "")
    if not re.fullmatch(r"[\w-]{11}", found, re.ASCII):
        raise ValueError("this is not a link to a YouTube video")
    return found


def reader() -> Optional[str]:
    """The yt-dlp command, or ``None`` when it is not installed."""
    return shutil.which("yt-dlp")


def _plain(path: Path) -> str:
    """A path as yt-dlp wants it, where % begins a field."""
    return str(path).replace("%", "%%")


def command(program: str, video: str, folder: Path) -> List[str]:
    line = [program, "--ignore-config", "--no-playlist", "--no-progress", "--no-part", "--no-mtime", "--force-overwrites",
            "--max-filesize", f"{MOST_MB}M", "--match-filter", "!is_live", "-f", "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio",
            "--print-to-file", "after_move:title", _plain(folder / "title.txt"), "-o", _plain(folder / "song") + ".%(ext)s"]
    node = shutil.which("node")
    if node and "--js-runtimes" in _help(program):                          # five times faster with it
        line += ["--js-runtimes", f"node:{node}"]
    return [*line, "--", f"https://www.youtube.com/watch?v={video}"]


_HELP: Dict[str, str] = {}


def _help(program: str) -> str:
    if program not in _HELP:
        try:
            _HELP[program] = subprocess.run([program, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, **_QUIET).stdout
        except (OSError, subprocess.SubprocessError):
            _HELP[program] = ""
    return _HELP[program]


# a second try changes nothing about these
_FINAL = re.compile(r"unavailable|(?<!format is )not available|private|removed|terminated|sign in|members|copyright|country|is live|too long", re.I)


def fetch(link: str, timeout: float = 240.0) -> Tuple[bytes, str, str]:
    """``(the sound file, its media type, the video's title)``."""
    video, program = video_id(link), reader()
    if not program:
        raise RuntimeError("yt-dlp is not installed on this computer")
    try:
        return _once(program, video, timeout)
    except RuntimeError as error:                                           # YouTube turns a request away now and then, and takes the next
        if _FINAL.search(str(error)):
            raise
        return _once(program, video, timeout)


def _once(program: str, video: str, timeout: float) -> Tuple[bytes, str, str]:
    with tempfile.TemporaryDirectory(prefix="m2m-link-") as folder:
        try:
            run = subprocess.run(command(program, video, Path(folder)), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **_QUIET)
        except subprocess.TimeoutExpired:
            raise RuntimeError("YouTube took too long to answer; try again") from None
        files = [p for p in Path(folder).glob("song.*") if p.is_file() and p.stat().st_size > 0]
        if not files:
            errors = [line for line in run.stderr.splitlines() if line.startswith("ERROR")]
            why = re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*)?([\w-]{11}:\s*)?", "", errors[-1]) if errors else f"the video is live, or longer than about an hour ({MOST_MB} MB)"
            raise RuntimeError(f"YouTube said: {why.split('. ')[0].strip()[:200]}")
        name = Path(folder) / "title.txt"                                    # in UTF-8 for every script; what yt-dlp prints depends on the computer
        title = (name.read_text(encoding="utf-8", errors="replace").strip() if name.exists() else "")[:120].strip() or "From YouTube"
        return files[0].read_bytes(), _KINDS.get(files[0].suffix.lower(), "application/octet-stream"), title
