"""Local HTTP front door for the RES engine — what the browser extension
(``extension/``) talks to.

The client POSTs a mono 22.05 kHz WAV (the extension encodes it in the
browser: decode → OfflineAudioContext resample → PCM16), the engine
recreates the audio as editable equations, and the JSON response carries
the metrics, the four-pillar fidelity and the full equation-sheet text so
the client can offer the ``.txt`` download without any file server.

Deliberately stdlib-only (no FastAPI/Flask dependency): the surface is two
endpoints.

- ``GET /api/health`` - liveness probe the popup pings on open.
- ``GET /api/presets`` - the preset registry (src/res_presets.py), so
  clients render engine presets as data instead of keeping local copies.
- ``GET /beat`` - the beat-equation player (``site/beat.html``).
- ``POST /api/link`` - ``{"url": ...}`` of a YouTube video in; its sound out, fetched
  by yt-dlp when that is installed. Only for this server's pages, the public radio
  and the extension.
- ``POST /api/beat`` - raw WAV bytes in; the song's beat equations out, as
  base64 ``.m2m`` plus a report measured from the two sounds
  (:mod:`src.beat_equation`, :mod:`src.beat_match`). Query: ``name``,
  ``quality`` (tiny/normal/high).
- ``POST /api/recreate`` - raw WAV bytes as the request body; options are
  query parameters: ``preset`` (fast/standard/full/full-stems) plus
  optional per-flag overrides (``iterations``, ``noise``, ``lane``,
  ``parity``, ``polish``, ``mrstft``, ``joint``, ``stems``) and request
  fields (``name``, ``duration``, ``audio``). Response: JSON with metrics,
  fidelity, trail, equations.

Security posture: binds 127.0.0.1 by default (``--host`` to expose, at
your own risk), runs ONE job at a time (the engine is CPU-heavy; a second
request gets 409), caps the body size, and answers CORS for any origin —
safe because there is no auth, no secrets, no state beyond analysing the
audio you send, and the server makes no outbound requests of any kind.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import threading
import time
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from typing import Any, Dict

from src import engine, link_song
from src.res_presets import (
    DEFAULT_PRESET,
    public_registry,
    resolve,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT_DIR / "site"

# 40 MB of WAV is ~11 minutes at 22.05 kHz mono 16-bit - far past anything
# the engine should analyse in one request.
MAX_BODY_BYTES = 40 * 1024 * 1024
# The beat player sends whole songs in full-rate stereo: ten minutes.
MAX_BEAT_BYTES = 110 * 1024 * 1024

# Request-level fields (not engine flags - they live in the preset registry).
_REQUEST_DEFAULTS = {
    "duration": 15.0,
    "audio": 1,
}

# Legacy query names -> registry field names, so existing callers (the e2e
# script, old popup builds) keep working; the preset fills anything absent.
_OVERRIDE_KEYS = {
    "iterations": "iterations",
    "noise": "enable_noise",
    "lane": "spectral_lane",
    "parity": "parity_mode",
    "polish": "polish",
    "mrstft": "mrstft_lane",
    "joint": "joint_refine",
    "stems": "stem_mode",
}

JOB_LOCK = threading.Lock()
LINK_LOCK = threading.Lock()
_HERE = re.compile(r"(localhost|\[[0-9a-f:]+\]|\d+(\.\d+){3})(:\d+)?", re.I)
RADIO = "https://biswajit-sahoo-13.github.io"      # the public page may ask for a link too, after the browser asked its user


def _clamp(name: str, value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _model_bytes(ledger_path: Any, equations: str) -> int:
    """What the equations weigh as a file somebody could play.

    The readable sheet leaves out the glide curves and noise shapes, so its
    length was never the size of the model: a stems run reported 92 KB of
    text for equations that need 145 KB or more.
    """
    from src.m2m_file import pack

    try:
        with open(str(ledger_path), encoding="utf-8") as fh:
            return len(pack(json.load(fh)))
    except (OSError, ValueError, KeyError):
        return len(equations.encode("utf-8"))


def recreate(body: bytes, query: Dict[str, list], root=None) -> Dict[str, Any]:
    """Run the RES loop on one uploaded WAV; return the extension payload.

    Split from the HTTP layer so tests can call it directly. ``root``
    anchors the upload/output directories (tests point it at tmp_path so
    they do not litter data/uploads with test clips).
    """
    from src.res_ui import run_res_payload

    q = {k: v[-1] for k, v in query.items() if v}

    duration = _clamp(
        "duration",
        float(q.get("duration", _REQUEST_DEFAULTS["duration"])),
        2.0, 60.0,
    )
    preset = str(q.get("preset", DEFAULT_PRESET))
    overrides = {
        field: q[legacy]
        for legacy, field in _OVERRIDE_KEYS.items()
        if legacy in q
    }
    opts = resolve(preset, overrides)
    include_audio = str(q.get("audio", _REQUEST_DEFAULTS["audio"])) in (
        "1", "true", "yes", "on"
    )
    name = str(q.get("name", "capture.wav"))[:80] or "capture.wav"
    if not name.lower().endswith(".wav"):
        name += ".wav"

    t0 = time.time()
    genre = str(q.get("genre", "")).strip().lower()
    extra_kw: Dict[str, Any] = {}
    if genre in ("retro", "funk", "edm"):
        extra_kw = {
            "use_hpss": False,
            "n_fft": 1024,
            "hop_length": 128,
            "glide_tolerance_hz": 2.5,
        }
    # An empty progress dict lets run_res_payload keep its iteration history
    # in stems mode too (the multitrack ledger has no "iterations" list, and
    # the trail otherwise comes back empty).
    payload = run_res_payload(
        body,
        name,
        duration=duration,
        iterations=opts["iterations"],
        bank=True,
        stem_mode=opts["stem_mode"],
        enable_noise=opts["enable_noise"],
        spectral_lane=opts["spectral_lane"],
        energy_parity=True,
        parity_mode=opts["parity_mode"],
        polish=opts["polish"],
        mrstft_lane=opts["mrstft_lane"],
        joint_refine=opts["joint_refine"],
        progress={},
        root=root,
        **extra_kw,
    )
    equations = payload.get("equations") or ""
    sections = payload.get("sections") or []
    out: Dict[str, Any] = {
        "ok": True,
        "name": name,
        "duration": payload.get("duration", duration),
        "start_corr": payload.get("start_corr"),
        "metrics": payload.get("best") or {},
        "fidelity": payload.get("fidelity"),
        "trail": payload.get("trail") or [],
        "sections": sections,
        "equations": equations,
        "equation_count": sum(int(s.get("partials", 0)) for s in sections),
        "equation_bytes": _model_bytes(payload.get("ledger_path"), equations),
        "classes": payload.get("equation_classes") or [],
        "accepted_hypotheses": len(payload.get("accepted") or []),
        "separation_note": payload.get("separation_note"),
        "outputs": {
            "ledger": payload.get("ledger_path"),
            "best_wav": payload.get("best_path"),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    if include_audio:
        best = payload.get("best_bytes") or b""
        if best:
            out["best_wav_b64"] = base64.b64encode(best).decode("ascii")
            out["best_wav_bytes"] = len(best)
    out["preset"] = preset
    return out


def graphs_for_audio(body: bytes, query: Dict[str, list]) -> Dict[str, Any]:
    """Run the fast beat-synced multi-part equation & graph extractor."""
    from src.song_recreation import extract_song_graphs

    q = {k: v[-1] for k, v in query.items() if v}
    duration = _clamp("duration", float(q.get("duration", 12.0)), 2.0, 30.0)
    genre = str(q.get("genre", "auto")).strip().lower() or "auto"
    if genre not in ("auto", "edm", "funk", "retro", "acoustic"):
        raise ValueError(f"unknown genre {genre!r}")
    name = str(q.get("name", "track.wav"))[:80] or "track.wav"
    mode_raw = q.get("mode")
    mode = str(mode_raw).strip().lower() if mode_raw else None
    if mode is not None and mode not in ("practical", "research"):
        raise ValueError(f"unknown mode {mode!r} (practical or research)")
    preset = str(q.get("preset", "")).strip().lower() or None
    return extract_song_graphs(
        body, sr=22050, max_duration=duration, genre=genre, name=name,
        mode=mode, preset=preset,
    )


def beat_equations(body: bytes, query: Dict[str, list]) -> Dict[str, Any]:
    """A whole song to beat equations: ``.m2m`` bytes and an honest report."""
    import soundfile as sf

    from src.beat_equation import SR, find_drops
    from src.beat_song import song_to_beat

    q = {k: v[-1] for k, v in query.items() if v}
    t0 = time.time()
    y, sr = sf.read(io.BytesIO(body), dtype="float64", always_2d=True)
    if sr != SR:
        import librosa

        y = librosa.resample(y.T, orig_sr=sr, target_sr=SR).T
    done = song_to_beat(y[:, :2], SR, str(q.get("name", "song"))[:80], str(q.get("quality", "best")))
    waves = done["recipe"]["format"] == "m2m-wave"
    notes = done["recipe"]["meta"] if waves else {"bpm": done["recipe"]["bpm"], "drops": find_drops(done["recipe"])}
    return {
        "ok": True, "m2m": base64.b64encode(done["data"]).decode("ascii"), "bytes": len(done["data"]),
        "bpm": notes.get("bpm"), "drops_s": notes.get("drops", []), "report": done["report"],
        "elapsed_s": round(time.time() - t0, 1),
    }


def _demo_clip_wav(clip_id: str) -> bytes | None:
    """Return mono 22.05 kHz PCM16 WAV bytes for whitelisted studio demos."""
    import numpy as np
    from src.analysis import load_audio
    from src.math_track_engine import Project, demo_math_remix, demo_sinc_drop, render

    sr = 22050
    y = None
    if clip_id == "retro_funk":
        p = Project(bpm=124.0, duration=8.0, sr=sr, seed=7)
        p.add("kick", "0.8*exp(-12*u)*sin(2*pi*(50*beat*u + 110*beat/28*(1-exp(-28*u))))", [36, 36, 36, 36])
        p.add("funk_bass", "0.6*exp(-4.5*u)*tanh(2.5*(sin(ph)+0.5*sin(2*ph)))", [36, None, 39, 41, 43, None, 41, 39])
        p.add("retro_arp", "0.35*exp(-7*u)*tanh(4.0*sin(ph))", [60, 64, 67, 72, 67, 64, 60, 67])
        p.add("hats", "0.18*rnd*exp(-26*u)", [None, 72, None, 72, None, 72, None, 76])
        y, _ = render(p)
    elif clip_id == "edm_remix":
        p = demo_math_remix()
        p.sr = sr
        p.duration = 8.0
        y, _ = render(p)
    elif clip_id == "sinc_drop":
        p = demo_sinc_drop()
        p.sr = sr
        p.duration = 8.0
        y, _ = render(p)
    else:
        file_map = {
            "metre_lost": ROOT_DIR / "Metre - Lost.mp3",
            "mona_lisa": ROOT_DIR / "01 - j-hope - MONA LISA.flac",
            "stem_vocals": ROOT_DIR / "data" / "output" / "_fixtures" / "stem_vocals.wav",
        }
        path = file_map.get(clip_id)
        if path is not None and path.is_file():
            y, _ = load_audio(str(path), target_sr=sr)
            y = y[: sr * 12]
    if y is None or len(y) == 0:
        return None
    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y = y * (0.92 / pk)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _Handler(BaseHTTPRequestHandler):
    server_version = "M2M-RES/1.0"
    # Per-socket-read timeout: a client that stalls mid-body holds only its
    # own thread, and only for this long (the engine runs AFTER the body is
    # fully read, so long jobs are not affected).
    timeout = 300
    asked = time.monotonic()                        # when somebody last wanted something

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code: int, obj: Dict[str, Any]) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bytes(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server naming
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/studio.html"):
            studio = SITE_DIR / "studio.html"
            if studio.is_file():
                self._bytes(200, studio.read_bytes(), "text/html; charset=utf-8")
                return
        if path in ("/beat", "/beat.html"):
            page = SITE_DIR / "beat.html"
            if page.is_file():
                self._bytes(200, page.read_bytes(), "text/html; charset=utf-8")
                return
        if path.startswith("/site/"):
            rel = path[len("/site/"):] or "index.html"
            target = (SITE_DIR / rel).resolve()
            if target.is_relative_to(SITE_DIR.resolve()) and target.is_file():
                ctype, _ = mimetypes.guess_type(str(target))
                self._bytes(200, target.read_bytes(), ctype or "application/octet-stream")
                return
        if path == "/api/health":
            self._json(200, {"ok": True, "engine": "m2m-res", "links": link_song.reader() is not None})
            return
        if path == "/api/presets":
            self._json(200, public_registry())
            return
        if path == "/api/demo-clip":
            q = parse_qs(parsed.query)
            clip_id = str((q.get("id") or ["retro_funk"])[-1])
            wav_data = _demo_clip_wav(clip_id)
            if wav_data is not None:
                self._bytes(200, wav_data, "audio/wav")
                return
            self._json(404, {"ok": False, "error": f"unknown demo clip {clip_id!r}"})
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/link":
            self._link()
            return
        if parsed.path == "/api/stop":                                      # no page can send this header: a browser would have to ask, and is refused
            if self.headers.get("X-M2M") != "stop":
                self._json(403, {"ok": False, "error": "only the engine's own command can stop it"})
                return
            self._json(200, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if parsed.path not in ("/api/recreate", "/api/graphs", "/api/beat"):
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(400, {"ok": False, "error": "bad Content-Length header"})
            return
        if length <= 0:
            self._json(400, {"ok": False, "error": "empty body - POST the WAV bytes"})
            return
        limit = MAX_BEAT_BYTES if parsed.path == "/api/beat" else MAX_BODY_BYTES
        if length > limit:
            self._json(413, {"ok": False, "error": f"body too large (max {limit >> 20} MB)"})
            return
        body = self.rfile.read(length)
        if len(body) < 44 or body[:4] != b"RIFF" or body[8:12] != b"WAVE":
            self._json(400, {"ok": False, "error": "body is not a WAV file"})
            return
        if not JOB_LOCK.acquire(blocking=False):
            self.send_response(409)
            self._cors()
            self.send_header("Retry-After", "30")
            data = json.dumps({"ok": False, "error": "engine busy - one job at a time"}).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        try:
            query = parse_qs(parsed.query)
            if parsed.path == "/api/beat":
                result = beat_equations(body, query)
            elif parsed.path == "/api/graphs":
                result = graphs_for_audio(body, query)
            else:
                result = recreate(body, query)
            self._json(200, result)
        except ValueError as exc:
            self._json(400, {"ok": False, "error": f"bad request: {exc}"})
        except Exception as exc:  # the engine must never crash the server
            self._json(500, {"ok": False, "error": f"engine error: {exc}"})
        finally:
            JOB_LOCK.release()

    def _link(self) -> None:
        """The sound of a YouTube video. Any page that happens to be open must not make this computer fetch things."""
        origin, host = self.headers.get("Origin") or "", self.headers.get("Host") or ""
        own = f"http://{host}" if _HERE.fullmatch(host) else ""              # a website can point its own name at this computer, but not a number
        if origin not in ("", own, RADIO) and not origin.startswith("chrome-extension://"):
            self._json(403, {"ok": False, "error": "this page may not use the engine"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 4096:
                raise ValueError
            url = json.loads(self.rfile.read(length).decode("utf-8"))["url"]
            link_song.video_id(url)
        except (ValueError, KeyError, TypeError, AttributeError):
            self._json(400, {"ok": False, "error": "This is not a link to a YouTube video."})
            return
        if not LINK_LOCK.acquire(blocking=False):
            self._json(409, {"ok": False, "error": "The engine is still fetching another link."})
            return
        try:
            data, kind, title = link_song.fetch(url)
        except Exception as exc:  # the engine must never crash the server
            self._json(502, {"ok": False, "error": f"{exc}."})
            return
        finally:
            LINK_LOCK.release()
        self.send_response(200)
        self._cors()
        self.send_header("Access-Control-Expose-Headers", "X-Song-Name")
        self.send_header("X-Song-Name", quote(title))
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args: Any) -> None:
        _Handler.asked = time.monotonic()
        print(f"[res-server] {self.address_string()} {fmt % args}", flush=True)


def _doze(httpd: ThreadingHTTPServer, seconds: float) -> None:
    """Ends an engine that nobody asks anything any more, but never in the middle of a job."""
    while True:
        left = seconds - (time.monotonic() - _Handler.asked)
        if left <= 0 and not JOB_LOCK.locked() and not LINK_LOCK.locked():
            httpd.shutdown()
            return
        time.sleep(max(0.05, min(left, 30.0)))


def serve(host: str = "127.0.0.1", port: int = 8765, show: bool = False, idle: float = 0.0) -> None:
    """Run the API server until Ctrl-C. One job at a time, localhost by default. ``show`` opens the
    radio in the browser; ``idle`` ends the server after so many minutes without a request."""
    page = engine.PAGE % port
    if show and engine.answers(port):                                              # a second double-click
        print(f"[res-server] already running, opening {page}")
        webbrowser.open(page)
        return
    httpd = ThreadingHTTPServer((host, port), _Handler)
    if show:
        threading.Timer(0.6, webbrowser.open, [page]).start()
    if idle > 0:
        threading.Thread(target=_doze, args=(httpd, idle * 60), daemon=True).start()
    print(f"[res-server]   radio    : {page}")
    print(f"[res-server] M2M Studio & RES API on http://{host}:{port}")
    print("[res-server]   web ui   : http://%s:%d/" % (host, port))
    print("[res-server]   beats    : http://%s:%d/beat  (a song as equations, and the player)" % (host, port))
    print("[res-server]   health   : curl http://%s:%d/api/health" % (host, port))
    print("[res-server]   graphs   : curl -X POST --data-binary @clip.wav "
          "'http://%s:%d/api/graphs?name=clip.wav&genre=auto'" % (host, port))
    print("[res-server]   recreate : curl -X POST --data-binary @clip.wav "
          "'http://%s:%d/api/recreate?name=clip.wav&iterations=6'" % (host, port))
    print("[res-server]   (one job at a time; Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[res-server] stopped")
    finally:
        httpd.server_close()
