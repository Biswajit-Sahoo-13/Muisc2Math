"""The local API server the browser extension talks to.

One real engine run goes through the actual HTTP path (socket, handler,
JSON) with the same kind of payload the extension POSTs - a mono 22.05 kHz
PCM16 WAV the browser encoder produces (extension/wav.js, whose output is
cross-checked bit-exactly by extension/selftest.cjs). The remaining tests
pin the HTTP contract: health, bad body, wrong path, one-job-at-a-time.

The request helpers use http.client against the LITERAL host 127.0.0.1
(never a dynamic URL): the only server these tests will ever talk to is
the throwaway instance they start themselves on a random loopback port.
"""

from __future__ import annotations

import http.client
import io
import json
import threading
import wave
from pathlib import Path

import numpy as np

from http.server import ThreadingHTTPServer

from src.res_server import JOB_LOCK, _Handler, recreate

SR = 22050
# Fixed by construction: the test server's loopback host. No other host,
# scheme or redirect is ever requested here.
HOST = "127.0.0.1"


def _wav_bytes(seconds: float = 2.0) -> bytes:
    """A decaying chord as mono PCM16 WAV - the extension's upload format."""
    t = np.arange(int(seconds * SR)) / SR
    y = (
        0.6 * np.exp(-1.1 * t) * np.cos(2 * np.pi * 440.0 * t)
        + 0.35 * np.exp(-1.5 * t) * np.cos(2 * np.pi * 554.365 * t)
    )
    pcm = (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _Server:
    def __init__(self):
        self.httpd = ThreadingHTTPServer((HOST, 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _request(port: int, method: str, path: str, body: bytes | None = None,
             timeout: int = 240):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request(method, path, body=body)
        r = conn.getresponse()
        return r.status, json.loads(r.read().decode("utf-8"))
    finally:
        conn.close()


def test_health():
    with _Server() as s:
        code, j = _request(s.port, "GET", "/api/health")
        assert code == 200 and j["ok"] is True and j["engine"] == "m2m-res"
        # The preset registry is served, so clients never keep local copies.
        code, reg = _request(s.port, "GET", "/api/presets")
        assert code == 200 and reg["ok"] is True
        assert reg["default"] == "standard"
        assert set(reg["presets"]) == {"fast", "standard", "full", "full-stems"}
        assert reg["presets"]["full"]["polish"] is True


def test_http_contract_errors():
    with _Server() as s:
        # Wrong path on both verbs.
        assert _request(s.port, "GET", "/nope")[0] == 404
        assert _request(s.port, "POST", "/nope", b"x")[0] == 404
        # Not a WAV body.
        code, j = _request(s.port, "POST", "/api/recreate", b"this is not a wav")
        assert code == 400 and j["ok"] is False
        # Empty body.
        code, j = _request(s.port, "POST", "/api/recreate", b"")
        assert code == 400


def test_busy_lock_returns_409():
    with _Server() as s:
        acquired = JOB_LOCK.acquire(blocking=False)
        assert acquired
        try:
            code, j = _request(s.port, "POST", "/api/recreate", _wav_bytes(2.0))
            assert code == 409 and j["ok"] is False
        finally:
            JOB_LOCK.release()


def test_recreate_end_to_end_over_http():
    with _Server() as s:
        q = ("/api/recreate?name=test_chord.wav&duration=2&iterations=1"
             "&noise=0&lane=0&parity=rms&audio=1")
        code, j = _request(s.port, "POST", q, _wav_bytes(2.0))
        assert code == 200, j
        assert j["ok"] is True
        assert j["duration"] == 2.0
        assert j["equations"], "equation sheet text must come back"
        assert j["equation_count"] >= 1
        assert "correlation" in j["metrics"]
        assert j["fidelity"] is not None and "fidelity_pct" in j["fidelity"]
        assert j["best_wav_b64"], "the recreation preview WAV must come back"
        assert j["elapsed_s"] > 0
        assert isinstance(j["trail"], list) and len(j["trail"]) == 1


def test_recreate_query_clamping(tmp_path):
    # Direct (non-HTTP) call pins the option handling: iterations clamp,
    # the name gains .wav, audio=0 keeps the payload lean, and junk values
    # now fail loudly (the registry validates - no silent fallbacks).
    # (The 99->12 iteration clamp itself is pinned cheaply in
    # tests/test_res_presets.py; here one iteration keeps the engine fast.)
    j = recreate(
        _wav_bytes(2.0),
        {"duration": ["999"], "iterations": ["1"], "name": ["clip"],
         "audio": ["0"], "preset": ["standard"]},
        root=tmp_path,
    )
    assert j["ok"] is True
    # duration=999 clamps to the 60 s cap, but the reported duration is
    # what was actually analysed - the 2 s clip.
    assert j["duration"] == 2.0
    assert j["name"] == "clip.wav"
    assert j["preset"] == "standard"
    assert "best_wav_b64" not in j
    assert len(j["trail"]) == 1
    import pytest

    with pytest.raises(ValueError):
        recreate(_wav_bytes(2.0), {"parity": ["junk"]}, root=tmp_path)
    with pytest.raises(ValueError):
        recreate(_wav_bytes(2.0), {"stems": ["yolo"]}, root=tmp_path)
    with pytest.raises(ValueError):
        recreate(_wav_bytes(2.0), {"preset": ["nonexistent"]}, root=tmp_path)
    # Isolation: nothing leaked into the repo's upload dir.
    assert not list((Path(__file__).parents[1] / "data" / "uploads").glob("*clamping*"))


def test_junk_options_are_400_over_http():
    # The wire contract: a typo'd preset/flag answers 400 (the ValueError
    # branch in do_POST), never a 500 and never a wrong-config run.
    with _Server() as s:
        for q in ("preset=nonexistent", "parity=junk", "stems=yolo"):
            code, j = _request(s.port, "POST", f"/api/recreate?{q}", _wav_bytes(2.0))
            assert code == 400, (q, code)
            assert j["ok"] is False


def test_lock_releases_after_engine_failure(monkeypatch):
    # One engine exception must not wedge the server at 409 forever: the
    # finally block releases JOB_LOCK, and the very next request runs.
    # Patch the handler's own module globals so sys.modules eviction in
    # earlier architecture tests cannot split the binding.
    calls = {"n": 0}

    def flaky(body, query, root=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated engine crash")
        return {"ok": True, "duration": 2.0, "metrics": {}, "trail": [],
                "sections": [], "equations": "x=0", "equation_count": 1,
                "equation_bytes": 3, "fidelity": None, "elapsed_s": 0.1,
                "name": "clip.wav", "preset": "standard"}

    monkeypatch.setitem(_Handler.do_POST.__globals__, "recreate", flaky)
    with _Server() as s:
        code, j = _request(s.port, "POST", "/api/recreate?iterations=1", _wav_bytes(2.0))
        assert code == 500 and "simulated engine crash" in j["error"]
        code, j = _request(s.port, "POST", "/api/recreate?iterations=1", _wav_bytes(2.0))
        assert code == 200 and j["ok"] is True
    assert calls["n"] == 2


def test_legacy_query_names_map_to_engine_kwargs(monkeypatch, tmp_path):
    # A typo in the legacy->field mapping is silently ignored by resolve();
    # this pins that noise/lane/parity/stems/mrstft/joint reach the engine
    # as enable_noise/spectral_lane/parity_mode/stem_mode/... exactly.
    import src.res_ui as res_ui

    captured = {}

    def fake_payload(body, name, **kw):
        captured.update(kw)
        return {"duration": 2.0, "best": {}, "trail": [], "sections": [],
                "equations": "x", "best_bytes": b""}

    monkeypatch.setattr(res_ui, "run_res_payload", fake_payload)
    recreate(
        _wav_bytes(2.0),
        {"preset": ["fast"], "noise": ["1"], "lane": ["1"], "parity": ["rms"],
         "polish": ["1"], "mrstft": ["1"], "joint": ["1"], "stems": ["auto"],
         "iterations": ["2"]},
        root=tmp_path,
    )
    assert captured["enable_noise"] is True
    assert captured["spectral_lane"] is True
    assert captured["parity_mode"] == "rms"
    assert captured["polish"] is True
    assert captured["mrstft_lane"] is True
    assert captured["joint_refine"] is True
    assert captured["stem_mode"] == "auto"
    assert captured["iterations"] == 2


def test_cors_preflight_and_headers():
    with _Server() as s:
        conn = http.client.HTTPConnection(HOST, s.port, timeout=10)
        conn.request("OPTIONS", "/api/recreate")
        r = conn.getresponse()
        r.read()
        assert r.status == 204
        assert r.getheader("Access-Control-Allow-Origin") == "*"
        assert "POST" in (r.getheader("Access-Control-Allow-Methods") or "")
        conn.close()


def test_body_size_cap_is_413():
    with _Server() as s:
        conn = http.client.HTTPConnection(HOST, s.port, timeout=10)
        conn.putrequest("POST", "/api/recreate")
        conn.putheader("Content-Length", str(50 * 1024 * 1024))
        conn.endheaders()
        r = conn.getresponse()
        body = r.read()
        assert r.status == 413
        conn.close()
        assert b"too large" in body


def test_serve_cli_parses(capsys):
    import sys

    import pytest

    import main as m2m_main

    old = sys.argv
    sys.argv = ["m2m", "serve", "--help"]
    try:
        with pytest.raises(SystemExit) as exc:
            m2m_main.main()
        assert exc.value.code == 0
        assert "--port" in capsys.readouterr().out
    finally:
        sys.argv = old


def test_studio_page_and_demo_clip_over_http():
    with _Server() as s:
        conn = http.client.HTTPConnection(HOST, s.port, timeout=15)
        conn.request("GET", "/")
        r = conn.getresponse()
        html = r.read().decode("utf-8")
        assert r.status == 200
        assert "M2M Beat-Graph Equation Studio" in html

        conn.request("GET", "/api/demo-clip?id=retro_funk")
        r2 = conn.getresponse()
        wav_data = r2.read()
        assert r2.status == 200
        assert wav_data[:4] == b"RIFF" and wav_data[8:12] == b"WAVE"
        conn.close()


def test_graphs_endpoint_over_http():
    with _Server() as s:
        code, j = _request(s.port, "POST", "/api/graphs?name=chord.wav&duration=2&genre=edm", _wav_bytes(2.0))
        assert code == 200, j
        assert j["ok"] is True
        assert j["genre"] == "edm"
        assert len(j["graphs"]) == 4
        assert j["master_wav_b64"]
        assert j["equations_text"]

        code_bad, j_bad = _request(s.port, "POST", "/api/graphs?genre=bogus", _wav_bytes(2.0))
        assert code_bad == 400 and j_bad["ok"] is False


def test_recreate_genre_routes_non_hpss_settings(monkeypatch, tmp_path):
    import src.res_ui as res_ui

    captured = {}

    def fake_payload(body, name, **kw):
        captured.update(kw)
        return {"duration": 2.0, "best": {}, "trail": [], "sections": [],
                "equations": "x", "best_bytes": b""}

    monkeypatch.setattr(res_ui, "run_res_payload", fake_payload)
    recreate(_wav_bytes(2.0), {"preset": ["fast"], "genre": ["edm"]}, root=tmp_path)
    assert captured["use_hpss"] is False
    assert captured["n_fft"] == 1024
    assert captured["hop_length"] == 128
    assert captured["glide_tolerance_hz"] == 2.5


def test_beat_player_page_is_served():
    with _Server() as s:
        conn = http.client.HTTPConnection(HOST, s.port, timeout=10)
        conn.request("GET", "/beat")
        r = conn.getresponse()
        page = r.read().decode("utf-8")
        conn.close()
        assert r.status == 200 and r.getheader("Content-Type").startswith("text/html")
        assert "Beat Equations" in page and "/* CORE" in page


def test_beat_endpoint_returns_a_playable_song():
    import base64

    from src.m2m_file import render_file, unpack

    with _Server() as s:
        code, j = _request(s.port, "POST", "/api/beat?name=my%20song&quality=tiny", _wav_bytes(3.0))
        assert code == 200 and j["ok"] is True, j
        data = base64.b64decode(j["m2m"])
        assert len(data) == j["bytes"] == j["report"]["bytes"]
        assert unpack(data)["name"] == "my song"
        audio, sr = render_file(data)
        assert sr == 44100 and abs(len(audio) / sr - 3.0) < 0.01
        assert float(np.std(audio)) > 1e-3
        code, j = _request(s.port, "POST", "/api/beat?quality=junk", _wav_bytes(1.0))
        assert code == 400 and "junk" in j["error"]


def test_equation_bytes_is_the_size_of_a_playable_file(tmp_path):
    """Not the length of the readable sheet, which cannot be decoded."""
    from src.m2m_file import pack

    j = recreate(_wav_bytes(2.0), {"preset": ["fast"], "iterations": ["1"], "audio": ["0"]}, root=tmp_path)
    ledger = json.loads(Path(j["outputs"]["ledger"]).read_text(encoding="utf-8"))
    assert j["equation_bytes"] == len(pack(ledger))
