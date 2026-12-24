"""Tier 2 E2E tests: boundary conditions, edge inputs, security, and error handling (20 tests)."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.exact_codec import encode_exact_residual, exact_reconstruct
from src.fidelity import compute_fidelity
from src.partial_schema import validate_partial
from src.res_presets import resolve
from src.res_server import JOB_LOCK, MAX_BODY_BYTES, recreate
from src.song_recreation import extract_song_graphs
from tests.e2e.audio_oracles import (
    decode_wav_b64,
    oracle_clipped,
    oracle_damped_cosine,
    oracle_high_freq_44k,
    oracle_near_zero,
    oracle_pure_sinusoid,
    oracle_silence,
    to_pcm16_wav_bytes,
)
from tests.e2e.conftest import REPO_ROOT, http_json, http_request, python_executable

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# Feature Area 1: Song Reconstruction Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_rec_01_min_duration_2s_clip():
    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0, f0=440.0, amp=0.6)
    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.0, name="min2s.wav")
    assert out["ok"] is True
    assert out["duration"] == pytest.approx(2.0, abs=0.05)
    assert math.isfinite(out["metrics"]["correlation"])
    assert math.isfinite(out["metrics"]["log_spectral_distance_db"])


def test_t2_rec_02_silence_and_too_short_raise_value_error():
    silent, sr = oracle_silence(sr=22050, dur=2.5)
    with pytest.raises(ValueError):
        extract_song_graphs(silent, sr=sr, max_duration=2.5, name="silent.wav")

    too_short = np.ones(100, dtype=np.float64) * 0.25
    with pytest.raises(ValueError):
        extract_song_graphs(too_short, sr=sr, max_duration=2.5, name="short.wav")


def test_t2_rec_03_very_quiet_signal_stays_finite():
    quiet, sr = oracle_near_zero(sr=22050, dur=2.5, amp=1e-5)
    try:
        out = extract_song_graphs(quiet, sr=sr, max_duration=2.5, name="quiet.wav")
    except ValueError:
        return
    assert out["ok"] is True
    assert math.isfinite(out["metrics"]["correlation"])
    assert math.isfinite(out["metrics"]["log_spectral_distance_db"])
    master_y, _ = decode_wav_b64(out["master_wav_b64"])
    assert np.all(np.isfinite(master_y))


def test_t2_rec_04_high_amplitude_clipping_input_peak_safe():
    y_clip, sr = oracle_clipped(sr=22050, dur=2.5)
    # Pass raw array exceeding [-1, 1] scale (2.5x peak) to verify internal normalization
    y_hot = 2.5 * y_clip
    out = extract_song_graphs(y_hot, sr=sr, max_duration=2.5, name="clipped.wav")
    assert out["ok"] is True
    master_y, _ = decode_wav_b64(out["master_wav_b64"])
    orig_y, _ = decode_wav_b64(out["original_wav_b64"])
    assert float(np.max(np.abs(master_y))) <= 1.0
    assert float(np.max(np.abs(orig_y))) <= 1.0
    assert np.all(np.isfinite(master_y))
    assert math.isfinite(out["metrics"]["correlation"])


def test_t2_rec_05_high_frequency_above_11khz_44k1():
    y_hf, sr = oracle_high_freq_44k(sr=44100, dur=2.5)
    out = extract_song_graphs(
        to_pcm16_wav_bytes(y_hf, sr),
        sr=44100,
        max_duration=2.5,
        name="hf_44k.wav",
        mode="research",
    )
    assert out["ok"] is True
    assert out["sr"] == 44100
    assert math.isfinite(out["metrics"]["correlation"])
    assert out["metrics"]["band_corr"]["top"] >= 0.70


# ---------------------------------------------------------------------------
# Feature Area 2: HTTP API Error & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


def test_t2_api_01_empty_and_corrupt_body_return_400(live_server):
    _, port = live_server
    bad_bodies = (
        b"",
        b"not-audio-at-all",
        b"RIFF\x10\x00\x00\x00WAVEfmt \x00\x00\x00\x00",
    )
    for ep in ("/api/graphs", "/api/recreate"):
        for body in bad_bodies:
            code, _, payload = http_json(port, "POST", ep, body=body)
            assert code == 400, (ep, body[:16], code)
            assert payload["ok"] is False


def test_t2_api_02_invalid_preset_genre_parity_stems_return_400(live_server):
    _, port = live_server
    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0)
    wav = to_pcm16_wav_bytes(y, sr)

    for q in ("preset=bogus", "parity=junk", "stems=yolo"):
        code, _, payload = http_json(port, "POST", f"/api/recreate?{q}", body=wav)
        assert code == 400, (q, code)
        assert payload["ok"] is False

    for q in ("genre=bogus", "mode=bogus"):
        code_g, _, payload_g = http_json(port, "POST", f"/api/graphs?{q}", body=wav)
        assert code_g == 400, (q, code_g)
        assert payload_g["ok"] is False


def test_t2_api_03_job_lock_409_on_both_post_endpoints(live_server):
    _, port = live_server
    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0)
    wav = to_pcm16_wav_bytes(y, sr)

    assert JOB_LOCK.acquire(blocking=False)
    try:
        for ep in ("/api/recreate", "/api/graphs"):
            code, headers, payload = http_json(port, "POST", ep, body=wav)
            assert code == 409, (ep, code)
            assert headers.get("retry-after") == "30"
            assert payload["ok"] is False
    finally:
        JOB_LOCK.release()

    code_ok, _, payload_ok = http_json(port, "POST", "/api/graphs?duration=2", body=wav)
    assert code_ok == 200 and payload_ok["ok"] is True


def test_t2_api_04_413_oversized_and_400_bad_content_length(live_server):
    import http.client

    _, port = live_server

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest("POST", "/api/recreate")
        conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        raw = resp.read()
        assert resp.status == 413
        assert b"too large" in raw
    finally:
        conn.close()

    conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn2.putrequest("POST", "/api/graphs")
        conn2.putheader("Content-Length", "not_a_number")
        conn2.endheaders()
        resp2 = conn2.getresponse()
        resp2.read()
        assert resp2.status == 400
    finally:
        conn2.close()


def test_t2_api_05_404_unknown_routes_and_duration_clamping(live_server, tmp_path: Path):
    _, port = live_server
    assert http_request(port, "GET", "/nope")[0] == 404
    assert http_request(port, "POST", "/nope", body=b"x")[0] == 404
    assert http_request(port, "GET", "/api/demo-clip?id=unknown_demo_xyz")[0] == 404

    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0)
    wav = to_pcm16_wav_bytes(y, sr)

    res_hi = recreate(
        wav,
        {"duration": ["999"], "iterations": ["1"], "audio": ["0"], "preset": ["fast"]},
        root=tmp_path,
    )
    assert res_hi["ok"] is True
    assert res_hi["duration"] <= 60.0
    assert "best_wav_b64" not in res_hi

    res_lo = recreate(
        wav,
        {"duration": ["0.1"], "iterations": ["1"], "audio": ["0"], "preset": ["fast"]},
        root=tmp_path,
    )
    assert res_lo["ok"] is True
    assert res_lo["duration"] >= 2.0


# ---------------------------------------------------------------------------
# Feature Area 3: Studio UI Static & Security Contracts (5 tests)
# ---------------------------------------------------------------------------


def test_t2_ui_01_site_path_traversal_blocked_404(live_server):
    _, port = live_server
    for path in (
        "/site/../src/res_server.py",
        "/site/../../pyproject.toml",
        "/site/%2e%2e/main.py",
    ):
        code, _, raw = http_request(port, "GET", path)
        assert code == 404, path
        assert b"BaseHTTPRequestHandler" not in raw


def test_t2_ui_02_missing_site_asset_returns_404(live_server):
    _, port = live_server
    code, _, payload = http_json(port, "GET", "/site/nonexistent_asset_xyz.js")
    assert code == 404
    assert payload["ok"] is False


def test_t2_ui_03_studio_handles_api_errors_gracefully():
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert scripts, "studio.html must contain an inline <script>"
    script = "\n".join(scripts)

    assert re.search(r"!\s*\w+\.ok\b|\b\w+\.ok\s*===\s*false", script)
    assert re.search(r"\btry\s*\{", script) and re.search(r"\bcatch\s*(?:\([^)]*\))?\s*\{", script)
    assert re.search(r"throw\s+new\s+Error\b", script)
    assert "decodeAudioData" in script
    assert "master_wav_b64" in script


def test_t2_ui_04_studio_html_script_wellformed():
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    assert "<!doctype html>" in html.lower()
    assert html.count("<script") == html.count("</script>")
    assert html.count("<script") >= 1
    assert "</html>" in html.lower()


def test_t2_ui_05_site_static_asset_serving(live_server):
    _, port = live_server
    for rel in ("/site/studio.html", "/site/index.html"):
        code, headers, raw = http_request(port, "GET", rel)
        assert code == 200, rel
        assert "text/html" in headers.get("content-type", "")
        assert len(raw) > 200


# ---------------------------------------------------------------------------
# Feature Area 4: CLI, Schema, Codec, Presets & Fidelity Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_con_01_cli_invalid_preset_exits_nonzero(tmp_path: Path):
    py = python_executable()
    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0)
    wav_path = tmp_path / "cli_bad_preset.wav"
    wav_path.write_bytes(to_pcm16_wav_bytes(y, sr))

    proc = subprocess.run(
        [
            py,
            str(REPO_ROOT / "main.py"),
            "res",
            "-i",
            str(wav_path),
            "-o",
            str(tmp_path / "out_bad"),
            "--preset",
            "invalid_xyz",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr


def test_t2_con_02_partial_schema_catches_all_invalid_mutations():
    base = {
        "model": "damped",
        "frequency": 440.0,
        "amplitude": 0.5,
        "phase": 0.0,
        "envelope_decay": 1.0,
        "envelope_t0": 0.0,
        "start_time": 0.0,
        "end_time": 1.0,
    }
    assert validate_partial(base) == []

    # Missing model / unknown model
    no_model = dict(base)
    del no_model["model"]
    assert validate_partial(no_model)
    assert validate_partial({**base, "model": "bogus_model"})

    # Missing core key + unregistered typo key
    typo = dict(base)
    del typo["amplitude"]
    typo["amplitde"] = 0.5
    probs = validate_partial(typo)
    assert any("missing key 'amplitude'" in m for m in probs)
    assert any("unregistered key 'amplitde'" in m for m in probs)

    # Negative amplitude / decay / NaN / Inf / reversed time
    assert validate_partial({**base, "amplitude": -0.1})
    assert validate_partial({**base, "envelope_decay": -1.0})
    assert validate_partial({**base, "frequency": float("nan")})
    assert validate_partial({**base, "frequency": float("inf")})
    assert validate_partial({**base, "start_time": 1.5, "end_time": 0.5})

    # Glide mismatched trajectory lengths
    bad_glide = {
        **base,
        "model": "glide",
        "trajectory": {"t": [0.0, 0.5], "f_hz": [440.0], "a": [0.5, 0.4]},
    }
    assert validate_partial(bad_glide)

    # filtered_noise missing seed
    bad_noise = {**base, "model": "filtered_noise"}
    assert validate_partial(bad_noise)


def test_t2_con_03_exact_codec_silent_residual_and_bit_depth():
    y, sr = oracle_damped_cosine(sr=22050, dur=2.0)
    p_zero = encode_exact_residual(y, y, sr, bits=16)
    assert len(p_zero["flac_bytes"]) < 2000
    assert p_zero["quantization_error_max"] <= 1e-10

    recon = 0.8 * y
    p16 = encode_exact_residual(y, recon, sr, bits=16)
    p8 = encode_exact_residual(y, recon, sr, bits=8)
    assert len(p8["flac_bytes"]) < len(p16["flac_bytes"])
    assert p8["quantization_error_max"] >= p16["quantization_error_max"]

    rebuilt_8 = exact_reconstruct(recon, p8)
    # exact_codec rounds residual_peak to 8 decimals, adding <= 5e-9 / 128 tolerance
    assert float(np.max(np.abs(y - rebuilt_8))) <= float(p8["residual_peak"]) / (2 ** 7) + 1e-8


def test_t2_con_04_res_presets_resolve_clamps_and_rejects_bad_values():
    hi = resolve("standard", {"iterations": "999", "duration": "10", "evil": "1"})
    assert 12 <= hi["iterations"] < 999
    assert "duration" not in hi and "evil" not in hi

    lo = resolve("standard", {"iterations": "0"})
    assert lo["iterations"] == 1

    for bad_call in (
        lambda: resolve("nonexistent_preset"),
        lambda: resolve("standard", {"parity_mode": "junk"}),
        lambda: resolve("standard", {"stem_mode": "yolo"}),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_t2_con_05_compute_fidelity_edge_cases():
    y, sr = oracle_pure_sinusoid(sr=22050, dur=2.0)
    exact = compute_fidelity(y, y, sr)
    assert exact["fidelity_pct"] == pytest.approx(100.0, abs=0.05)

    zero_rec = compute_fidelity(y, np.zeros_like(y), sr)
    assert zero_rec["loudness_pct"] == 0.0
    assert zero_rec["tone_pct"] == 0.0

    mismatched = compute_fidelity(y, y[:-500], sr)
    assert 99.0 <= mismatched["fidelity_pct"] <= 100.0

    zeros = np.zeros(sr, dtype=np.float64)
    both_silent = compute_fidelity(zeros, zeros, sr)
    assert both_silent["loudness_pct"] == 100.0
    assert math.isfinite(both_silent["fidelity_pct"])
