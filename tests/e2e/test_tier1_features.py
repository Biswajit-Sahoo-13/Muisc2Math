"""Tier 1 E2E tests: isolated happy-path feature coverage across all 4 feature areas (21 tests)."""

from __future__ import annotations

import inspect
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from src.exact_codec import encode_exact_residual, exact_reconstruct
from src.fidelity import compute_fidelity
from src.partial_schema import validate_partial
from src.res_bank import filtered_noise_hypothesis, lpc_noise_hypothesis
from src.res_presets import PRESETS, public_registry
from src.res_ui import run_res_payload
from src.sinusoidal_model import sinusoidal_reconstruction
from src.song_recreation import extract_song_graphs
from tests.e2e.audio_oracles import (
    decode_wav_b64,
    oracle_damped_cosine,
    oracle_exact_triad,
    oracle_multi_component_mixture,
    oracle_percussive_hit,
    oracle_pure_sinusoid,
    oracle_shaped_erb_noise,
    oracle_vibrato_and_glide,
    to_pcm16_wav_bytes,
)
from tests.e2e.conftest import REPO_ROOT, http_json, http_request, python_executable

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# Feature Area 1: Song Reconstruction (extract_song_graphs, F1-F10) — 6 tests
# ---------------------------------------------------------------------------


def test_t1_rec_01_damped_cosine_reconstruction():
    y, sr = oracle_damped_cosine(sr=22050, dur=2.5, f0=261.63, amp=0.7, lam=2.4, t0=0.4)
    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.5, name="damped.wav")

    assert out["ok"] is True
    assert out["equations_text"].strip()
    assert out["graphs"]
    master_y, master_sr = decode_wav_b64(out["master_wav_b64"])
    orig_y, orig_sr = decode_wav_b64(out["original_wav_b64"])
    assert master_sr == sr and orig_sr == sr
    assert master_y.size > 0 and orig_y.size > 0
    assert out["metrics"]["correlation"] >= 0.85
    assert math.isfinite(out["metrics"]["log_spectral_distance_db"])
    assert math.isfinite(out["metrics"]["mrstft_db"])


def test_t1_rec_02_glide_vibrato_reconstruction():
    y, sr = oracle_vibrato_and_glide(sr=22050, dur=2.5, f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harm=6)
    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.5, name="vibrato.wav")

    assert out["ok"] is True
    master_y, master_sr = decode_wav_b64(out["master_wav_b64"])
    assert master_sr == sr and master_y.size > 0
    assert out["graphs"]
    assert out["metrics"]["correlation"] >= 0.75


def test_t1_rec_03_polyphonic_triad_reconstruction():
    y, sr = oracle_exact_triad(sr=22050, dur=2.5, target_peak=0.95)
    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.5, name="triad.wav")

    assert out["ok"] is True
    assert out["master_equation"].strip()
    assert out["graphs"]
    assert out["metrics"]["correlation"] >= 0.85
    assert math.isfinite(out["metrics"]["onset_corr"])


def test_t1_rec_04_percussive_transient_reconstruction():
    y, sr = oracle_percussive_hit(sr=22050, dur=2.0, hit_times=(0.25, 1.0, 1.5))
    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.0, name="perc.wav")

    assert out["ok"] is True
    master_y, master_sr = decode_wav_b64(out["master_wav_b64"])
    assert master_sr == sr
    assert float(np.sqrt(np.mean(master_y ** 2))) > 0.0
    assert abs(len(master_y) - len(y)) <= int(0.02 * sr)
    assert out["metrics"]["onset_corr"] >= 0.50


def test_t1_rec_05_stochastic_noise_plus_tone_reconstruction():
    tone, sr = oracle_pure_sinusoid(sr=22050, dur=2.5, f0=440.0, amp=0.35)
    noise, _ = oracle_shaped_erb_noise(sr=22050, dur=2.5, seed=101)
    y = np.clip(tone + 0.80 * noise, -0.95, 0.95)

    out = extract_song_graphs(to_pcm16_wav_bytes(y, sr), sr=sr, max_duration=2.5, name="tone_noise.wav")

    assert out["ok"] is True
    assert out["metrics"]["correlation"] >= 0.70
    assert out["metrics"]["log_spectral_distance_db"] <= 7.5
    assert out["metrics"]["mrstft_db"] <= 8.0
    band_corr = out["metrics"]["band_corr"]
    assert set(band_corr) == {"low", "mid", "high", "top"}
    assert all(math.isfinite(float(v)) for v in band_corr.values())

    # Stochastic noise uses seeded RNG phase so sample-by-sample band_corr["high"] ~ 0;
    # verify high-band (>2 kHz) spectral energy and 50 ms temporal envelope fidelity instead.
    orig_y, orig_sr = decode_wav_b64(out["original_wav_b64"])
    master_y, master_sr = decode_wav_b64(out["master_wav_b64"])
    assert orig_sr == sr and master_sr == sr
    n = min(len(orig_y), len(master_y))
    sos = signal.butter(4, 2000.0, btype="highpass", fs=sr, output="sos")
    hf_orig = signal.sosfilt(sos, orig_y[:n])
    hf_master = signal.sosfilt(sos, master_y[:n])
    hf_rms_ratio = float(np.sqrt(np.mean(hf_master ** 2))) / max(float(np.sqrt(np.mean(hf_orig ** 2))), 1e-12)
    assert hf_rms_ratio >= 0.40

    win = int(0.05 * sr)
    hop = max(1, win // 2)
    env_orig = np.array([float(np.sqrt(np.mean(hf_orig[i : i + win] ** 2))) for i in range(0, n - win + 1, hop)])
    env_master = np.array([float(np.sqrt(np.mean(hf_master[i : i + win] ** 2))) for i in range(0, n - win + 1, hop)])
    assert float(np.std(env_master)) > 1e-12
    hf_env_corr = float(np.corrcoef(env_orig, env_master)[0, 1])
    assert hf_env_corr >= 0.60


def test_t1_rec_06_mode_selection_and_fidelity_payload():
    y, sr = oracle_multi_component_mixture(sr=22050, dur=3.0)
    out = extract_song_graphs(
        to_pcm16_wav_bytes(y, sr),
        sr=sr,
        max_duration=3.0,
        name="mix_mode.wav",
        mode="practical",
    )

    assert out["ok"] is True
    assert out["elapsed_s"] > 0
    assert out.get("mode") == "practical" or out.get("preset") == "practical"
    fidelity = out.get("fidelity")
    assert isinstance(fidelity, dict)
    for key in ("tone_pct", "spectrum_pct", "band_pct", "loudness_pct", "fidelity_pct"):
        assert key in fidelity
        assert 0.0 <= float(fidelity[key]) <= 100.0


# ---------------------------------------------------------------------------
# Feature Area 2: HTTP API (res_server.py, F9, F11) — 5 tests
# ---------------------------------------------------------------------------


def test_t1_api_01_health_and_cors_headers(live_server):
    _, port = live_server
    code, headers, body = http_json(port, "GET", "/api/health")
    assert code == 200
    assert body == {"ok": True, "engine": "m2m-res", "links": body.get("links")}
    assert isinstance(body["links"], bool)                                  # whether this computer can fetch YouTube links
    assert headers.get("access-control-allow-origin") == "*"

    for ep in ("/api/graphs", "/api/recreate"):
        opt_code, opt_headers, _ = http_request(port, "OPTIONS", ep)
        assert opt_code == 204
        assert opt_headers.get("access-control-allow-origin") == "*"
        assert "POST" in opt_headers.get("access-control-allow-methods", "")


def test_t1_api_02_presets_registry_endpoint(live_server):
    _, port = live_server
    code, _, reg = http_json(port, "GET", "/api/presets")
    assert code == 200
    assert reg["ok"] is True
    assert reg["default"] in reg["presets"]
    assert {"fast", "standard", "full", "full-stems"} <= set(reg["presets"])
    for name, cfg in reg["presets"].items():
        assert isinstance(cfg.get("label"), str) and cfg["label"].strip(), name


def test_t1_api_03_post_graphs_wav_happy_path(live_server):
    _, port = live_server
    y, sr = oracle_exact_triad(sr=22050, dur=2.5)
    wav = to_pcm16_wav_bytes(y, sr)

    code, _, payload = http_json(port, "POST", "/api/graphs?name=t1.wav&duration=2.5&genre=auto", body=wav)
    assert code == 200, payload
    assert payload["ok"] is True
    assert payload["graphs"]
    assert payload["equations_text"].strip()
    assert payload["master_equation"].strip()
    m_y, m_sr = decode_wav_b64(payload["master_wav_b64"])
    o_y, o_sr = decode_wav_b64(payload["original_wav_b64"])
    assert m_sr == 22050 and o_sr == 22050
    assert m_y.size > 0 and o_y.size > 0
    for k in ("correlation", "onset_corr", "log_spectral_distance_db", "mrstft_db", "band_corr"):
        assert k in payload["metrics"]


def test_t1_api_04_post_recreate_fast_happy_path(live_server):
    _, port = live_server
    y, sr = oracle_exact_triad(sr=22050, dur=2.0)
    wav = to_pcm16_wav_bytes(y, sr)

    code, _, payload = http_json(
        port,
        "POST",
        "/api/recreate?name=t1.wav&duration=2&preset=fast&iterations=1&audio=1",
        body=wav,
    )
    assert code == 200, payload
    assert payload["ok"] is True
    assert payload["equations"].strip()
    assert payload["equation_count"] >= 1
    assert isinstance(payload["fidelity"], dict)
    assert 0.0 <= float(payload["fidelity"]["fidelity_pct"]) <= 100.0
    best_y, best_sr = decode_wav_b64(payload["best_wav_b64"])
    assert best_sr == 22050 and best_y.size > 0


def test_t1_api_05_get_demo_clip_builtin(live_server):
    _, port = live_server
    for clip_id in ("retro_funk", "sinc_drop"):
        code, headers, raw = http_request(port, "GET", f"/api/demo-clip?id={clip_id}")
        assert code == 200
        assert headers.get("content-type") == "audio/wav"
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
        # 8s mono PCM16 @ 22050 Hz ~ 352844 bytes
        assert len(raw) > 22050 * 4
        samples = np.frombuffer(raw[44:], dtype="<i2").astype(np.float64) / 32768.0
        assert float(np.sqrt(np.mean(samples ** 2))) > 1e-3


# ---------------------------------------------------------------------------
# Feature Area 3: Studio Web UI (site/studio.html, F12) — 5 tests
# ---------------------------------------------------------------------------


def test_t1_ui_01_studio_html_served_on_root_and_path(live_server):
    _, port = live_server
    disk_html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    for route in ("/", "/studio.html"):
        code, headers, raw = http_request(port, "GET", route)
        assert code == 200
        assert "text/html" in headers.get("content-type", "")
        text = raw.decode("utf-8")
        assert text.replace("\r\n", "\n") == disk_html      # git may check out either line ending
        assert "<script>" in text and 'id="graphsGrid"' in text


def test_t1_ui_02_studio_wires_real_api_endpoints():
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    for endpoint in ("/api/health", "/api/presets", "/api/graphs", "/api/recreate", "/api/demo-clip"):
        assert endpoint in html, f"studio.html must reference {endpoint}"


def test_t1_ui_03_studio_supports_res_analytic_equations():
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert scripts, "studio.html must contain an inline <script>"
    script = "\n".join(scripts)

    res_models = ("damped", "constant", "glide", "filtered_noise", "lpc_noise")
    found = [m for m in res_models if re.search(rf"\b{m}\b", script)]
    assert len(found) >= 4, f"Expected RES analytic equation model handling in <script>, found {found}"
    assert re.search(r"AudioContext|OfflineAudioContext|createBuffer\b|decodeAudioData", script)
    assert re.search(r"Math\.sin|Math\.cos|Math\.exp", script)


def test_t1_ui_04_studio_controls_and_fidelity_pillars():
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    for dom_id in ("playBtn", "stopBtn", "srcMathBtn", "srcOrigBtn", "srcResBtn", "resPillars", "fullEqSheet"):
        assert f'id="{dom_id}"' in html
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert scripts, "studio.html must contain an inline <script>"
    script = "\n".join(scripts)

    assert re.search(r"<textarea\b", html, flags=re.IGNORECASE)
    assert re.search(r"data-apply|Apply\s*&amp;\s*Synthesize|Apply", html, flags=re.IGNORECASE)
    assert re.search(r"addEventListener\s*\(\s*[\"']click[\"']", script)
    for pillar_key in ("tone_pct", "spectrum_pct", "band_pct", "loudness_pct"):
        assert pillar_key in script


def test_t1_ui_05_studio_exports_and_js_syntax_valid(tmp_path: Path):
    html = (REPO_ROOT / "site" / "studio.html").read_text(encoding="utf-8")
    for btn_id in ("dlEqBtn", "dlJsonBtn", "dlWavBtn"):
        assert f'id="{btn_id}"' in html

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert scripts, "studio.html must contain an inline <script>"
    js_path = tmp_path / "studio_inline.js"
    js_path.write_text("\n;\n".join(scripts), encoding="utf-8")

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check studio.html JS"
    proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Feature Area 4: CLI, Schema, Presets, Exact Codec & Scoreboard (R2, R3) — 5 tests
# ---------------------------------------------------------------------------


def test_t1_con_01_cli_res_and_serve_help_and_run(tmp_path: Path):
    py = python_executable()
    for sub in ("serve", "res"):
        help_proc = subprocess.run(
            [py, str(REPO_ROOT / "main.py"), sub, "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert help_proc.returncode == 0, help_proc.stderr

    out_dir = tmp_path / "cli_vocals"
    fixture = REPO_ROOT / "data" / "output" / "_fixtures" / "stem_vocals.wav"
    res_proc = subprocess.run(
        [
            py,
            str(REPO_ROOT / "main.py"),
            "res",
            "-i",
            str(fixture),
            "-o",
            str(out_dir),
            "-d",
            "2",
            "--preset",
            "fast",
            "--iterations",
            "1",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_proc.returncode == 0, res_proc.stderr
    assert (out_dir / "res_ledger.json").is_file()
    assert (out_dir / "res_best.wav").is_file()

    # Extract trailing JSON object printed by --json
    stdout = res_proc.stdout
    json_start = stdout.rfind("\n{")
    if json_start == -1 and stdout.lstrip().startswith("{"):
        json_text = stdout
    else:
        assert json_start != -1, f"Expected JSON output from --json, got:\n{stdout}"
        json_text = stdout[json_start + 1 :]
    summary = json.loads(json_text)
    assert "best" in summary and "outputs" in summary and summary["partials"] >= 1


def test_t1_con_02_partial_schema_live_constructors():
    sr = 22050
    y, _ = oracle_damped_cosine(sr=sr, dur=1.0, f0=440.0, lam=1.5, t0=0.0)
    res = sinusoidal_reconstruction(y, sr, window_s=1.0)
    fitted = res["fitted_parameters"]
    assert fitted
    for p in fitted:
        assert validate_partial(p) == [], p

    noise_res = 0.2 * np.random.default_rng(42).standard_normal(sr)
    for variant in (
        filtered_noise_hypothesis(noise_res, sr, start_sample=0),
        lpc_noise_hypothesis(noise_res, sr, start_sample=0),
    ):
        assert variant.partials
        for p in variant.partials:
            assert validate_partial(p) == [], p


def test_t1_con_03_presets_match_run_res_payload_and_api(live_server):
    _, port = live_server
    params = set(inspect.signature(run_res_payload).parameters)
    for preset_name, cfg in PRESETS.items():
        for field in cfg:
            if field == "label":
                continue
            assert field in params, f"{preset_name}.{field} missing from run_res_payload"

    code, _, wire = http_json(port, "GET", "/api/presets")
    assert code == 200
    assert wire == public_registry()


def test_t1_con_04_exact_codec_roundtrip_fidelity():
    y, sr = oracle_exact_triad(sr=22050, dur=2.0)
    recon = 0.85 * y
    payload = encode_exact_residual(y, recon, sr, bits=16)
    rebuilt = exact_reconstruct(recon, payload)

    max_err = float(np.max(np.abs(y - rebuilt)))
    bound = float(payload["residual_peak"]) / (2 ** 15) + 1e-12
    assert max_err <= bound
    fid = compute_fidelity(y, rebuilt, sr)
    assert fid["fidelity_pct"] >= 99.99


def test_t1_con_05_test_verify_scoreboard_verdict_ok():
    py = python_executable()
    proc = subprocess.run(
        [py, str(REPO_ROOT / "tools" / "verify_scoreboard.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "VERDICT: OK" in proc.stdout
