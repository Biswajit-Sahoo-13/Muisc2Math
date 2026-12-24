"""Tier 3 E2E tests: pairwise cross-feature combinations (5 tests)."""

from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.exact_codec import encode_exact_residual, exact_reconstruct
from src.fidelity import compute_fidelity
from src.partial_schema import validate_partial
from src.song_recreation import extract_song_graphs
from tests.e2e.audio_oracles import (
    decode_wav_b64,
    oracle_exact_triad,
    oracle_high_freq_44k,
    oracle_multi_component_mixture,
    oracle_vibrato_and_glide,
    to_pcm16_wav_bytes,
)
from tests.e2e.conftest import REPO_ROOT, http_json, http_request, python_executable

pytestmark = pytest.mark.tier3


def test_t3_01_mode_matrix_graphs_and_http(live_server):
    _, port = live_server
    y, sr = oracle_multi_component_mixture(sr=22050, dur=4.0)
    wav = to_pcm16_wav_bytes(y, sr)

    direct_prac = extract_song_graphs(wav, sr=sr, max_duration=4.0, name="t3_prac.wav", mode="practical")
    direct_res = extract_song_graphs(wav, sr=sr, max_duration=4.0, name="t3_res.wav", mode="research")

    code_p, _, http_prac = http_json(
        port, "POST", "/api/graphs?name=t3_prac.wav&duration=4.0&mode=practical", body=wav
    )
    code_r, _, http_res = http_json(
        port, "POST", "/api/graphs?name=t3_res.wav&duration=4.0&mode=research", body=wav
    )
    assert code_p == 200 and code_r == 200

    for label, res in (
        ("direct_prac", direct_prac),
        ("direct_res", direct_res),
        ("http_prac", http_prac),
        ("http_res", http_res),
    ):
        assert res["ok"] is True, label
        assert res["equations_text"].strip(), label
        orig_y, orig_sr = decode_wav_b64(res["original_wav_b64"])
        master_y, master_sr = decode_wav_b64(res["master_wav_b64"])
        assert orig_sr == sr and master_sr == sr
        audit = compute_fidelity(orig_y, master_y, sr)
        assert isinstance(res.get("fidelity"), dict), label
        assert abs(float(res["fidelity"]["fidelity_pct"]) - audit["fidelity_pct"]) <= 1.5, label
        assert abs(float(res["metrics"]["correlation"]) - audit["tone_pct"] / 100.0) <= 0.02, label

    # Shared CI machines are several times slower than a desktop.
    assert direct_prac["elapsed_s"] <= (180.0 if os.environ.get("CI") else 30.0)
    assert direct_res["metrics"]["correlation"] >= direct_prac["metrics"]["correlation"] - 0.01
    assert direct_res["fidelity"]["fidelity_pct"] >= direct_prac["fidelity"]["fidelity_pct"] - 0.5


def test_t3_02_faithful_res_equations_vs_beat_only_baseline():
    y_mix, sr = oracle_multi_component_mixture(sr=22050, dur=4.0)
    y_vib, _ = oracle_vibrato_and_glide(sr=22050, dur=2.5, f0=220.0, dev_hz=20.0, rate_hz=6.0, n_harm=8)

    out_mix = extract_song_graphs(
        to_pcm16_wav_bytes(y_mix, sr), sr=sr, max_duration=4.0, name="mix_res.wav", mode="practical"
    )
    out_vib = extract_song_graphs(
        to_pcm16_wav_bytes(y_vib, sr), sr=sr, max_duration=2.5, name="vib_res.wav", mode="practical"
    )

    for label, out in (("mix", out_mix), ("vib", out_vib)):
        assert out["ok"] is True, label
        assert out["master_equation"] != "y_master(x) = y_kick(x) + y_bass(x) + y_lead(x) + y_perc(x)"
        assert out["metrics"]["correlation"] >= 0.85, label
        assert out["fidelity"]["fidelity_pct"] >= 75.0, label
        eq_text = out["equations_text"]
        assert any(tok in eq_text for tok in ("exp(", "cos(", "sin(", "damped", "glide", "filtered_noise", "lpc_noise"))

        partials = out.get("partials")
        if isinstance(partials, list):
            for p in partials:
                assert validate_partial(p) == [], p

    assert out_mix["metrics"]["onset_corr"] >= 0.70


def test_t3_03_studio_ui_presets_graphs_recreate_integration(live_server, tmp_path: Path):
    _, port = live_server
    code, _, raw = http_request(port, "GET", "/")
    assert code == 200
    html = raw.decode("utf-8")

    assert "/api/presets" in html
    for dom_id in (
        "playBtn",
        "stopBtn",
        "dlEqBtn",
        "dlJsonBtn",
        "dlWavBtn",
        "runResBtn",
        "resPresetSel",
        "resPillars",
        "fullEqSheet",
    ):
        assert f'id="{dom_id}"' in html
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    script_text = "\n".join(scripts)
    assert (
        sum(
            1
            for m in ("damped", "constant", "glide", "filtered_noise", "lpc_noise")
            if re.search(rf"\b{m}\b", script_text)
        )
        >= 4
    )
    js_file = tmp_path / "studio_t3.js"
    js_file.write_text("\n;\n".join(scripts), encoding="utf-8")
    node_bin = shutil.which("node")
    assert node_bin is not None
    chk = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    p_code, _, reg = http_json(port, "GET", "/api/presets")
    assert p_code == 200 and reg["ok"] is True
    presets = list(reg["presets"].keys())
    assert "fast" in presets

    y, sr = oracle_exact_triad(sr=22050, dur=2.0)
    wav = to_pcm16_wav_bytes(y, sr)

    g_code, _, g_res = http_json(port, "POST", "/api/graphs?name=t3_ui.wav&duration=2.0&mode=practical", body=wav)
    assert g_code == 200 and g_res["ok"] is True
    assert decode_wav_b64(g_res["master_wav_b64"])[0].size > 0

    r_code, _, r_res = http_json(
        port, "POST", "/api/recreate?name=t3_ui.wav&duration=2&preset=fast&iterations=1&audio=1", body=wav
    )
    assert r_code == 200 and r_res["ok"] is True
    assert r_res["preset"] == "fast"
    assert r_res["equations"].strip()
    assert r_res["fidelity"] and "fidelity_pct" in r_res["fidelity"]
    assert decode_wav_b64(r_res["best_wav_b64"])[0].size > 0


def test_t3_04_high_freq_44k1_research_plus_exact_codec():
    y_hf, sr = oracle_high_freq_44k(sr=44100, dur=2.5)
    wav = to_pcm16_wav_bytes(y_hf, sr)

    out = extract_song_graphs(wav, sr=44100, max_duration=2.5, name="t3_hf44k.wav", mode="research")
    assert out["ok"] is True
    assert out["sr"] == 44100
    assert out["metrics"]["band_corr"]["top"] >= 0.70

    orig_y, orig_sr = decode_wav_b64(out["original_wav_b64"])
    master_y, master_sr = decode_wav_b64(out["master_wav_b64"])
    assert orig_sr == 44100 and master_sr == 44100

    payload = encode_exact_residual(orig_y, master_y, 44100, bits=16)
    rebuilt = exact_reconstruct(master_y, payload)
    max_err = float(np.max(np.abs(orig_y[: len(rebuilt)] - rebuilt)))
    assert max_err <= float(payload["residual_peak"]) / (2 ** 15) + 1e-12
    assert payload["flac_vs_raw_pct"] < 100.0
    assert compute_fidelity(orig_y, rebuilt, 44100)["fidelity_pct"] >= 99.95


def test_t3_05_cli_res_preset_override_json_and_fidelity_report(tmp_path: Path):
    py = python_executable()
    y, sr = oracle_exact_triad(sr=44100, dur=2.0, target_peak=0.95)
    in_wav = tmp_path / "triad_44k.wav"
    in_wav.write_bytes(to_pcm16_wav_bytes(y, sr))
    out_dir = tmp_path / "triad_res_out"

    proc = subprocess.run(
        [
            py,
            str(REPO_ROOT / "main.py"),
            "res",
            "-i",
            str(in_wav),
            "-o",
            str(out_dir),
            "-d",
            "2.0",
            "--sr",
            "44100",
            "--preset",
            "fast",
            "--energy-parity",
            "--parity-mode",
            "rms",
            "--iterations",
            "2",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    stdout = proc.stdout
    idx = stdout.rfind("\n{")
    json_str = stdout if idx == -1 and stdout.lstrip().startswith("{") else stdout[idx + 1 :]
    summary = json.loads(json_str)

    best = summary["best"]
    assert best["correlation"] >= 0.99990
    assert best["snr_db"] >= 38.0
    assert best["log_spectral_distance_db"] <= 0.35
    assert len(summary["iterations"]) <= 2
    assert summary["partials"] >= 3

    for fname in ("res_ledger.json", "res_best.wav", "res_final.wav", "res_equations.txt"):
        assert (out_dir / fname).is_file(), fname

    recon, recon_sr = sf.read(str(out_dir / "res_best.wav"), always_2d=False)
    fid = compute_fidelity(y[: len(recon)], np.asarray(recon, dtype=np.float64), int(recon_sr))
    assert fid["fidelity_pct"] >= 98.0
