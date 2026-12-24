"""Tier 4 E2E tests: real-world songs, stems, CLI provenance, and scoreboard gates (7 tests)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.analysis import load_audio
from src.fidelity import compute_fidelity
from src.scoreboard import verify as verify_scoreboard_api
from src.song_recreation import extract_song_graphs
from tests.e2e.audio_oracles import decode_wav_b64, to_pcm16_wav_bytes
from tests.e2e.conftest import REPO_ROOT, http_json, python_executable

pytestmark = [pytest.mark.tier4, pytest.mark.slow]

MONA_LISA_FLAC = REPO_ROOT / "01 - j-hope - MONA LISA.flac"
METRE_LOST_MP3 = REPO_ROOT / "Metre - Lost.mp3"
FIXTURES_DIR = REPO_ROOT / "data" / "output" / "_fixtures"


def _need(song: Path) -> None:
    """The songs are commercial music and not in the repository."""
    if not song.is_file():
        pytest.skip(f"{song.name} is not on this computer")


@pytest.fixture(scope="module")
def mona_lisa_practical():
    _need(MONA_LISA_FLAC)
    return extract_song_graphs(MONA_LISA_FLAC, max_duration=8.0, name="mona_lisa.flac", mode="practical")


@pytest.fixture(scope="module")
def mona_lisa_research():
    _need(MONA_LISA_FLAC)
    return extract_song_graphs(MONA_LISA_FLAC, max_duration=8.0, name="mona_lisa.flac", mode="research")


@pytest.fixture(scope="module")
def metre_lost_runs():
    _need(METRE_LOST_MP3)
    prac = extract_song_graphs(METRE_LOST_MP3, max_duration=10.0, name="metre_lost.mp3", mode="practical")
    res = extract_song_graphs(METRE_LOST_MP3, max_duration=10.0, name="metre_lost.mp3", mode="research")
    return {"practical": prac, "research": res}


@pytest.fixture(scope="module")
def stem_runs():
    results = {}
    for stem_name in ("stem_bass", "stem_drums", "stem_other", "stem_vocals"):
        stem_path = FIXTURES_DIR / f"{stem_name}.wav"
        assert stem_path.is_file(), stem_path
        results[stem_name] = extract_song_graphs(
            stem_path, max_duration=10.0, name=f"{stem_name}.wav", mode="practical"
        )
    return results


def _is_beat_only_payload(payload: dict) -> bool:
    return payload.get("master_equation") == "y_master(x) = y_kick(x) + y_bass(x) + y_lead(x) + y_perc(x)"


def test_t4_01_mona_lisa_8s_practical_extract_song_graphs(mona_lisa_practical):
    out = mona_lisa_practical
    assert out["ok"] is True
    assert not _is_beat_only_payload(out)
    m = out["metrics"]
    assert m["correlation"] > 0.72
    assert m["log_spectral_distance_db"] < 13.83
    assert m["mrstft_db"] < 14.12
    assert out["fidelity"]["fidelity_pct"] >= 70.0
    assert out["elapsed_s"] <= 45.0


def test_t4_02_mona_lisa_8s_research_extract_song_graphs(mona_lisa_research):
    out = mona_lisa_research
    assert out["ok"] is True
    assert out["equations_text"].strip()
    assert not _is_beat_only_payload(out)
    m = out["metrics"]
    assert m["correlation"] >= 0.78
    assert m["log_spectral_distance_db"] < 13.83
    assert m["mrstft_db"] < 14.12
    assert out["fidelity"]["fidelity_pct"] >= 76.0


def test_t4_03_mona_lisa_8s_http_post_graphs_practical(live_server):
    _need(MONA_LISA_FLAC)
    _, port = live_server
    y, sr = load_audio(str(MONA_LISA_FLAC), target_sr=22050)
    wav = to_pcm16_wav_bytes(y[: int(8.2 * sr)], sr)

    code, _, payload = http_json(
        port, "POST", "/api/graphs?name=mona_lisa.wav&duration=8&mode=practical", body=wav
    )
    assert code == 200, payload
    assert payload["ok"] is True
    assert not _is_beat_only_payload(payload)
    m = payload["metrics"]
    assert m["correlation"] > 0.72
    assert m["log_spectral_distance_db"] < 13.83
    assert m["mrstft_db"] < 14.12
    assert payload["fidelity"]["fidelity_pct"] >= 70.0
    assert payload["elapsed_s"] <= 45.0

    orig_y, orig_sr = decode_wav_b64(payload["original_wav_b64"])
    master_y, master_sr = decode_wav_b64(payload["master_wav_b64"])
    assert orig_sr == 22050 and master_sr == 22050
    audit = compute_fidelity(orig_y, master_y, 22050)
    assert abs(float(payload["fidelity"]["fidelity_pct"]) - audit["fidelity_pct"]) <= 1.0


def test_t4_04_metre_lost_10s_practical_and_research(metre_lost_runs):
    prac = metre_lost_runs["practical"]
    assert prac["ok"] is True
    assert prac["metrics"]["correlation"] >= 0.855
    assert prac["metrics"]["log_spectral_distance_db"] <= 3.773
    assert prac["fidelity"]["fidelity_pct"] >= 79.3

    res = metre_lost_runs["research"]
    assert res["ok"] is True
    assert res["metrics"]["correlation"] >= 0.875
    assert res["metrics"]["log_spectral_distance_db"] <= 3.773
    assert res["fidelity"]["fidelity_pct"] >= 80.0


def test_t4_05_fixtures_stems_no_regression_vs_phys3(stem_runs):
    assert stem_runs["stem_bass"]["metrics"]["correlation"] >= 0.68
    assert stem_runs["stem_vocals"]["metrics"]["correlation"] >= 0.79
    assert stem_runs["stem_other"]["metrics"]["correlation"] >= 0.77

    drums = stem_runs["stem_drums"]["metrics"]
    assert drums["correlation"] >= 0.41
    assert drums["onset_corr"] >= 0.68
    assert drums["log_spectral_distance_db"] <= 18.012


def test_t4_06_cli_res_standard_and_fidelity_report_stem_vocals(tmp_path: Path):
    py = python_executable()
    out_dir = tmp_path / "vocals_standard"
    vocals_wav = FIXTURES_DIR / "stem_vocals.wav"

    res_proc = subprocess.run(
        [
            py,
            str(REPO_ROOT / "main.py"),
            "res",
            "-i",
            str(vocals_wav),
            "-o",
            str(out_dir),
            "-d",
            "6.0",
            "--preset",
            "standard",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res_proc.returncode == 0, res_proc.stderr

    ledger_path = out_dir / "res_ledger.json"
    assert ledger_path.is_file()
    assert (out_dir / "res_best.wav").is_file()
    assert (out_dir / "res_equations.txt").is_file()

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert float(ledger["best"]["correlation"]) >= 0.75

    rep_proc = subprocess.run(
        [py, str(REPO_ROOT / "tools" / "fidelity_report.py"), str(out_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert rep_proc.returncode == 0, rep_proc.stderr
    assert "OURS" in rep_proc.stdout


def test_t4_07_verify_scoreboard_provenance_ok():
    py = python_executable()
    proc = subprocess.run(
        [py, str(REPO_ROOT / "tools" / "verify_scoreboard.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CONSISTENT (every row matches its ledger): True" in proc.stdout
    assert "VERDICT: OK" in proc.stdout

    api_res = verify_scoreboard_api(REPO_ROOT)
    assert api_res["ok"] is True
