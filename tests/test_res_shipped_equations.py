"""D13: the saved equations must be the ones that made the shipped audio.

Measured on the 15 s MONA LISA stems run (2026-10-25 ledger): the shipped
stems were rendered from 4,839 equations, but the final ledger held 542.
The prune step edited the section dicts in place and only then asked
whether pruning was acceptable, so a *rejected* prune still deleted the
equations. Re-rendering the ledger reproduced the four shipped stems at
0.928 / 0.890 / 0.894 / 0.949 correlation instead of 1.000.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import soundfile as sf

from src.res_loop import _prune_stem_sections, render_ledger, run_stems_res_loop

SR = 22050


def _sections() -> list:
    loud = {"model": "damped", "frequency": 220.0, "amplitude": 0.5,
            "envelope_decay": 0.0, "start_time": 0.0, "end_time": 2.0}
    faint = {**loud, "frequency": 3000.0, "amplitude": 0.0005}
    return [{"start": 0.0, "end": 2.0, "partial_count": 2,
             "partials": [loud, faint]}]


def test_pruning_leaves_its_input_alone() -> None:
    """A rejected prune must cost nothing: the caller still holds every
    equation, because the prune works on copies."""
    sections = _sections()
    before = copy.deepcopy(sections)
    pruned = _prune_stem_sections(sections, stem_energy=1000.0, window_s=2.0, sr=SR)
    assert sections == before
    assert [p["frequency"] for p in pruned[0]["partials"]] == [220.0]
    assert pruned[0]["partial_count"] == 1


def test_pruning_never_empties_a_section() -> None:
    sections = _sections()
    pruned = _prune_stem_sections(sections, stem_energy=1e12, window_s=2.0, sr=SR)
    assert pruned[0]["partials"], "a section with equations was pruned to silence"


def test_stem_ledgers_reproduce_the_shipped_stems(tmp_path) -> None:
    """End to end on real drums (the stem where pruning is rejected): the
    ledger on disk re-renders to the WAV on disk, stem by stem."""
    y, sr = sf.read("data/output/_fixtures/stem_drums.wav", dtype="float32")
    out = tmp_path / "stems"
    run_stems_res_loop(y[: int(2.5 * sr)], out, stems_mode="none", sr=sr,
                       max_duration=2.5, iterations=1, workers=1)
    ledger = json.loads((out / "res_ledger.json").read_text(encoding="utf-8"))
    n = int(ledger["n_samples"])
    checked = 0
    for name, stem in ledger["stems"].items():
        wav, _ = sf.read(str(out / f"res_stem_{name}.wav"))
        if float(np.std(wav)) < 1e-6:
            continue
        saved = json.loads(
            (out / f"stem_{name}" / "res_ledger.json").read_text(encoding="utf-8"))
        again = render_ledger({**saved, "sections": stem["sections"]}, n, ola=True)
        corr = float(np.corrcoef(again, wav)[0, 1])
        assert corr == pytest.approx(1.0, abs=1e-4), f"{name}: {corr:.4f}"
        checked += 1
    assert checked >= 2


# ---- a receiver with only the ledger hears what shipped --------------------

def _check_playback(out, original: np.ndarray, sr: int) -> None:
    from src.m2m_file import pack, render_file

    ledger = json.loads((out / "res_ledger.json").read_text(encoding="utf-8"))
    shipped, _ = sf.read(str(out / "res_best.wav"), dtype="int16")
    data = pack(ledger)
    audio, got_sr = render_file(data)
    assert got_sr == sr
    heard = np.round(audio * 32768.0).clip(-32768, 32767).astype(int)
    # The WAV was rounded to 16 bits once more; nothing else may differ.
    assert np.max(np.abs(heard - shipped)) <= 2
    assert len(data) < (out / "res_ledger.json").stat().st_size / 5
    # With the residual on board, the original's own samples come back.
    again, _ = render_file(pack(ledger, exact=original))
    assert np.array_equal(again[: original.size], original)


@pytest.mark.parametrize("overlap", [False, True])
def test_a_packed_run_plays_back_the_shipped_audio(overlap: bool, tmp_path) -> None:
    """Seam repair, loudness gains and the overlap mode all travel with it."""
    from src.res_evidence import build_evidence
    from src.res_loop import run_loop

    y, sr = sf.read("data/output/_fixtures/stem_other.wav")
    y = y[: int(3.0 * sr)]
    run_loop(build_evidence(y, str(tmp_path), sr=sr, max_duration=3.0, window_s=1.5), y, tmp_path,
             iterations=1, workers=1, enable_noise=True, spectral_lane=True, energy_parity=True,
             parity_mode="rms", in_loop_ola=overlap, per_section_monotonic=overlap)
    _check_playback(tmp_path, y, sr)


def test_a_packed_stems_run_plays_back_the_shipped_mix(tmp_path) -> None:
    y, sr = sf.read("data/output/_fixtures/stem_drums.wav")
    y = y[: int(2.0 * sr)]
    run_stems_res_loop(y, tmp_path, stems_mode="none", sr=sr, max_duration=2.0, window_s=1.0,
                       iterations=1, workers=1, energy_parity=True, parity_mode="rms")
    _check_playback(tmp_path, y, sr)
