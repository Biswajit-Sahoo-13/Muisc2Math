"""Static harness checks for the browser extension.

The extension is JS, so the pytest suite cannot execute it - but the
contract between the extension and the engine CAN be pinned: the manifest
must stay loadable, every file it references must exist, and the popup
must talk to the endpoints the server actually serves. When node is
available (developer machines), the JS is syntax-checked too.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

EXT = Path(__file__).resolve().parents[1] / "extension"


def _manifest():
    return json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))


def test_manifest_is_loadable_mv3():
    m = _manifest()
    assert m["manifest_version"] == 3
    assert "tabCapture" in m["permissions"]
    assert "storage" in m["permissions"]
    hosts = " ".join(m.get("host_permissions", []))
    assert "127.0.0.1" in hosts and "localhost" in hosts
    # Every file the manifest references exists.
    assert (EXT / m["action"]["default_popup"]).exists()
    for size, rel in m.get("icons", {}).items():
        assert (EXT / rel).exists(), f"icon {size} missing: {rel}"


def test_popup_references_resolve():
    html = (EXT / "popup.html").read_text(encoding="utf-8")
    for rel in ("popup.js", "popup.css", "wav.js"):
        assert f'src="{rel}"' in html or f'href="{rel}"' in html, rel
        assert (EXT / rel).exists()


def test_popup_talks_to_the_real_endpoints():
    js = (EXT / "popup.js").read_text(encoding="utf-8")
    # The wire contract: both endpoints the server serves, and the preset
    # param (the registry is the source of preset truth, not the popup).
    assert "/api/health" in js
    assert "/api/presets" in js
    assert "/api/recreate" in js
    assert "preset:" in js
    # The recorded-flag contract (see extension/README troubleshooting).
    assert "tab_capture.webm" in js


def test_wav_encoder_header_contract():
    js = (EXT / "wav.js").read_text(encoding="utf-8")
    # The upload format is pinned: mono PCM16, RIFF/WAVE - the same bytes
    # the fixtures use (cross-checked bit-exactly by selftest.cjs).
    for needle in ('ascii(0, "RIFF")', '"WAVE"', "0x8000", "0x7fff"):
        assert needle in js, needle


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_parses_when_node_available():
    for rel in ("popup.js", "wav.js"):
        subprocess.run(
            ["node", "--check", str(EXT / rel)],
            check=True, capture_output=True,
        )


def test_fallback_presets_stay_in_sync_with_the_registry():
    """The popup's offline fallback must not drift from src/res_presets.py.

    A registry-only preset missing from the fallback silently loses the
    user's saved selection while the server is offline; a stale label is
    the first step of that drift. Keys must exist in the registry and
    labels must match it exactly.
    """
    import re

    from src.res_presets import PRESETS

    js = (EXT / "popup.js").read_text(encoding="utf-8")
    block = re.search(r"FALLBACK_PRESETS = \[(.*?)\];", js, re.S).group(1)
    pairs = re.findall(r'\["(\w+)",\s*"([^"]+)"\]', block)
    assert pairs, "could not parse FALLBACK_PRESETS"
    for key, label in pairs:
        assert key in PRESETS, f"fallback preset {key!r} is not in the registry"
        assert PRESETS[key]["label"] == label, (
            f"fallback label for {key!r} drifted: {label!r} != "
            f"{PRESETS[key]['label']!r}"
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_wav_selftest_passes_when_node_available():
    subprocess.run(
        ["node", str(EXT / "selftest.cjs")],
        check=True, capture_output=True, cwd=str(EXT.parents[0]),
    )
    # The REAL round-trip selftest.cjs's header promises: read the WAV back
    # with Python's wave module and verify the samples numerically (the
    # 0.5-amplitude 440 Hz sine, within one 16-bit LSB).
    import math
    import struct
    import wave as wav_mod

    out = EXT.parents[0] / "out" / "_wav_selftest.wav"
    with wav_mod.open(str(out)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 22050)
        n = w.getnframes()
        pcm = struct.unpack(f"<{n}h", w.readframes(n))
    assert n == 2205
    worst = 0
    for i, v in enumerate(pcm):
        ref = 0.5 * math.sin(2 * math.pi * 440 * i / 22050)
        ref_pcm = int(ref * 0x8000) if ref < 0 else int(ref * 0x7fff)
        worst = max(worst, abs(v - ref_pcm))
    assert worst <= 1, f"samples deviate by {worst} LSBs from the reference"
