"""The preset registry: one definition of the flag contract.

The anti-drift tests live here: every registry field must be a real
parameter of the engine path (so a renamed engine flag fails here, not as
a silently ignored query param), and the CLI's --preset materialization
must honour user flags over preset values over engine defaults.
"""

from __future__ import annotations

import inspect

import pytest

from src.res_presets import (
    DEFAULT_PRESET,
    PRESETS,
    preset_names,
    public_registry,
    resolve,
)
from src.res_ui import run_res_payload

_FIELDS = {
    "iterations", "enable_noise", "spectral_lane", "parity_mode",
    "polish", "mrstft_lane", "joint_refine", "stem_mode",
}


def test_registry_shape():
    assert preset_names() == ["fast", "standard", "full", "full-stems"]
    assert DEFAULT_PRESET in PRESETS
    for name, preset in PRESETS.items():
        assert preset["label"], f"{name} needs a display label"
        assert set(preset) - {"label"} == _FIELDS, name
    # The flagship recipe keeps its measured shape.
    fs = PRESETS["full-stems"]
    assert fs["stem_mode"] == "auto" and fs["polish"] and fs["joint_refine"]
    assert PRESETS["standard"]["parity_mode"] == "rms"


def test_every_field_is_a_real_engine_parameter():
    """A registry key that no engine function accepts is a silent no-op."""
    params = set(inspect.signature(run_res_payload).parameters)
    for name, preset in PRESETS.items():
        for field in preset:
            if field == "label":
                continue
            assert field in params, (
                f"preset {name!r} field {field!r} is not a "
                f"run_res_payload parameter"
            )


def test_resolve_validates_and_overrides():
    base = resolve("standard")
    assert base["iterations"] == 6 and base["stem_mode"] == "none"

    # Explicit overrides win, values coerce and clamp. Override keys are
    # the ENGINE field names (the server maps the legacy query names).
    o = resolve("fast", {"iterations": "99", "enable_noise": "1",
                         "parity_mode": "rms"})
    assert o["iterations"] == 12
    assert o["enable_noise"] is True
    assert o["parity_mode"] == "rms"

    # Junk fails loudly instead of silently running the wrong config.
    with pytest.raises(ValueError):
        resolve("bogus")
    with pytest.raises(ValueError):
        resolve("standard", {"parity_mode": "junk"})
    with pytest.raises(ValueError):
        resolve("standard", {"stem_mode": "everything"})

    # Non-engine keys are ignored, never smuggled into the engine call.
    o = resolve("fast", {"duration": "5", "name": "x.wav", "evil": "1"})
    assert "duration" not in o and "name" not in o and "evil" not in o


def test_public_registry_wire_form():
    reg = public_registry()
    assert reg["ok"] is True and reg["default"] == DEFAULT_PRESET
    assert reg["presets"] is PRESETS


def test_cli_preset_materialization():
    """--preset fills only flags the user left unset."""
    import argparse

    from main import _apply_res_preset

    def make_args(**over):
        base = {
            "preset": None, "iterations": None, "noise": None,
            "spectral_lane": None, "joint_refine": None, "polish": None,
            "mrstft_lane": None, "energy_parity": None, "parity_mode": None,
            "stems": None,
        }
        base.update(over)
        return argparse.Namespace(**base)

    # No preset: the historical engine defaults come back exactly.
    a = _apply_res_preset(make_args())
    assert (a.iterations, a.noise, a.spectral_lane, a.parity_mode) == (
        6, False, False, "ls",
    )
    assert a.stems is None

    # Preset fills everything untouched...
    a = _apply_res_preset(make_args(preset="full-stems"))
    assert a.iterations == 6 and a.polish is True and a.stems == "auto"
    assert a.parity_mode == "rms" and a.joint_refine is True

    # ...but a flag the user passed explicitly still wins.
    a = _apply_res_preset(make_args(preset="full-stems", polish=None,
                                    iterations=3, spectral_lane=False))
    assert a.iterations == 3 and a.spectral_lane is False and a.polish is True

    # A bad preset exits with a clean usage error, not a traceback.
    with pytest.raises(SystemExit):
        _apply_res_preset(make_args(preset="nope"))
