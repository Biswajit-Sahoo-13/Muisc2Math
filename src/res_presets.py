"""The engine preset registry: one definition of the flag contract.

Adding an engine flag used to mean editing four files (res_ui's params,
res_server's defaults table, the popup's PRESETS, the e2e script's
PRESETS) with nothing keeping the copies honest — a typo in any copy was a
silently wrong engine run. The registry is the single source: presets as
plain engine kwargs, one place for clamps, served to every adapter via
``GET /api/presets`` so the popup renders its preset list as data.

An engine flag joins the contract in exactly two places now: the engine
path parameter itself, and one entry here.
"""

from __future__ import annotations

from typing import Any, Dict

# Preset fields are engine kwargs (they map 1:1 onto run_res_payload /
# run_loop options). ``label`` is display text for clients.
PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "label": "Fast (2 iterations)",
        "iterations": 2,
        "enable_noise": False,
        "spectral_lane": False,
        "parity_mode": "ls",
        "polish": False,
        "mrstft_lane": False,
        "joint_refine": False,
        "stem_mode": "none",
    },
    "standard": {
        "label": "Standard (6, noise + lane + loudness parity)",
        "iterations": 6,
        "enable_noise": True,
        "spectral_lane": True,
        "parity_mode": "rms",
        "polish": False,
        "mrstft_lane": False,
        "joint_refine": False,
        "stem_mode": "none",
    },
    "full": {
        "label": "Full (8, + polish + MR-STFT lane + TRF)",
        "iterations": 8,
        "enable_noise": True,
        "spectral_lane": True,
        "parity_mode": "rms",
        "polish": True,
        "mrstft_lane": True,
        "joint_refine": True,
        "stem_mode": "none",
    },
    "full-stems": {
        "label": "Full + Demucs stems (slow, best)",
        "iterations": 6,
        "enable_noise": True,
        "spectral_lane": True,
        "parity_mode": "rms",
        "polish": True,
        "mrstft_lane": True,
        "joint_refine": True,
        "stem_mode": "auto",
    },
}

DEFAULT_PRESET = "standard"

# The two user-facing reconstruction modes (F9). These are NOT engine
# presets: they select the recipe family for ``extract_song_graphs`` / the
# graphs API, while the presets above stay the flag contract for the RES
# loop. Keeping them separate preserves the historical preset registry
# (fast/standard/full/full-stems) byte-for-byte for existing clients while
# publishing the Practical vs Research choice through /api/presets.
MODES: Dict[str, Dict[str, Any]] = {
    "practical": {
        "label": "Practical (interactive, ~10-35s for 8s)",
        "preset": "standard",
        "sr": 22050,
        "f_zp": 2,
        "iterations": 3,
        "exciter": False,
        "varpro": True,
        "exact_codec": False,
    },
    "research": {
        "label": "Research (offline maximum fidelity)",
        "preset": "full",
        "sr": 22050,
        "f_zp": 4,
        "iterations": 8,
        "exciter": True,
        "varpro": True,
        "exact_codec": False,
    },
}
DEFAULT_MODE = "practical"

_STEM_MODES = ("none", "auto", "demucs")
_PARITY_MODES = ("ls", "rms")


def preset_names() -> list:
    return list(PRESETS)


def public_registry() -> Dict[str, Any]:
    """The wire form served at ``GET /api/presets``."""
    return {
        "ok": True,
        "default": DEFAULT_PRESET,
        "presets": PRESETS,
        "modes": MODES,
        "default_mode": DEFAULT_MODE,
    }


def _coerce_bool(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def resolve(preset: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """One preset's engine kwargs, with explicit overrides applied on top.

    ``overrides`` come from query params / CLI flags and always win. Every
    value is validated here, so adapters can pass user input straight
    through. Unknown presets raise ``ValueError`` — silently falling back
    would run the wrong engine configuration under the right name.
    """
    key = preset if preset in PRESETS else None
    if key is None:
        raise ValueError(
            f"unknown preset {preset!r} (known: {', '.join(PRESETS)})"
        )
    out: Dict[str, Any] = {k: v for k, v in PRESETS[key].items() if k != "label"}
    for name, value in (overrides or {}).items():
        if value is None or name not in out:
            continue
        if name in ("enable_noise", "spectral_lane", "polish", "mrstft_lane",
                    "joint_refine"):
            out[name] = _coerce_bool(value)
        elif name == "iterations":
            out["iterations"] = int(max(1.0, min(12.0, float(value))))
        elif name == "parity_mode":
            if value not in _PARITY_MODES:
                raise ValueError(f"bad parity mode {value!r} (ls or rms)")
            out["parity_mode"] = value
        elif name == "stem_mode":
            if value not in _STEM_MODES:
                raise ValueError(
                    f"bad stems mode {value!r} ({'/'.join(_STEM_MODES)})"
                )
            out["stem_mode"] = value
        else:
            # Not an overrideable field here (duration/name/audio are
            # request fields, not engine flags) - ignore rather than smuggle
            # unknown kwargs into the engine call.
            continue
    return out
