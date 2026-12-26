"""Regression tests for the four-stem partition in res_evidence.separate_stems.

The native fallback derived "other" as ``y_mid_high - (yh + yp)``. librosa's HPSS
uses soft masks whose two outputs sum back to the input, so that expression is
identically zero: the "other" stem was empty in every run, on every input, and
the downstream loop silently skipped it as an empty-energy stem.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pytest

from src.analysis import hpss
from src.res_evidence import separate_stems

SR = 22050


def _test_signal(dur: float = 3.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    rng = np.random.default_rng(0)
    return (
        0.60 * np.sin(2 * np.pi * 60.0 * t)          # bass
        + 0.40 * np.sin(2 * np.pi * 440.0 * t)        # vocal-range harmonic
        + 0.20 * np.sin(2 * np.pi * 6000.0 * t)       # air / sibilance region
        + 0.02 * rng.standard_normal(len(t))          # percussive-ish noise
    )


class TestPartitionOfUnity:
    def test_stems_sum_to_input(self):
        y = _test_signal()
        s = separate_stems(y, SR, mode="native")
        assert float(np.max(np.abs(sum(s.values()) - y))) < 1e-9

    def test_all_four_stems_returned(self):
        s = separate_stems(_test_signal(), SR, mode="native")
        assert set(s) == {"bass", "drums", "vocals", "other"}

    def test_stem_lengths_match_input(self):
        y = _test_signal(2.0)
        s = separate_stems(y, SR, mode="native")
        assert all(len(v) == len(y) for v in s.values())


class TestOtherStemIsNotVacuous:
    def test_other_carries_energy(self):
        y = _test_signal()
        s = separate_stems(y, SR, mode="native")
        assert float(np.sum(s["other"] ** 2)) > 1e-9, "other stem is still empty"

    def test_other_is_not_the_hpss_residual(self):
        """The old expression is algebraically zero; assert it stays that way."""
        import librosa

        y = _test_signal()
        s = separate_stems(y, SR, mode="native")
        mid = y - s["bass"]
        yh, yp = librosa.effects.hpss(mid)
        assert float(np.max(np.abs(mid - (yh + yp)))) < 1e-9

    def test_bass_holds_low_frequencies(self):
        y = _test_signal()
        s = separate_stems(y, SR, mode="native")
        assert float(np.sqrt(np.mean(s["bass"] ** 2))) > 0.1

    def test_vocals_vocal_band_is_populated(self):
        y = _test_signal()
        s = separate_stems(y, SR, mode="native")
        assert float(np.sum(s["vocals"] ** 2)) > 1e-9

    def test_short_input_does_not_raise(self):
        y = _test_signal(0.05)
        s = separate_stems(y, SR, mode="native")
        assert set(s) == {"bass", "drums", "vocals", "other"}

    def test_silence_input_produces_silent_stems(self):
        y = np.zeros(SR)
        s = separate_stems(y, SR, mode="native")
        assert all(float(np.max(np.abs(v))) == 0.0 for v in s.values())


class TestShortSounds:
    """D18: SciPy's median filter reads outside the data below four STFT steps.

    It crashed Python (exit code 139) in ``test_short_input_does_not_raise`` on
    GitHub's Windows machine on 2026-12-26, and only in some runs.
    """

    @pytest.mark.parametrize("n", [600, 1024, 1102, 1535, 1536, 4096])
    def test_the_filter_never_sees_fewer_than_four_steps(self, n, monkeypatch):
        steps, real = [], librosa.effects.hpss

        def spy(y, **kw):
            steps.append(librosa.stft(np.asarray(y)).shape[1])
            return real(y, **kw) if steps[-1] >= 4 else (y, np.zeros_like(y))

        monkeypatch.setattr(librosa.effects, "hpss", spy)
        y = _test_signal(1.0)[:n]
        s = separate_stems(y, SR, mode="native")
        assert bool(steps) == (n >= 1536) and min(steps, default=4) >= 4
        assert float(np.max(np.abs(sum(s.values()) - y))) < 1e-9

    def test_longer_sounds_are_split_as_before(self):
        y = _test_signal(0.5)
        for mine, theirs in zip(hpss(y), librosa.effects.hpss(y)):
            assert np.array_equal(mine, theirs)

    def test_the_engine_only_uses_the_safe_one(self):
        src = Path(__file__).resolve().parents[1] / "src"
        assert [p.name for p in src.glob("*.py") if "effects.hpss(" in p.read_text(encoding="utf-8")] == ["analysis.py"]
