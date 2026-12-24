"""TDD suite for M2 precision & runtime upgrades (F4, F5, F6, F7, F9)."""

from __future__ import annotations

import numpy as np

SR = 22050


def test_dedupe_preserves_broadband_noise_partials_without_frequency():
    """Exciter filtered_noise partials omit 'frequency' and must never KeyError in _dedupe."""
    from src.res_bank import _dedupe

    noise_p = {
        "model": "filtered_noise",
        "amplitude": 0.12,
        "seed": 7,
        "band_centers": [200.0, 2000.0, 6000.0],
        "band_mags": [0.2, 0.5, 0.8],
        "envelope_decay": 40.0,
        "envelope_t0": 0.1,
        "start_time": 0.1,
        "end_time": 0.15,
    }
    tonal_dup = {"model": "damped", "frequency": 440.5, "amplitude": 0.2}
    kept = _dedupe([tonal_dup, noise_p], [440.0])
    assert kept == [noise_p]


def test_section_update_polish_optimizes_decay_at_refined_frequency():
    """F4: With polish=True, decay optimization must evaluate at f_refined (not stale f0)."""
    from src.res_loop import _section_update
    from src.res_synthesis import _render_partial

    dur = 1.2
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    true_f = 441.4  # +1.4 Hz off initial f0; at 1.2s this dephases strongly if lam uses f0
    true_lam = 4.2
    y_sec = 0.6 * np.exp(-true_lam * t) * np.cos(2.0 * np.pi * true_f * t - 0.3)

    p = {
        "model": "damped",
        "frequency": 440.0,
        "amplitude": 0.45,
        "phase": 0.0,
        "envelope_decay": 1.0,
        "envelope_t0": 0.0,
        "start_time": 0.0,
        "end_time": dur,
    }
    partials = [p]
    _section_update(y_sec, partials, SR, polish=True)
    # Without refining decay at f_refined, lam stays far from 4.2 because 440 Hz dephases against 441.4 Hz
    assert abs(partials[0]["frequency"] - true_f) < 0.15
    assert abs(partials[0]["envelope_decay"] - true_lam) < 0.45
    corr = float(np.corrcoef(y_sec, _render_partial(partials[0], n, SR))[0, 1])
    assert corr >= 0.995


def test_section_update_polish_subhz_glide_refit():
    """F4: With polish=True, glide lifting refines fractional Hz offsets (< 0.2 Hz)."""
    from src.res_loop import _section_update
    from src.res_synthesis import _render_partial

    dur = 1.5
    n = int(dur * SR)
    f_t = np.linspace(300.0, 340.0, n)
    phi_int = 2.0 * np.pi * np.cumsum(f_t) / SR
    y_sec = 0.4 * np.cos(phi_int - 0.4)

    t_knots = np.linspace(0.0, dur, 16)
    # Offset trajectory by +0.45 Hz: integer df step (-2,-1,0,1,2) cannot lock phase across 1.5s
    f_knots = np.linspace(300.45, 340.45, 16)
    glide_p = {
        "model": "glide",
        "frequency": 320.45,
        "phase_ref_hz": 320.45,
        "amplitude": 0.25,
        "phase": 0.0,
        "envelope_decay": 0.0,
        "envelope_t0": 0.0,
        "projection_gain": 1.0,
        "start_time": 0.0,
        "end_time": dur,
        "trajectory": {
            "t": t_knots.tolist(),
            "f_hz": f_knots.tolist(),
            "a": np.ones(16).tolist(),
        },
    }
    partials = [glide_p]
    _section_update(y_sec, partials, SR, polish=True)
    recon = _render_partial(partials[0], n, SR)
    corr = float(np.corrcoef(y_sec, recon)[0, 1])
    assert corr >= 0.99


def test_varpro_refines_colliding_beating_cluster_within_tight_nfev():
    """F5: Golub-Pereyra VarPro (2K over f, lam) decouples a 3-partial beating cluster in <=16 nfev."""
    from src.res_loop import refine_section_parameters
    from src.res_synthesis import _render_partial

    dur = 1.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    y_sec = (
        0.55 * np.exp(-3.0 * t) * np.cos(2.0 * np.pi * 440.0 * t - 0.9)
        + 0.40 * np.exp(-1.2 * t) * np.cos(2.0 * np.pi * 441.9 * t + 1.4)
        + 0.30 * np.exp(-2.0 * t) * np.cos(2.0 * np.pi * 443.8 * t - 2.1)
    )

    # Initial phases/amps/decays wrong and +0.6..-0.6 Hz offset; 4K TRF has dim=12 (13 nfev per jac!)
    partials = [
        {
            "model": "damped",
            "frequency": 440.6,
            "amplitude": 0.05,
            "phase": 0.0,
            "envelope_decay": 0.5,
            "envelope_t0": 0.0,
        },
        {
            "model": "damped",
            "frequency": 441.3,
            "amplitude": 0.05,
            "phase": 0.0,
            "envelope_decay": 4.0,
            "envelope_t0": 0.0,
        },
        {
            "model": "damped",
            "frequency": 444.4,
            "amplitude": 0.05,
            "phase": 0.0,
            "envelope_decay": 0.3,
            "envelope_t0": 0.0,
        },
    ]
    refined = refine_section_parameters(y_sec, partials, SR, max_nfev=16)
    assert refined == 3
    recon = sum(_render_partial(p, n, SR) for p in partials)
    corr = float(np.corrcoef(y_sec, recon)[0, 1])
    assert corr >= 0.985
    freqs = sorted(p["frequency"] for p in partials)
    assert abs(freqs[0] - 440.0) < 0.25
    assert abs(freqs[1] - 441.9) < 0.25
    assert abs(freqs[2] - 443.8) < 0.25


def test_true_two_block_ola_smooths_waveform_boundary_without_dc_flatline():
    """F6: overlap_ola=True blends prev & curr analytic waveforms (no flat prev_val hold)."""
    from src.res_loop import render_ledger

    n = SR * 2  # 2.0s across two 1.0s sections
    t = np.arange(n, dtype=np.float64) / SR
    target = 0.8 * np.cos(2.0 * np.pi * 120.0 * t)
    # Section 1 has pi/2 phase error at boundary -> large jump without OLA
    ledger = {
        "schema": "res/1.1",
        "sample_rate": SR,
        "duration": 2.0,
        "n_samples": n,
        "stft_half_window_s": 0.0,
        "sections": [
            {
                "start": 0.0, "end": 1.0, "start_sample": 0, "end_sample": SR,
                "partials": [{"model": "constant", "frequency": 120.0, "amplitude": 0.8, "phase": 0.0, "envelope_decay": 0.0, "envelope_t0": 0.0}],
            },
            {
                "start": 1.0, "end": 2.0, "start_sample": SR, "end_sample": n,
                "partials": [{"model": "constant", "frequency": 120.0, "amplitude": 0.8, "phase": 1.5, "envelope_decay": 0.0, "envelope_t0": 1.0}],
            },
        ],
    }
    raw = render_ledger(ledger, n, ola=False)
    blended = render_ledger(ledger, n, ola=True, overlap_ola=True)
    raw_jump = float(np.max(np.abs(np.diff(raw[SR - 20 : SR + 20]))))
    ola_jump = float(np.max(np.abs(np.diff(blended[SR - 20 : SR + 20]))))
    # OLA boundary step must be tiny (continuous smooth blend, no jump step)
    assert ola_jump < raw_jump * 0.35
    # Verify non-DC-flatline: midpoint energy over crossfade band matches oscillating wave
    xf_mid = blended[SR - 60 : SR + 60]
    assert float(np.std(xf_mid)) > 0.25 * float(np.std(target[:120]))


def test_per_section_monotonic_keeps_section_gain_independently(tmp_path, monkeypatch):
    """F6: per_section_monotonic=True keeps an improved section even when another section degrades."""
    from src import res_loop

    n = SR * 2
    t = np.arange(n, dtype=np.float64) / SR
    y = np.concatenate([
        0.7 * np.cos(2.0 * np.pi * 200.8 * t[:SR]),
        0.7 * np.cos(2.0 * np.pi * 300.0 * t[:SR]),
    ])

    def _base_ledger():
        return {
            "schema": "res/1.1",
            "source": "mono_test.wav",
            "sample_rate": SR,
            "duration": 2.0,
            "n_samples": n,
            "window_s": 1.0,
            "stft_half_window_s": 0.0,
            "sections": [
                {
                    "start": 0.0, "end": 1.0, "start_sample": 0, "end_sample": SR,
                    "partials": [{"model": "constant", "frequency": 200.0, "amplitude": 0.5, "phase": 0.0, "envelope_decay": 0.0, "envelope_t0": 0.0}],
                    "hypothesis_bank": [],
                    "metrics": {"correlation": 0.5, "snr_db": 0.0, "log_spectral_distance_db": 10.0, "seg_snr_db": 0.0, "onset_corr": 0.0},
                },
                {
                    "start": 1.0, "end": 2.0, "start_sample": SR, "end_sample": n,
                    "partials": [{"model": "constant", "frequency": 300.0, "amplitude": 0.7, "phase": 0.0, "envelope_decay": 0.0, "envelope_t0": 1.0}],
                    "hypothesis_bank": [],
                    "metrics": {"correlation": 0.999, "snr_db": 30.0, "log_spectral_distance_db": 0.5, "seg_snr_db": 20.0, "onset_corr": 0.9},
                },
            ],
        }

    orig_task = res_loop._process_section_task

    def _sabotage_sec1(args):
        sec, y_sec, sr, w_start, st_hw, bank, lane, *rest = args
        if w_start >= SR:
            # Return a degraded section 1 (noise added) that pulls global score down
            bad_sec = dict(sec)
            bad_sec["partials"] = [{"model": "constant", "frequency": 950.0, "amplitude": 2.0, "phase": 0.0, "envelope_decay": 0.0, "envelope_t0": 1.0}]
            bad_mix = 2.0 * np.cos(2.0 * np.pi * 950.0 * (np.arange(len(y_sec)) / sr))
            bad_sec["metrics"] = {"correlation": -0.1, "snr_db": -10.0, "log_spectral_distance_db": 30.0, "seg_snr_db": -10.0, "onset_corr": 0.0}
            return bad_sec, [], bad_mix
        return orig_task(args)

    monkeypatch.setattr(res_loop, "_process_section_task", _sabotage_sec1)
    # Without per_section_monotonic, global rollback discards Section 0's improvement too
    out_global = res_loop.run_loop(
        _base_ledger(), y, tmp_path / "g", iterations=1, bank=False, workers=1, polish=True,
        per_section_monotonic=False,
    )
    out_mono = res_loop.run_loop(
        _base_ledger(), y, tmp_path / "m", iterations=1, bank=False, workers=1, polish=True,
        per_section_monotonic=True, in_loop_ola=True,
    )
    assert out_mono["sections"][0]["metrics"]["correlation"] > 0.99
    assert out_mono["best"]["correlation"] > out_global["best"]["correlation"] + 0.10


def test_class_b_onset_aligned_recovers_quarter_section_note_t0():
    """F7: Onset-aligned Class B finds notes starting between (sec_start, t_mid)."""
    from src.res_bank import harmonic_string_hypothesis

    dur = 2.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    t_onset = 0.42  # neither 0.0 nor t_mid (1.0)!
    y = np.zeros(n, dtype=np.float64)
    mask = t >= t_onset
    for m in range(1, 6):
        y[mask] += (0.35 / m) * np.exp(-2.2 * (t[mask] - t_onset)) * np.cos(
            2.0 * np.pi * (185.0 * m) * t[mask] - 0.3 * m
        )
    vari = harmonic_string_hypothesis(y, SR, 0, 0.02, 185.0, lam_hint=2.0, onset_align=True)
    assert vari.partials
    assert abs(vari.t0 - t_onset) <= 0.04


def test_percussive_bundle_interpolates_off_bin_mode_frequency():
    """F7: Parabolic interpolation in percussive_bundle removes coarse ~16 Hz bin quantization."""
    from src.res_bank import percussive_bundle

    dur = 1.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    hit_t = 0.20
    hit_samp = int(hit_t * SR)
    y = np.zeros(n, dtype=np.float64)
    th = t[hit_samp : hit_samp + int(0.15 * SR)] - hit_t
    # 191.5 Hz sits right between 183.7 Hz and 200.4 Hz on a 1323-sample (60ms) FFT grid
    y[hit_samp : hit_samp + th.size] = 0.8 * np.exp(-32.0 * th) * np.sin(2.0 * np.pi * 191.5 * th)

    vari = percussive_bundle(y, SR, 0, 0.008, hit_samp)
    assert vari.partials
    f_est = min((abs(float(p["frequency"]) - 191.5), float(p["frequency"])) for p in vari.partials)[1]
    assert abs(f_est - 191.5) <= 4.0


def test_perceptual_mrstft_db_emphasizes_audible_midband_and_stays_in_extras():
    """F9: perceptual_mrstft_db weights A/Mel sensitivity while keeping mrstft_db intact."""
    from src.residual import compute_error_metrics, perceptual_mrstft_db

    sr44 = 44100
    n = sr44
    t = np.arange(n, dtype=np.float64) / sr44
    base = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    assert perceptual_mrstft_db(base, base, sr44) == 0.0

    # Inject equal-amplitude errors: 2 kHz (peak ear sensitivity) vs 18.5 kHz (near ultrasonic roll-off)
    err_mid = base + 0.08 * np.sin(2.0 * np.pi * 2000.0 * t)
    err_top = base + 0.08 * np.sin(2.0 * np.pi * 18500.0 * t)
    d_mid = perceptual_mrstft_db(base, err_mid, sr44)
    d_top = perceptual_mrstft_db(base, err_top, sr44)
    assert d_mid > d_top > 0.0

    metrics = compute_error_metrics(base, err_mid, sr=sr44, extras=True)
    assert "mrstft_db" in metrics
    assert "perceptual_mrstft_db" in metrics
    assert metrics["perceptual_mrstft_db"] == d_mid




