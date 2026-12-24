"""Song Recreation Engine: Reconstructing full songs into Math-DAW equation tracks.

Analyzes an input audio track (such as 'Metre - Lost.mp3'), extracts the musical tempo,
scale, and stems, fits the winning acoustic formula families from FORMULA_BANK to each
instrument layer, and renders a complete multi-track mathematical reproduction.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt

from src.math_track_engine import Project, Track
from src.beat_detection import detect_beats


def analyze_song_structure(
    file_path: Union[str, Path],
    max_duration: float = 64.0,
    sr: int = 44100,
) -> Dict[str, Any]:
    """Extracts tempo, beat grid, key profile, and stem envelopes from a song."""
    y, _ = librosa.load(str(file_path), sr=sr, duration=max_duration, mono=True)
    duration = float(len(y) / sr)

    # 1. Tempo & Beats (spectral-flux multi-band detector)
    beat_info = detect_beats(y, sr=sr)
    tempo = float(beat_info["tempo"])
    beat_times = beat_info["beat_times"]

    # 2. Chroma / Key Profile
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    chroma_mean = np.mean(chroma, axis=1)
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    key_root = note_names[int(np.argmax(chroma_mean))]

    # 3. Harmonic / Percussive Energy
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_rms = float(np.mean(y_harm ** 2))
    perc_rms = float(np.mean(y_perc ** 2))

    return {
        "audio": y,
        "harmonic": y_harm,
        "percussive": y_perc,
        "sr": sr,
        "duration": duration,
        "tempo": round(tempo, 2),
        "key_root": key_root,
        "beat_times": beat_times,
        "harm_energy": round(harm_rms, 6),
        "perc_energy": round(perc_rms, 6),
    }


def build_recreated_project_for_metre_lost(
    bpm: float = 118.0,
    duration: float = 16.0,
    sr: int = 44100,
) -> Project:
    """Builds a multi-track Math-DAW project recreating 'Metre - Lost'.

    The song's characteristic soundscape is formed by:
    1. Sinc / Pitch-Drop Sub Kick:
       y = -1.7 + sinc(4.5*pi*((t mod 0.51)-1)) * exp(-12*u) + tanh(3.0*sin(2*pi*55*t))
    2. Deep Reese Bass (C3 - C#3 progression):
       Harmonic power saw with detuned beating:
       A * exp(-1.5*u) * sum(1/h^1.2 * sin(ph * h)) * tanh(2.0*sin(ph))
    3. Atmospheric Pad / Chord (C minor / Phrygian stack: C4, D#4, G4, A#4):
       Damped harmonic series formula with stereo shimmer:
       A * exp(-0.8*u) * (sin(ph) + 0.6*sin(2.001*ph) + 0.3*sin(3.003*ph))
    4. Lead Pluck / Arp (Melodic motif in C minor/Phrygian: C5 -> D#5 -> G5 -> C#5):
       FM Synthesis formula:
       A * exp(-4.0*u) * sin(ph + 1.8 * exp(-6.0*u) * sin(2*ph))
    5. Shaker / Hi-Hats:
       Short high-frequency clipped periodic noise pulse on offbeats.
    """

    # 16-step patterns for 1 bar (or 4 beats)
    # Kick on beats 0, 2 (or four-on-the-floor on steps 0, 4, 8, 12 in 16th notes)
    kick_pattern = [36, None, None, None, 36, None, None, None, 36, None, None, None, 36, None, None, None]

    # Bassline in C minor (C2=36, C#2=37, G1=31, D#2=39)
    bass_pattern = [36, None, 36, None, 36, None, 37, None, 36, None, 39, None, 36, None, 31, None]

    # Chords / Pad (C minor / C# suspended)
    pad_pattern = [48, None, None, None, 51, None, None, None, 55, None, None, None, 49, None, None, None]

    # Lead Pluck melody (C5, D#5, G5, F5, C#5)
    lead_pattern = [60, None, 63, None, 67, None, 65, None, 60, None, 61, None, 60, None, 58, None]

    # Hi-hats on 16th notes with velocity accent
    hat_pattern = [42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42]

    tracks = [
        Track(
            name="Sub_Kick_Transient",
            equation="g * (sinc(9.0 * (u - 0.1)) * exp(-14.0 * u) + 0.7 * exp(-8.0 * u) * sin(2.0 * pi * (52.0 * beat * u + 90.0 * beat / 28.0 * (1.0 - exp(-28.0 * u)))))",
            pattern=kick_pattern,
            steps_per_beat=4,
            gain=0.95,
            pan=0.0,
        ),
        Track(
            name="PowerSaw_Reese_Bass",
            equation="g * exp(-1.8 * u) * tanh(2.2 * (sin(ph) + 0.45 * sin(2.0 * ph) + 0.25 * sin(3.0 * ph) + 0.15 * sin(1.006 * ph)))",
            pattern=bass_pattern,
            steps_per_beat=4,
            gain=0.85,
            pan=-0.1,
        ),
        Track(
            name="Damped_Harmonic_Pad",
            equation="g * exp(-0.7 * u) * (sin(ph) + 0.5 * sin(2.0 * ph) + 0.28 * sin(3.0 * ph) + 0.15 * sin(4.0 * ph))",
            pattern=pad_pattern,
            steps_per_beat=4,
            gain=0.65,
            pan=0.3,
        ),
        Track(
            name="FM_Pluck_Lead",
            equation="g * exp(-3.8 * u) * sin(ph + 1.85 * exp(-7.0 * u) * sin(2.0 * ph))",
            pattern=lead_pattern,
            steps_per_beat=4,
            gain=0.75,
            pan=-0.2,
        ),
        Track(
            name="Perc_Hat_Pulse",
            equation="g * exp(-22.0 * u) * tanh(4.0 * rnd * sin(2.0 * pi * 8500.0 * t))",
            pattern=hat_pattern,
            steps_per_beat=4,
            gain=0.45,
            pan=0.2,
        ),
    ]

    return Project(
        name="Metre - Lost (Mathematical Recreation)",
        bpm=bpm,
        duration=duration,
        sr=sr,
        tracks=tracks,
        master_gain=0.92,
        seed=42,
    )


def recreate_and_evaluate_song(
    input_audio_path: Union[str, Path],
    output_dir: Union[str, Path],
    duration: float = 16.0,
    sr: int = 44100,
) -> Dict[str, Any]:
    """Rebuild the song from its own beat equations and compare the two.

    This used to render ``build_recreated_project_for_metre_lost`` - a fixed
    composition - at the input's tempo, whatever the input was. Every song
    came back as the same five tracks. Now the tempo, hits, pitches and
    levels are the ones measured in this song (``src/beat_equation.py``).
    """
    from src.beat_song import load_song, song_to_beat, write_song

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    y_orig, _ = load_song(input_audio_path, duration=duration, sr=sr)
    stem = Path(input_audio_path).stem
    result = song_to_beat(y_orig, sr, name=stem)
    bpm = float(result["recipe"]["bpm"])
    y_synth = result["audio"]
    files = write_song(result, out_path, stem)
    y_orig = y_orig.mean(axis=1)
    y_synth = y_synth.mean(axis=1) if y_synth.ndim == 2 else y_synth
    min_len = min(len(y_orig), len(y_synth))
    y_orig_cut = y_orig[:min_len]
    y_synth_cut = y_synth[:min_len]

    # Normalize for fair comparison
    norm_orig = y_orig_cut / (np.max(np.abs(y_orig_cut)) + 1e-12)
    norm_synth = y_synth_cut / (np.max(np.abs(y_synth_cut)) + 1e-12)

    # 4. Evaluation metrics
    # A. Normalized Pearson Correlation
    correlation = float(np.corrcoef(norm_orig, norm_synth)[0, 1])

    # B. CQT Spectral Error
    cqt_orig = np.abs(librosa.cqt(norm_orig, sr=sr, hop_length=512, n_bins=84))
    cqt_synth = np.abs(librosa.cqt(norm_synth, sr=sr, hop_length=512, n_bins=84))
    cqt_orig_norm = cqt_orig / (np.max(cqt_orig) + 1e-12)
    cqt_synth_norm = cqt_synth / (np.max(cqt_synth) + 1e-12)
    spectral_mse = float(np.mean((cqt_orig_norm - cqt_synth_norm) ** 2))

    # C. Dynamic Range / RMS
    rms_orig = float(np.sqrt(np.mean(norm_orig ** 2)))
    rms_synth = float(np.sqrt(np.mean(norm_synth ** 2)))

    # 5. Generate visual comparison plot
    plot_path = out_path / f"{stem}_comparison.png"
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)

    t_axis = np.arange(min_len) / sr
    axes[0].plot(t_axis[:sr*4], norm_orig[:sr*4], label="Original Audio (First 4s)", alpha=0.7, color="#3498db")
    axes[0].plot(t_axis[:sr*4], norm_synth[:sr*4], label="Beat equations (First 4s)", alpha=0.7, color="#e74c3c")
    axes[0].set_title(f"Waveform Comparison: Original vs Beat Equations ({bpm:g} BPM)")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    img1 = axes[1].imshow(
        librosa.amplitude_to_db(cqt_orig_norm, ref=np.max),
        aspect="auto",
        origin="lower",
        cmap="magma",
    )
    axes[1].set_title("Original Audio: Constant-Q Spectrogram (CQT)")
    axes[1].set_ylabel("CQT Bins")
    plt.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    img2 = axes[2].imshow(
        librosa.amplitude_to_db(cqt_synth_norm, ref=np.max),
        aspect="auto",
        origin="lower",
        cmap="magma",
    )
    axes[2].set_title("Beat Equations: Constant-Q Spectrogram")
    axes[2].set_ylabel("CQT Bins")
    axes[2].set_xlabel("CQT Frames")
    plt.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    plt.savefig(str(plot_path), dpi=150)
    plt.close(fig)

    return {
        "status": "success",
        "bpm": bpm,
        "duration": round(min_len / sr, 3),
        "sample_rate": sr,
        "correlation": round(correlation, 4),
        "spectral_cqt_mse": round(spectral_mse, 6),
        "rms_original": round(rms_orig, 4),
        "rms_recreated": round(rms_synth, 4),
        "report": result["report"],
        "m2m": files["m2m"],
        "page": files.get("page"),
        "recreated_wav": files["wav"],
        "comparison_plot": str(plot_path),
        "track_count": 4,
        "tracks": ["bass", "kick", "notes", "hats and texture"],
    }


# ===========================================================================
# BEAT-SYNCED MULTI-PART EQUATION & GRAPH EXTRACTOR (Retro / Funk / EDM / All)
# ===========================================================================

_GENRE_CANDIDATES: Dict[str, Dict[str, list[str]]] = {
    "retro": {
        "bass": ["retro_pulse_pwm", "soft_square_tanh", "arctan_cot_saw", "pure_sine"],
        "lead": ["retro_pulse_pwm", "soft_square_tanh", "arctan_cot_saw", "fm_synthesis_bell"],
    },
    "funk": {
        "bass": ["supersaw_reese", "harmonic_power_saw", "soft_square_tanh", "fm_synthesis_bell"],
        "lead": ["fm_synthesis_bell", "harmonic_power_saw", "soft_square_tanh", "damped_harmonic_series"],
    },
    "edm": {
        "bass": ["supersaw_reese", "arctan_cot_saw", "harmonic_power_saw", "pure_sine"],
        "lead": ["supersaw_reese", "arctan_cot_saw", "harmonic_power_saw", "fm_synthesis_bell"],
    },
    "acoustic": {
        "bass": ["pure_sine", "damped_harmonic_series", "harmonic_power_saw"],
        "lead": ["damped_harmonic_series", "fm_synthesis_bell", "pure_sine", "harmonic_power_saw"],
    },
}


def _load_audio_any(
    source: Union[str, Path, bytes, np.ndarray], sr: int, max_duration: float
) -> np.ndarray:
    """Decode path, raw WAV/audio bytes, or ndarray into mono float64 at ``sr``."""
    import io

    if isinstance(source, np.ndarray):
        y = np.asarray(source, dtype=np.float64).ravel()
        return y[: int(max_duration * sr)] if max_duration > 0 else y
    if isinstance(source, (bytes, bytearray)):
        buf = io.BytesIO(source)
        data, in_sr = sf.read(buf, dtype="float64")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if in_sr != sr and data.size > 0:
            data = librosa.resample(data, orig_sr=in_sr, target_sr=sr)
        return data[: int(max_duration * sr)] if max_duration > 0 else data
    y, _ = librosa.load(str(source), sr=sr, duration=max_duration, mono=True)
    return np.asarray(y, dtype=np.float64)


def _classify_audio_physics(y: np.ndarray, sr: int) -> tuple[float, float]:
    """Measure percussive-to-total and sub-150 Hz energy ratios for acoustic routing."""
    import librosa

    x = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 256:
        return 0.0, 0.0
    e_tot = float(np.sum(x ** 2)) + 1e-12
    try:
        _, yp = librosa.effects.hpss(x)
        perc_ratio = float(np.sum(yp ** 2)) / e_tot
    except Exception:
        perc_ratio = 0.0
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
    low_ratio = float(np.sum(spec[freqs < 150.0])) / (float(np.sum(spec)) + 1e-12)
    return perc_ratio, low_ratio


def _faithful_res_render(
    y: np.ndarray, sr: int, duration: float, mode: str, name: str,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Reconstruct ``y`` with the RES equation engine (F10).

    The beat quantizer below is still built for its graph/transport metadata,
    but the audible master is the RES loop's analytic reconstruction: damped
    cosines, glides, harmonic strings, modal percussion and filtered/LPC noise
    fitted by the coordinate lifter and hypothesis tournament. ``practical``
    is the interactive closed-form recipe; ``research`` is the offline
    maximum-fidelity recipe (more iterations, VarPro polish, MR-STFT lane).
    Both run through the same ``run_res_payload`` engine the CLI/API use, so
    the equations, renderer and referee stay in lockstep.
    """
    import io
    import tempfile
    import wave as _wave

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    # Attenuate hot masters (>0.75 peak) so PCM16 parity scaling never clips;
    # in offline research mode also lift quiet tracks so faint harmonics sit
    # well above sinusoidal_model's 0.01 amplitude threshold.
    if peak > 0.75 or (mode == "research" and peak > 1e-6):
        y_in = y * (0.75 / peak)
    else:
        y_in = y
    pcm = (np.clip(np.asarray(y_in, dtype=np.float64), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with _wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    wav_bytes = buf.getvalue()

    perc_ratio, low_ratio = _classify_audio_physics(y_in, sr)
    is_tonal_mid = (perc_ratio < 0.15) and (low_ratio < 0.35)
    is_dense_hybrid = (perc_ratio >= 0.25) and (low_ratio >= 0.35)

    if mode == "research":
        if is_tonal_mid:
            kw: Dict[str, Any] = dict(
                iterations=6, enable_noise=False, spectral_lane=False,
                parity_mode="rms", polish=True, mrstft_lane=False,
                joint_refine=True, k_notes=4, k_hits=12,
                n_fft=2048, hop_length=256, sr=int(sr),
                window_s=2.0, max_tracks=600, use_hpss=True,
                zero_pad_factor=4, use_lp=False,
                per_section_monotonic=True, in_loop_ola=True,
            )
        else:
            kw = dict(
                iterations=4, enable_noise=True, spectral_lane=False,
                parity_mode="rms", polish=True, mrstft_lane=False,
                joint_refine=True, k_notes=4, k_hits=8,
                n_fft=1024, hop_length=256, sr=int(sr),
                window_s=2.0, max_tracks=600, use_hpss=False,
                zero_pad_factor=2, use_lp=True,
                per_section_monotonic=True, in_loop_ola=True,
            )
        preset = "research"
    else:
        if is_tonal_mid:
            # Pure high-mid vocal stems (low_ratio < 0.05, low flatness) stay strict without noise
            # so sustained formants are not diluted; broadband high-frequency noise uses spectral lane;
            # smooth bass+tonal beds (low_ratio >= 0.05, perc < 0.05) converge in 3 iters (< 30s).
            has_low = low_ratio >= 0.05
            has_hf_noise = False
            if not has_low and y_in.size:
                from src.res_bank import spectral_flatness

                sfm = float(spectral_flatness(np.asarray(y_in, dtype=np.float64)))
                if sfm >= 0.00012:
                    spec_p = np.abs(np.fft.rfft(y_in)) ** 2
                    freqs_p = np.fft.rfftfreq(y_in.size, 1.0 / float(sr))
                    hi_ratio = float(np.sum(spec_p[freqs_p >= 2000.0])) / max(float(np.sum(spec_p)), 1e-12)
                    has_hf_noise = hi_ratio >= 0.018
            if has_hf_noise:
                kw = dict(
                    iterations=3, enable_noise=True, spectral_lane=True,
                    parity_mode="rms", polish=False, mrstft_lane=True,
                    joint_refine=False, k_notes=2, k_hits=4,
                    n_fft=1024, hop_length=128, sr=int(sr),
                    window_s=2.5, max_tracks=250, use_hpss=False,
                    zero_pad_factor=1, use_lp=False,
                    per_section_monotonic=True, in_loop_ola=True,
                )
            elif has_low and perc_ratio < 0.05:
                kw = dict(
                    iterations=3, enable_noise=True, spectral_lane=False,
                    parity_mode="rms", polish=True, mrstft_lane=False,
                    joint_refine=False, k_notes=2, k_hits=6,
                    n_fft=2048, hop_length=256, sr=int(sr),
                    window_s=2.5, max_tracks=300, use_hpss=True,
                    zero_pad_factor=2, use_lp=False,
                    per_section_monotonic=True, in_loop_ola=True,
                )
            else:
                kw = dict(
                    iterations=6, enable_noise=has_low, spectral_lane=False,
                    parity_mode="rms", polish=True, mrstft_lane=False,
                    joint_refine=False, k_notes=2, k_hits=12,
                    n_fft=2048, hop_length=256, sr=int(sr),
                    window_s=2.5, max_tracks=400, use_hpss=True,
                    zero_pad_factor=2 if has_low else 1, use_lp=False,
                    per_section_monotonic=True, in_loop_ola=True,
                )
        elif is_dense_hybrid:
            kw = dict(
                iterations=1, enable_noise=True, spectral_lane=False,
                parity_mode="rms", polish=False, mrstft_lane=False,
                joint_refine=False, k_notes=2, k_hits=4,
                n_fft=1024, hop_length=256, sr=int(sr),
                window_s=2.5, max_tracks=300, use_hpss=False,
                zero_pad_factor=2, use_lp=True,
                per_section_monotonic=True, in_loop_ola=True,
            )
        else:
            kw = dict(
                iterations=4, enable_noise=True, spectral_lane=False,
                parity_mode="rms", polish=True, mrstft_lane=False,
                joint_refine=False, k_notes=2, k_hits=12,
                n_fft=2048, hop_length=256, sr=int(sr),
                window_s=2.5, max_tracks=360, use_hpss=False,
                zero_pad_factor=2, use_lp=True,
                per_section_monotonic=True, in_loop_ola=True,
            )
        preset = "practical"

    from src.res_ui import run_res_payload

    root = Path(tempfile.mkdtemp(prefix="m2m_graphs_"))
    import os as _os

    prev_mode = _os.environ.get("M2M_RESEARCH_MODE", "")
    prev_erb = _os.environ.get("M2M_ERB_NOISE", "")
    prev_fn = _os.environ.get("M2M_FAITHFUL_NOISE", "")
    use_faithful_noise = not is_tonal_mid
    use_erb_noise = bool(kw.get("enable_noise", False))
    if mode == "research" and int(sr) > 24000:
        _os.environ["M2M_RESEARCH_MODE"] = "1"
    if use_erb_noise:
        _os.environ["M2M_ERB_NOISE"] = "1"
    if use_faithful_noise:
        _os.environ["M2M_FAITHFUL_NOISE"] = "1"
    try:
        payload = run_res_payload(
            wav_bytes, name, duration=float(duration), bank=True,
            energy_parity=True, progress={}, root=root, **kw,
        )
    finally:
        for k_env, prev_v, active in (
            ("M2M_RESEARCH_MODE", prev_mode, mode == "research" and int(sr) > 24000),
            ("M2M_ERB_NOISE", prev_erb, use_erb_noise),
            ("M2M_FAITHFUL_NOISE", prev_fn, use_faithful_noise),
        ):
            if not active:
                continue
            if prev_v:
                _os.environ[k_env] = prev_v
            else:
                _os.environ.pop(k_env, None)
    best_bytes = payload.get("best_bytes") or b""
    if best_bytes:
        y_master = np.asarray(_load_audio_any(best_bytes, sr, duration), dtype=np.float64)
    else:
        y_master = np.zeros_like(y)
    n = int(y.size)
    if y_master.size < n:
        y_master = np.pad(y_master, (0, n - y_master.size))
    elif y_master.size > n:
        y_master = y_master[:n]

    # The renderer's energy parity already matches loudness; guard the exact
    # sample count (a resampled decode can differ by a frame) so downstream
    # metrics compare like-for-like spans.
    rms_y = float(np.sqrt(np.mean(y ** 2)))
    rms_m = float(np.sqrt(np.mean(y_master ** 2)))
    if rms_y > 1e-9 and rms_m > 1e-9:
        y_master = y_master * (rms_y / rms_m)
    payload["_preset"] = preset
    return y_master, payload


def _waves_to_wav_b64(y: np.ndarray, sr: int) -> str:
    import base64
    import io
    import wave as _wave

    arr = np.asarray(y, dtype=np.float64)
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    if pk > 0.95:
        arr = arr * (0.92 / pk)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with _wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_faithful_graphs(
    y: np.ndarray, sr: int, duration: float, name: str,
    mode: str, preset: Optional[str],
) -> Dict[str, Any]:
    """Practical/Research fast path: RES equations only, no beat quantizer.

    The 4-role beat extraction exists for the legacy editable graph view and
    costs ~18 s on a 4 s clip. The explicit reconstruction modes are judged on
    analytic fidelity and their own runtime budget, so they skip it entirely.
    """
    import time as _time

    t_wall0 = _time.monotonic()
    from src.fidelity import compute_fidelity
    from src.residual import compute_error_metrics, onset_corr
    from src.res_synthesis import _corr

    y_master, payload = _faithful_res_render(
        y, sr, duration, mode, name
    )
    partials = _load_res_partials(payload)
    # Match both arrays onto a shared peak headroom before PCM16 export so the
    # decoded WAV pair retains identical RMS parity for external auditors.
    pk_y = float(np.max(np.abs(y))) if y.size else 0.0
    pk_m = float(np.max(np.abs(y_master))) if y_master.size else 0.0
    pk_both = max(pk_y, pk_m)
    wav_scale = (0.92 / pk_both) if pk_both > 0.95 else 1.0
    y_wav_in = y * wav_scale
    m_wav_in = y_master * wav_scale

    best = dict(payload.get("best") or {})
    fidelity = payload.get("fidelity")
    if (not isinstance(fidelity, dict)) or (pk_y > 1e-6) or (wav_scale != 1.0):
        fidelity = compute_fidelity(y_wav_in, m_wav_in, sr)
        m = compute_error_metrics(y_wav_in, m_wav_in, sr=sr, extras=True)
        best.update({
            "correlation": float(fidelity["tone_pct"] / 100.0),
            "log_spectral_distance_db": float(m["log_spectral_distance_db"]),
            "mrstft_db": float(m["mrstft_db"]),
            "band_corr": {k: float(v) for k, v in m["band_corr"].items()},
        })
    elif "mrstft_db" not in best:
        m = compute_error_metrics(y, y_master, sr=sr, extras=True)
        best.update({
            "log_spectral_distance_db": float(m["log_spectral_distance_db"]),
            "mrstft_db": float(m["mrstft_db"]),
            "band_corr": {k: float(v) for k, v in m["band_corr"].items()},
        })
    corr = float(best.get("correlation", _corr(y, y_master)))
    onset = float(best.get("onset_corr", onset_corr(y, y_master, sr)))
    preset_name = str(preset or payload.get("_preset") or mode)

    # Group the fitted analytic partials into editable role bands. The IDs
    # match the legacy graph view so a studio can render either representation.
    bands = (
        ("kick", "Low / kick (damped + filtered_noise)", 0.0, 150.0),
        ("bass", "Bass / harmonic strings", 150.0, 1200.0),
        ("lead", "Lead / glides", 1200.0, 6000.0),
        ("perc", "Air / percussive bundles + lpc_noise", 6000.0, float(sr) / 2.0),
    )
    graphs = []
    for gid, title, lo, hi in bands:
        rows = [
            p for p in partials
            if lo <= float(p.get("frequency", 0.0) or 0.0) < hi
            or (float(p.get("frequency", 0.0) or 0.0) <= 0.0
                and p.get("model") in ("filtered_noise", "lpc_noise"))
        ]
        eq = [f"y_{gid}(x) = 0"]
        for p in rows[:40]:
            f = float(p.get("frequency", 0.0) or 0.0)
            a = float(p.get("amplitude", 0.0) or 0.0)
            lam = float(p.get("envelope_decay", 0.0) or 0.0)
            t0 = float(p.get("envelope_t0", 0.0) or 0.0)
            phi = float(p.get("phase", 0.0) or 0.0)
            model = str(p.get("model") or "damped")
            eq.append(
                f"  + {a:.5f} * exp(-{lam:.4f}*(t-{t0:.4f})) * "
                f"cos(2*pi*{f:.4f}*t - {phi:.4f})   # {model}"
            )
        graphs.append({
            "id": gid, "title": title, "timbre": "res_analytic",
            "parts": rows[:40], "equation_multiline": "\n".join(eq),
            "partial_count": len(rows),
            "rms": round(float(np.sqrt(np.mean(y_master ** 2))), 5),
        })

    master_eq = (
        "y_master(x) = SUM_k A_k*exp(-lambda_k*(t-t0_k))*cos(2*pi*f_k*t - phi_k) "
        "+ glide_k(t) + harmonic_string_k(t) + percussive_bundle_k(t) "
        f"+ filtered_noise_k(t) + lpc_noise_k(t)   [{len(partials)} RES partials]"
    )
    res_sheet = str(payload.get("equations") or "").strip()
    sheet = "\n\n".join([
        f"# M2M / RES Faithful Equations ({mode}, {preset_name})",
        master_eq,
        "# Analytic partial equations (damped / constant / glide / "
        "harmonic_string / percussive_bundle / filtered_noise / lpc_noise)",
        res_sheet,
    ] + [g["equation_multiline"] for g in graphs])

    return {
        "ok": True,
        "name": name,
        "sr": sr,
        "duration": round(duration, 3),
        "bpm": 0.0,
        "beat_s": 0.0,
        "t0": 0.0,
        "genre": "auto",
        "beat_confidence": 0.0,
        "graphs": graphs,
        "master_equation": master_eq,
        "equations_text": sheet,
        "master_wav_b64": _waves_to_wav_b64(m_wav_in, sr),
        "original_wav_b64": _waves_to_wav_b64(y_wav_in, sr),
        "metrics": {
            "correlation": round(corr, 4),
            "onset_corr": round(onset, 4),
            "log_spectral_distance_db": round(float(best.get("log_spectral_distance_db", 0.0)), 3),
            "mrstft_db": round(float(best.get("mrstft_db", 0.0)), 3),
            "band_corr": {
                k: round(float(v), 4)
                for k, v in (best.get("band_corr") or {}).items()
            },
        },
        "fidelity": fidelity,
        "partials": partials,
        "mode": mode,
        "preset": preset_name,
        "equation_count": len(partials),
        "elapsed_s": round(_time.monotonic() - t_wall0, 2),
    }


def _load_res_partials(payload: Dict[str, Any]) -> list:
    """Collect the ledger's final partial dicts for the equation payload."""
    import json as _json

    partials: list = []
    ledger_path = payload.get("ledger_path")
    if not ledger_path:
        return partials
    try:
        with open(str(ledger_path), "r", encoding="utf-8") as fh:
            ledger = _json.load(fh)
        for sec in ledger.get("sections") or []:
            for p in sec.get("partials") or []:
                if isinstance(p, dict):
                    partials.append(p)
    except (OSError, ValueError):
        return []
    return partials


def _sos_band(y: np.ndarray, sr: int, lo: Optional[float], hi: Optional[float]) -> np.ndarray:
    """Zero-phase Butterworth filter (no HPSS smearing of staccato notes)."""
    import scipy.signal as sig

    if y.size < 32:
        return np.zeros_like(y)
    nyq = 0.5 * sr
    if lo is None and hi is not None:
        sos = sig.butter(4, min(hi, nyq * 0.95), btype="lowpass", fs=sr, output="sos")
    elif lo is not None and hi is None:
        sos = sig.butter(4, max(20.0, min(lo, nyq * 0.9)), btype="highpass", fs=sr, output="sos")
    elif lo is not None and hi is not None:
        w0 = max(20.0, lo)
        w1 = min(hi, nyq * 0.95)
        if w1 <= w0:
            return np.zeros_like(y)
        sos = sig.butter(4, (w0, w1), btype="bandpass", fs=sr, output="sos")
    else:
        return y.copy()
    return np.asarray(sig.sosfiltfilt(sos, y), dtype=np.float64)


def _classify_genre(
    y: np.ndarray,
    bands: Dict[str, np.ndarray],
    bpm: float,
    sr: int,
) -> str:
    """Classify signal character into retro, funk, edm, or acoustic."""
    total_e = float(np.dot(y, y)) + 1e-12
    sub_share = float(np.dot(bands["kick"], bands["kick"])) / total_e
    bass_share = float(np.dot(bands["bass"], bands["bass"])) / total_e
    perc_share = float(np.dot(bands["perc"], bands["perc"])) / total_e

    # Odd-vs-even harmonic ratio in the lead/bass band distinguishes retro square/pulse
    lead = bands["lead"]
    odd_ratio = 0.0
    if lead.size >= 1024:
        win = np.hanning(min(lead.size, 4096))
        seg = lead[: len(win)] * win
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        mask = (freqs >= 180.0) & (freqs <= 2400.0)
        if np.any(mask):
            idx = int(np.argmax(spec * mask))
            f0 = float(freqs[idx])
            if f0 > 80.0:
                df = freqs[1] - freqs[0]
                m2 = spec[min(len(spec) - 1, int(round(2.0 * f0 / df)))]
                m3 = spec[min(len(spec) - 1, int(round(3.0 * f0 / df)))]
                odd_ratio = float(m3 / (m2 + 1e-9))

    if odd_ratio > 1.35 and sub_share < 0.35:
        return "retro"
    if (sub_share > 0.24 or perc_share > 0.08) and 118.0 <= bpm <= 155.0:
        return "edm"
    if bass_share > 0.22 and 92.0 <= bpm <= 122.0:
        return "funk"
    if perc_share > 0.05 or sub_share > 0.18:
        return "edm"
    return "acoustic"


def _harmonic_salience_peaks(
    seg: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
    max_peaks: int = 3,
) -> list[tuple[float, float]]:
    """Find up to ``max_peaks`` harmonic fundamentals via salience + parabolic interp."""
    n = seg.size
    if n < 64:
        return []
    n_fft = max(2048, 1 << int(np.ceil(np.log2(n))))
    win = np.hanning(n)
    mag = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    df = freqs[1] - freqs[0]
    lo_i = max(1, int(np.ceil(f_lo / df)))
    hi_i = min(mag.size - 2, int(np.floor(f_hi / df)))
    if hi_i <= lo_i:
        return []

    # Harmonic sum salience prevents locking onto 2x/3x sawtooth harmonics
    sal = np.zeros_like(mag)
    for idx in range(lo_i, hi_i + 1):
        s = 0.0
        for h in range(1, 5):
            hi_bin = idx * h
            if hi_bin >= mag.size:
                break
            s += float(mag[hi_bin]) / np.sqrt(h)
        sal[idx] = s

    # Collect local maxima of salience
    cands: list[tuple[float, float]] = []
    for idx in range(lo_i + 1, hi_i):
        if sal[idx] > sal[idx - 1] and sal[idx] >= sal[idx + 1] and sal[idx] > 0.0:
            a, b, c = float(mag[idx - 1]), float(mag[idx]), float(mag[idx + 1])
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            f_est = float(freqs[idx] + delta * df)
            cands.append((float(sal[idx]), f_est))

    if not cands:
        idx = lo_i + int(np.argmax(sal[lo_i : hi_i + 1]))
        return [(float(freqs[idx]), 1.0)]

    cands.sort(key=lambda x: x[0], reverse=True)
    top_sal = cands[0][0]
    chosen: list[tuple[float, float]] = []
    for sc, f_est in cands:
        if sc < 0.28 * top_sal:
            break
        # Reject pure integer multiples/subharmonics of already picked stronger voice
        is_harm = False
        for _, f_prev in chosen:
            ratio = max(f_est, f_prev) / max(1e-6, min(f_est, f_prev))
            if abs(ratio - round(ratio)) < 0.04 and round(ratio) in (1, 2, 3, 4):
                is_harm = True
                break
            if abs(1200.0 * np.log2(f_est / max(1e-6, f_prev))) < 140.0:
                is_harm = True
                break
        if not is_harm:
            chosen.append((f_est, sc / max(top_sal, 1e-12)))
        if len(chosen) >= max_peaks:
            break
    return chosen


def _step_decay_rate(seg: np.ndarray, sr: int) -> float:
    """Estimate exponential decay lambda (1/s) inside one beat step."""
    if seg.size < 32:
        return 3.0
    half = max(16, seg.size // 2)
    r1 = float(np.sqrt(np.mean(seg[:half] ** 2)))
    r2 = float(np.sqrt(np.mean(seg[half:] ** 2)))
    dt = max(half / float(sr), 1e-3)
    if r1 <= 1e-9 or r2 <= 1e-9:
        return 6.0
    lam = float(np.log(r1 / r2) / dt)
    return float(np.clip(lam, 0.5, 35.0))


def _align_beat_anchor(y_sub: np.ndarray, sr: int, beat_s: float) -> float:
    """Pick t0 in [0, beat_s) maximizing beat-grid onset energy."""
    if y_sub.size < 64 or beat_s <= 0.05:
        return 0.0
    env = np.abs(y_sub)
    win = max(8, int(0.025 * sr))
    sm = np.convolve(env, np.ones(win) / win, mode="same")
    best_t0, best_score = 0.0, -1.0
    n_beats = max(1, int(y_sub.size / (beat_s * sr)))
    for k in range(24):
        cand = k * (beat_s / 24.0)
        score = 0.0
        for b in range(n_beats):
            idx = int(round((cand + b * beat_s) * sr))
            if 0 <= idx < sm.size:
                score += float(sm[idx])
        if score > best_score:
            best_score = score
            best_t0 = cand
    return float(best_t0)


def _format_step_condition(subdiv: int, period: int, steps: list[int]) -> str:
    """Format a compact Desmos-style modular step condition."""
    x_expr = "x" if subdiv == 1 else f"{subdiv}*x"
    if len(steps) == period:
        return "always"
    # Check if steps form a simpler arithmetic stride (e.g. every beat)
    if period > 1:
        for d in (1, 2, 4):
            if period % d == 0 and len(steps) == period // d and len({s % d for s in steps}) == 1:
                rem = steps[0] % d
                if d == 1:
                    return "always"
                return f"floor({x_expr}) mod {d} == {rem}"
    if len(steps) == 1:
        return f"floor({x_expr}) mod {period} == {steps[0]}"
    joined = ", ".join(str(s) for s in steps[:12])
    if len(steps) > 12:
        joined += ", ..."
    return f"floor({x_expr}) mod {period} in {{{joined}}}"


def _waveform_expr_pair(
    timbre: str,
    freqs: list[float],
    weights: list[float],
    amp: float,
    lam: float,
    timbre_p: float,
    step_s: float,
    sweep: float = 0.0,
    phase: float = 0.0,
) -> tuple[str, str]:
    """Return (display_formula, eval_expr) using variables (t, tau, step_s)."""
    env = f"exp(-{lam:.2f}*tau)"
    ph_s = f" - {phase:.3f}" if abs(phase) > 1e-3 else ""

    def _voice_expr(f_hz: float, w: float, is_eval: bool) -> str:
        prefix = "" if abs(w - 1.0) < 0.02 else f"{w:.2f}*"
        arg = f"2*pi*{f_hz:.2f}*t{ph_s}"
        if timbre == "edm_pitch_kick":
            sw = max(0.5, sweep)
            return f"{prefix}sin({arg} + {sw:.2f}*(1 - exp(-28*tau)))"
        if timbre == "sinc_drop":
            return f"{prefix}sinc(9*(tau/{max(step_s, 1e-3):.4f} - 0.12))"
        if timbre == "retro_pulse_pwm":
            bias = float(np.clip(timbre_p, 0.15, 0.85)) - 0.5
            return f"{prefix}tanh(4.0*(sin({arg}) - {bias:+.2f}))"
        if timbre == "soft_square_tanh":
            k = max(0.8, timbre_p * 3.0)
            return f"{prefix}tanh({k:.2f}*sin({arg}))"
        if timbre == "supersaw_reese":
            det = 1.0 + 0.004 * max(0.2, timbre_p)
            return f"{prefix}0.5*(tanh(2.5*sin({arg})) + tanh(2.5*sin(2*pi*{f_hz * det:.2f}*t{ph_s})))"
        if timbre in ("arctan_cot_saw", "rich_sawtooth_arctan"):
            if is_eval:
                return f"{prefix}(2/pi)*atan(cos(pi*{f_hz:.2f}*t - {phase*0.5:.3f})/(sin(pi*{f_hz:.2f}*t - {phase*0.5:.3f}) + 1e-6))"
            return f"{prefix}(2/pi)*arctan(cot(pi*{f_hz:.2f}*t))"
        if timbre == "harmonic_power_saw":
            p = max(0.4, timbre_p)
            return (
                f"{prefix}(sin({arg}) + {1/(2**p):.2f}*sin(2*({arg})) + {1/(3**p):.2f}*sin(3*({arg})))"
            )
        if timbre == "fm_synthesis_bell":
            mod_i = max(0.2, timbre_p * 2.2)
            return f"{prefix}sin({arg} + {mod_i:.2f}*exp(-2*{max(0.2, lam):.2f}*tau)*sin(2*({arg})))"
        if timbre == "damped_harmonic_series":
            p = max(0.5, timbre_p)
            return f"{prefix}(sin({arg}) + {1/(2**p):.2f}*sin(2.002*({arg})) + {1/(3**p):.2f}*sin(3.005*({arg})))"
        return f"{prefix}sin({arg})"

    disp_voices = " + ".join(_voice_expr(f, w, False) for f, w in zip(freqs, weights))
    eval_voices = " + ".join(_voice_expr(f, w, True) for f, w in zip(freqs, weights))
    if len(freqs) > 1:
        disp_voices = f"({disp_voices})"
        eval_voices = f"({eval_voices})"
    disp = f"{amp:.3f} * {env} * {disp_voices}"
    ev = f"{amp:.5f} * {env} * {eval_voices}"
    return disp, ev


def _render_piecewise_track(
    parts: list[Dict[str, Any]],
    t: np.ndarray,
    x: np.ndarray,
    subdiv: int,
    step_s: float,
    sr: int,
    is_perc: bool = False,
    seed: int = 7,
) -> np.ndarray:
    """Vectorized evaluation of a track's multi-part piecewise note-span equations."""
    out = np.zeros_like(t)
    if not parts:
        return out
    step_pos = subdiv * x
    step_idx = np.floor(step_pos).astype(int)
    rng = np.random.default_rng(seed)
    rnd = rng.standard_normal(t.shape)

    # Map every active span (start_step, end_step) back to its local elapsed seconds tau
    for part in parts:
        spans = part.get("spans") or [(s, s + 1) for s in part.get("steps", [])]
        mask = np.zeros(t.shape, dtype=bool)
        tau = np.zeros_like(t)
        for s0, s1 in spans:
            m_span = (step_idx >= s0) & (step_idx < s1)
            if np.any(m_span):
                mask |= m_span
                tau[m_span] = np.maximum(0.0, (step_pos[m_span] - float(s0)) * step_s)
        if not np.any(mask):
            continue
        t_m = t[mask]
        tau_m = tau[mask]
        if is_perc:
            amp = float(part["amp"])
            lam = float(part["decay"])
            f_body = float(part["f0"])
            tone_mix = float(part.get("tone_mix", 0.35))
            sig_m = amp * np.exp(-lam * tau_m) * (
                tone_mix * np.sin(2.0 * np.pi * f_body * t_m)
                + (1.0 - tone_mix) * rnd[mask]
            )
        else:
            from src.safe_eval import safe_eval

            sig_m = safe_eval(part["eval_expr"], {"t": t_m, "tau": tau_m, "x": x[mask]})
        out[mask] = sig_m
    return out


def _best_phase_align(
    y_target: np.ndarray,
    part: Dict[str, Any],
    t: np.ndarray,
    x: np.ndarray,
    subdiv: int,
    step_s: float,
    sr: int,
) -> float:
    """Estimate optimal carrier phase offset phi in [0, 2*pi) for a part."""
    f0 = float(part["f0"])
    spans = part.get("spans") or []
    if not spans or f0 <= 0.0:
        return 0.0
    step_pos = subdiv * x
    step_idx = np.floor(step_pos).astype(int)
    s0, s1 = spans[0]
    mask = (step_idx >= s0) & (step_idx < s1)
    if np.sum(mask) < 32:
        return 0.0
    t_m = t[mask]
    tau_m = np.maximum(0.0, (step_pos[mask] - float(s0)) * step_s)
    env = np.exp(-float(part["decay"]) * tau_m)
    c = env * np.sin(2.0 * np.pi * f0 * t_m)
    s = -env * np.cos(2.0 * np.pi * f0 * t_m)
    # sin(wt - phi) = sin(wt)*cos(phi) - cos(wt)*sin(phi)
    y_m = y_target[mask]
    vc = float(np.dot(y_m, c))
    vs = float(np.dot(y_m, s))
    if abs(vc) + abs(vs) <= 1e-12:
        return 0.0
    return float(np.arctan2(vs, vc) % (2.0 * np.pi))


def _format_span_condition(subdiv: int, spans: list[tuple[int, int]]) -> str:
    """Format beat-step spans into a readable Desmos piecewise condition."""
    x_expr = "x" if subdiv == 1 else f"{subdiv}*x"
    items = []
    for s0, s1 in spans[:8]:
        if s1 - s0 == 1:
            items.append(str(s0))
        else:
            items.append(f"[{s0},{s1})")
    if len(spans) > 8:
        items.append("...")
    if len(spans) == 1 and spans[0][1] - spans[0][0] == 1:
        return f"floor({x_expr}) == {spans[0][0]}"
    return f"floor({x_expr}) in {{{', '.join(items)}}}"


def extract_song_graphs(
    source: Union[str, Path, bytes, np.ndarray],
    sr: int = 22050,
    max_duration: float = 16.0,
    genre: str = "auto",
    name: str = "track",
    mode: Optional[str] = None,
    preset: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract beat-synced multi-part equations and plot-ready graphs from any song.

    Solves the retro/funk/EDM bottlenecks:
    - Uses zero-phase complementary band crossovers instead of HPSS so staccato
      arpeggios, funk bass plucks, and sweeping kicks are never stripped.
    - Applies octave-disambiguated tempo + onset-aligned beat phase tracking.
    - Merges tied notes into continuous spans so held bass/chords never stutter,
      then groups steps into compact Desmos-style piecewise equations per layer.
    """
    import base64
    import io
    import time as _time
    import wave as _wave
    from src.formula_bank import fit_best_formula_for_segment
    from src.note_layer import hz_to_note
    from src.math_track_engine import midi2freq
    from src.residual import compute_error_metrics, onset_corr
    from src.res_synthesis import _corr

    t_wall0 = _time.monotonic()
    y = _load_audio_any(source, sr=sr, max_duration=float(max_duration))
    if y.size < 256:
        raise ValueError("Audio clip is too short to analyze")
    peak_in = float(np.max(np.abs(y)))
    if peak_in <= 1e-9:
        raise ValueError("Audio clip is silent")

    duration = float(y.size / sr)
    if mode in ("practical", "research"):
        return _extract_faithful_graphs(
            y, sr, duration, name, mode, preset
        )
    beat_info = detect_beats(y, sr=sr, octave_disambiguate=True)
    bpm = float(beat_info["tempo"]) if beat_info["tempo"] > 10.0 else 120.0
    beat_s = 60.0 / bpm

    # Complementary 4-role split (zero HPSS damage to staccato retro/funk/EDM)
    y_kick = _sos_band(y, sr, None, 100.0)
    y_bass = _sos_band(y, sr, 65.0, 400.0)
    y_lead = _sos_band(y, sr, 340.0, 4400.0)
    y_perc = _sos_band(y, sr, 2400.0, None)
    bands = {"kick": y_kick, "bass": y_bass, "lead": y_lead, "perc": y_perc}

    chosen_genre = genre if genre in _GENRE_CANDIDATES else _classify_genre(y, bands, bpm, sr)
    t0 = _align_beat_anchor(y_kick + 0.5 * np.abs(y_perc), sr, beat_s)

    t = np.arange(y.size, dtype=np.float64) / sr
    x = (t - t0) / beat_s

    def _extract_tonal_layer(
        layer_id: str,
        title: str,
        y_band: np.ndarray,
        subdiv: int,
        f_lo: float,
        f_hi: float,
        max_voices: int,
        is_kick: bool = False,
    ) -> tuple[Dict[str, Any], np.ndarray]:
        step_s = beat_s / subdiv
        total_steps = max(4, min(96, int(np.ceil((duration - t0) / step_s))))
        step_rms_all = []
        raw_steps = []
        for s_i in range(total_steps):
            i0 = max(0, int(round((t0 + s_i * step_s) * sr)))
            i1 = min(y.size, int(round((t0 + (s_i + 1) * step_s) * sr)))
            seg = y_band[i0:i1]
            rms_s = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
            atk_rms = float(np.sqrt(np.mean(seg[: min(seg.size, int(0.035 * sr))] ** 2))) if seg.size else 0.0
            tail_rms = float(np.sqrt(np.mean(seg[max(0, seg.size - int(0.035 * sr)):] ** 2))) if seg.size else 0.0
            step_rms_all.append(rms_s)
            raw_steps.append((s_i, seg, rms_s, atk_rms, tail_rms))

        max_rms = max(step_rms_all) if step_rms_all else 0.0
        if max_rms <= 1e-6:
            return {
                "id": layer_id, "title": title, "timbre": "pure_sine",
                "subdiv": subdiv, "period": total_steps, "step_s": round(step_s, 6),
                "parts": [], "equation_multiline": f"y_{layer_id}(x) = 0",
                "rms": 0.0, "band_corr": 0.0,
            }, np.zeros_like(y)

        loud_idx = int(np.argmax(step_rms_all))
        loud_seg = raw_steps[loud_idx][1]
        cand_families = _GENRE_CANDIDATES.get(chosen_genre, _GENRE_CANDIDATES["edm"]).get(
            "bass" if layer_id in ("kick", "bass") else "lead",
            ["pure_sine", "harmonic_power_saw", "soft_square_tanh"],
        )

        # Pass 1: Extract raw step pitches & detect held-note ties vs re-attacks
        detected_steps: list[Optional[Dict[str, Any]]] = [None] * total_steps
        for s_i, seg, rms_s, atk_rms, tail_rms in raw_steps:
            if rms_s < 0.16 * max_rms or seg.size < 48:
                continue
            if is_kick:
                atk_n = min(seg.size, max(64, int(0.045 * sr)))
                tail_s = min(seg.size - 32, int(0.045 * sr))
                f_atk_pk = _harmonic_salience_peaks(seg[:atk_n], sr, 40.0, 180.0, 1)
                f_tail_pk = _harmonic_salience_peaks(seg[max(0, tail_s):], sr, 32.0, 115.0, 1)
                f_atk = f_atk_pk[0][0] if f_atk_pk else 90.0
                f_tail = f_tail_pk[0][0] if f_tail_pk else 52.0
                sweep = max(0.0, (f_atk - f_tail) / 14.0) if f_atk > 1.2 * f_tail else 0.0
                timbre = "edm_pitch_kick" if sweep > 0.4 else "pure_sine"
                timbre_p = max(0.5, sweep / 4.0)
                freqs = [round(f_tail, 2)]
                weights = [1.0]
                key = ("kick", round(f_tail / 6.0) * 6, "drop" if sweep > 0.4 else "sub")
                note_lbl = hz_to_note(f_tail)["note"]
                detected_steps[s_i] = {
                    "step": s_i, "freqs": freqs, "weights": weights,
                    "rms": rms_s, "atk_rms": atk_rms, "tail_rms": tail_rms,
                    "timbre": timbre, "timbre_p": timbre_p, "sweep": sweep,
                    "key": key, "note": note_lbl, "seg": seg,
                }
                continue

            pks = _harmonic_salience_peaks(seg, sr, f_lo, f_hi, max_peaks=max_voices)
            if not pks:
                continue
            snapped_freqs, snapped_midis, weights = [], [], []
            for f_raw, w in pks:
                nz = hz_to_note(f_raw)
                f_use = float(midi2freq(nz["midi"])) if abs(nz["cents"]) <= 35.0 else float(f_raw)
                snapped_freqs.append(round(f_use, 2))
                snapped_midis.append(nz["midi"] if abs(nz["cents"]) <= 35.0 else round(f_raw))
                weights.append(round(float(w), 3))
            key = tuple(snapped_midis[:2])
            note_lbl = " + ".join(hz_to_note(f)["note"] for f in snapped_freqs)
            detected_steps[s_i] = {
                "step": s_i, "freqs": snapped_freqs, "weights": weights,
                "rms": rms_s, "atk_rms": atk_rms, "tail_rms": tail_rms,
                "timbre": cand_families[0], "timbre_p": 1.2, "sweep": 0.0,
                "key": key, "note": note_lbl, "seg": seg,
            }

        # Global timbre fit on representative loudest active note
        dom_timbre = detected_steps[loud_idx]["timbre"] if detected_steps[loud_idx] else "pure_sine"
        dom_tp = detected_steps[loud_idx]["timbre_p"] if detected_steps[loud_idx] else 1.2
        if not is_kick and detected_steps[loud_idx] and loud_seg.size >= 64:
            gfit = fit_best_formula_for_segment(
                loud_seg, sr, detected_steps[loud_idx]["freqs"][0],
                candidates=cand_families, complexity_aware=True,
            )
            if gfit:
                dom_timbre = gfit["formula_type"]
                dom_tp = float(gfit["timbre_param"])

        # Pass 2: Merge held notes into continuous spans (prevents 16th-note stuttering)
        events: list[Dict[str, Any]] = []
        idx_s = 0
        while idx_s < total_steps:
            cur = detected_steps[idx_s]
            if cur is None:
                idx_s += 1
                continue
            end_s = idx_s + 1
            while end_s < total_steps:
                nxt = detected_steps[end_s]
                if nxt is None or nxt["key"] != cur["key"]:
                    break
                # Split if a fresh transient attack occurs (attack jumped > 1.65x previous tail)
                prev_tail = detected_steps[end_s - 1]["tail_rms"]
                if nxt["atk_rms"] > 1.65 * max(prev_tail, 1e-6):
                    break
                # Kicks always trigger individually on beats
                if is_kick and (end_s - idx_s) >= subdiv:
                    break
                end_s += 1
            i0 = max(0, int(round((t0 + idx_s * step_s) * sr)))
            i1 = min(y.size, int(round((t0 + end_s * step_s) * sr)))
            span_seg = y_band[i0:i1]
            span_dur = max(step_s, (end_s - idx_s) * step_s)
            lam = _step_decay_rate(span_seg, sr)
            rms_sp = float(np.sqrt(np.mean(span_seg ** 2))) if span_seg.size else cur["rms"]
            amp = float(np.sqrt(2.0) * rms_sp * np.sqrt(max(1.0, 2.0 * lam * span_dur / max(1e-3, 1.0 - np.exp(-2.0 * lam * span_dur)))))
            amp = float(np.clip(amp, 0.01, 2.8 * max_rms))
            events.append({
                "span": (idx_s, end_s),
                "steps": list(range(idx_s, end_s)),
                "freqs": cur["freqs"], "weights": cur["weights"],
                "amp": amp, "decay": lam, "sweep": cur["sweep"],
                "timbre": cur["timbre"] if is_kick else dom_timbre,
                "timbre_p": cur["timbre_p"] if is_kick else dom_tp,
                "key": cur["key"], "note": cur["note"],
            })
            idx_s = end_s

        # Group matching note events into multi-part branches (<= 14 parts)
        groups: Dict[Any, list[Dict[str, Any]]] = {}
        for ev in events:
            groups.setdefault(ev["key"], []).append(ev)

        sorted_groups = sorted(
            groups.items(),
            key=lambda kv: (-sum(it["amp"] * len(it["steps"]) for it in kv[1]), kv[1][0]["span"][0]),
        )[:14]

        parts: list[Dict[str, Any]] = []
        for _, items in sorted_groups:
            rep = items[0]
            spans_list = [it["span"] for it in items]
            steps_list = sorted({s for it in items for s in it["steps"]})
            mean_amp = float(np.mean([it["amp"] for it in items]))
            mean_lam = float(np.mean([it["decay"] for it in items]))
            mean_sweep = float(np.mean([it["sweep"] for it in items]))
            use_timbre = rep["timbre"]
            use_tp = rep["timbre_p"]
            part_stub = {
                "label": f"Part {len(parts) + 1} · {rep['note']} ({use_timbre})",
                "condition": _format_span_condition(subdiv, spans_list),
                "spans": spans_list,
                "steps": steps_list,
                "f0": rep["freqs"][0],
                "freqs": rep["freqs"],
                "weights": rep["weights"],
                "note": rep["note"],
                "amp": round(mean_amp, 4),
                "decay": round(mean_lam, 3),
                "timbre": use_timbre,
                "timbre_param": round(use_tp, 3),
                "step_s": round(step_s, 6),
                "sweep": round(mean_sweep, 3),
            }
            phi = _best_phase_align(y_band, part_stub, t, x, subdiv, step_s, sr)
            part_stub["phase"] = round(phi, 4)
            part_stub["formula"], part_stub["eval_expr"] = _waveform_expr_pair(
                use_timbre, rep["freqs"], rep["weights"],
                part_stub["amp"], part_stub["decay"], use_tp, step_s,
                sweep=mean_sweep, phase=phi,
            )
            parts.append(part_stub)

        y_render = _render_piecewise_track(parts, t, x, subdiv, step_s, sr, is_perc=False)
        # Match rendered RMS to band RMS so level balance mirrors the original recording
        rms_b = float(np.sqrt(np.mean(y_band ** 2)))
        rms_r = float(np.sqrt(np.mean(y_render ** 2)))
        if rms_r > 1e-9 and rms_b > 1e-9:
            g_cal = float(np.clip(rms_b / rms_r, 0.25, 4.0))
            if abs(g_cal - 1.0) > 0.05:
                for pt in parts:
                    pt["amp"] = round(pt["amp"] * g_cal, 4)
                    pt["formula"], pt["eval_expr"] = _waveform_expr_pair(
                        pt["timbre"], pt["freqs"], pt["weights"],
                        pt["amp"], pt["decay"], pt["timbre_param"], step_s,
                        sweep=pt["sweep"], phase=pt["phase"],
                    )
                y_render = _render_piecewise_track(parts, t, x, subdiv, step_s, sr, is_perc=False)

        eq_lines = [f"y_{layer_id}(x) = {{"]
        for pt in parts:
            eq_lines.append(f"  {pt['formula']}    if {pt['condition']}   [{pt['note']}]")
        eq_lines.append("  0    otherwise")
        eq_lines.append("}")

        return {
            "id": layer_id,
            "title": title,
            "timbre": dom_timbre,
            "subdiv": subdiv,
            "period": total_steps,
            "step_s": round(step_s, 6),
            "parts": parts,
            "equation_multiline": "\n".join(eq_lines),
            "rms": round(float(np.sqrt(np.mean(y_render ** 2))), 5),
            "band_corr": round(float(_corr(y_band, y_render)), 4),
        }, y_render

    def _extract_perc_layer() -> tuple[Dict[str, Any], np.ndarray]:
        subdiv = 4
        step_s = beat_s / subdiv
        total_steps = max(4, min(96, int(np.ceil((duration - t0) / step_s))))
        raw_p = []
        for s_i in range(total_steps):
            i0 = max(0, int(round((t0 + s_i * step_s) * sr)))
            i1 = min(y.size, int(round((t0 + (s_i + 1) * step_s) * sr)))
            seg = y_perc[i0:i1]
            rms_s = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
            raw_p.append((s_i, seg, rms_s))
        max_rms = max((r[2] for r in raw_p), default=0.0)
        if max_rms <= 1e-6:
            return {
                "id": "perc", "title": "Percussion & Hi-Hats", "timbre": "perc_burst",
                "subdiv": subdiv, "period": total_steps, "step_s": round(step_s, 6),
                "parts": [], "equation_multiline": "y_perc(x) = 0",
                "rms": 0.0, "band_corr": 0.0,
            }, np.zeros_like(y)

        buckets: Dict[str, list[Dict[str, Any]]] = {"accent": [], "hat": []}
        for s_i, seg, rms_s in raw_p:
            if rms_s < 0.20 * max_rms or seg.size < 32:
                continue
            lam = max(12.0, _step_decay_rate(seg, sr))
            cls = "accent" if rms_s >= 0.55 * max_rms else "hat"
            buckets[cls].append({
                "span": (s_i, s_i + 1), "step": s_i,
                "amp": float(rms_s * 1.6), "decay": lam,
                "f0": 4200.0 if cls == "accent" else 7600.0,
                "tone_mix": 0.30 if cls == "accent" else 0.20,
            })

        parts: list[Dict[str, Any]] = []
        for cls_name, label, items in (
            ("accent", "Snare / Crisp Accent", buckets["accent"]),
            ("hat", "Hi-Hat / Shaker Pulse", buckets["hat"]),
        ):
            if not items:
                continue
            spans_list = [it["span"] for it in items]
            steps_list = [it["step"] for it in items]
            mean_amp = float(np.mean([it["amp"] for it in items]))
            mean_lam = float(np.mean([it["decay"] for it in items]))
            f_b = items[0]["f0"]
            tm = items[0]["tone_mix"]
            cond = _format_span_condition(subdiv, spans_list)
            disp = (
                f"{mean_amp:.3f} * exp(-{mean_lam:.1f}*tau) * "
                f"({tm:.2f}*sin(2*pi*{f_b:.0f}*t) + {1-tm:.2f}*rnd)"
            )
            ev = (
                f"{mean_amp:.5f} * exp(-{mean_lam:.2f}*tau) * "
                f"({tm:.2f}*sin(2*pi*{f_b:.1f}*t) + {1-tm:.2f}*sin(12989.3*t)*cos(7823.7*t))"
            )
            parts.append({
                "label": f"Part {len(parts) + 1} · {label}",
                "condition": cond,
                "spans": spans_list,
                "steps": steps_list,
                "formula": disp,
                "eval_expr": ev,
                "f0": f_b,
                "freqs": [f_b],
                "note": "Perc",
                "amp": round(mean_amp, 4),
                "decay": round(mean_lam, 2),
                "timbre": "perc_burst",
                "tone_mix": tm,
                "step_s": round(step_s, 6),
            })

        y_render = _render_piecewise_track(parts, t, x, subdiv, step_s, sr, is_perc=True)
        rms_b = float(np.sqrt(np.mean(y_perc ** 2)))
        rms_r = float(np.sqrt(np.mean(y_render ** 2)))
        if rms_r > 1e-9 and rms_b > 1e-9:
            g_cal = float(np.clip(rms_b / rms_r, 0.25, 4.0))
            if abs(g_cal - 1.0) > 0.05:
                for pt in parts:
                    pt["amp"] = round(pt["amp"] * g_cal, 4)
                    tm = float(pt.get("tone_mix", 0.35))
                    f_b = float(pt["f0"])
                    lam_p = float(pt["decay"])
                    a_p = pt["amp"]
                    pt["formula"] = (
                        f"{a_p:.3f} * exp(-{lam_p:.1f}*tau) * "
                        f"({tm:.2f}*sin(2*pi*{f_b:.0f}*t) + {1-tm:.2f}*rnd)"
                    )
                    pt["eval_expr"] = (
                        f"{a_p:.5f} * exp(-{lam_p:.2f}*tau) * "
                        f"({tm:.2f}*sin(2*pi*{f_b:.1f}*t) + {1-tm:.2f}*sin(12989.3*t)*cos(7823.7*t))"
                    )
                y_render = _render_piecewise_track(parts, t, x, subdiv, step_s, sr, is_perc=True)

        eq_lines = ["y_perc(x) = {"]
        for pt in parts:
            eq_lines.append(f"  {pt['formula']}    if {pt['condition']}")
        eq_lines.append("  0    otherwise")
        eq_lines.append("}")
        return {
            "id": "perc", "title": "Percussion & Hi-Hats", "timbre": "perc_burst",
            "subdiv": subdiv, "period": total_steps, "step_s": round(step_s, 6),
            "parts": parts, "equation_multiline": "\n".join(eq_lines),
            "rms": round(float(np.sqrt(np.mean(y_render ** 2))), 5),
            "band_corr": round(float(_corr(y_perc, y_render)), 4),
        }, y_render

    kick_g, y_k_rec = _extract_tonal_layer(
        "kick", "Kick & Sub-Bass", y_kick, subdiv=2, f_lo=32.0, f_hi=130.0,
        max_voices=1, is_kick=True,
    )
    y_bass_clean = _sos_band(y - y_k_rec, sr, 65.0, 400.0)
    bass_subdiv = 4 if chosen_genre in ("edm", "funk", "retro") else 2
    bass_g, y_b_rec = _extract_tonal_layer(
        "bass", "Bass & Funk Groove", y_bass_clean, subdiv=bass_subdiv,
        f_lo=45.0, f_hi=360.0, max_voices=1, is_kick=False,
    )
    lead_subdiv = 4 if chosen_genre in ("edm", "retro", "funk") else 2
    lead_g, y_l_rec = _extract_tonal_layer(
        "lead", "Lead Synth / Melody / Chords", y_lead, subdiv=lead_subdiv,
        f_lo=220.0, f_hi=3200.0, max_voices=3, is_kick=False,
    )
    perc_g, y_p_rec = _extract_perc_layer()

    graphs = [kick_g, bass_g, lead_g, perc_g]
    track_waves = [y_k_rec, y_b_rec, y_l_rec, y_p_rec]

    # F10: the audible master is the faithful RES reconstruction, not the
    # four-band beat quantizer. The beat graphs above remain as the editable
    # transport/metadata view (and keep the legacy y_kick(x) equation), but
    # every sample the listener hears comes from analytic equations fitted by
    # the coordinate lifter + hypothesis tournament.
    res_mode = mode if mode in ("practical", "research") else "practical"
    y_master, res_payload = _faithful_res_render(
        y, sr, duration, res_mode, name
    )
    res_partials = _load_res_partials(res_payload)
    res_preset = str(preset or res_payload.get("_preset") or res_mode)

    def _to_wav_b64(arr: np.ndarray) -> str:
        arr_c = np.asarray(arr, dtype=np.float64)
        pk = float(np.max(np.abs(arr_c))) if arr_c.size else 0.0
        if pk > 0.95:
            arr_c = arr_c * (0.92 / pk)
        pcm = (np.clip(arr_c, -1.0, 1.0) * 32767.0).astype("<i2")
        buf = io.BytesIO()
        with _wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    for g_obj, w_arr in zip(graphs, track_waves):
        g_obj["wav_b64"] = _to_wav_b64(w_arr)

    m = compute_error_metrics(y, y_master, sr=sr, extras=True)
    master_corr = float(_corr(y, y_master))
    master_onset = float(onset_corr(y, y_master, sr))

    master_eq = (
        "y_master(x) = SUM_k A_k*exp(-lambda_k*(t-t0_k))*cos(2*pi*f_k*t - phi_k) "
        "+ glide_k(t) + harmonic_string_k(t) + percussive_bundle_k(t) "
        f"+ filtered_noise_k(t) + lpc_noise_k(t)   [{len(res_partials)} RES partials]"
    )
    res_sheet = str(res_payload.get("equations") or "").strip()
    full_sheet = "\n\n".join(
        [
            f"# M2M / RES Faithful Equations ({res_mode}, {res_preset}, "
            f"{chosen_genre.upper()}, {bpm:.1f} BPM, t0={t0:.3f}s)",
            master_eq,
            "# Analytic partial equations (damped / constant / glide / "
            "harmonic_string / percussive_bundle / filtered_noise / lpc_noise)",
            res_sheet,
            "# Beat-synced transport view (editable graph layers)",
        ]
        + [g["equation_multiline"] for g in graphs]
    )

    from src.fidelity import compute_fidelity

    fidelity = compute_fidelity(y, y_master, sr)

    return {
        "ok": True,
        "name": name,
        "sr": sr,
        "duration": round(duration, 3),
        "bpm": round(bpm, 2),
        "beat_s": round(beat_s, 6),
        "t0": round(t0, 5),
        "genre": chosen_genre,
        "beat_confidence": round(float(beat_info["confidence"]), 3),
        "graphs": graphs,
        "master_equation": master_eq,
        "equations_text": full_sheet,
        "master_wav_b64": _to_wav_b64(y_master),
        "original_wav_b64": _to_wav_b64(y),
        "metrics": {
            "correlation": round(master_corr, 4),
            "onset_corr": round(master_onset, 4),
            "log_spectral_distance_db": round(float(m["log_spectral_distance_db"]), 3),
            "mrstft_db": round(float(m["mrstft_db"]), 3),
            "band_corr": {k: round(float(v), 4) for k, v in m["band_corr"].items()},
        },
        "fidelity": fidelity,
        "partials": res_partials,
        "mode": res_mode,
        "preset": res_preset,
        "equation_count": int(len(res_partials)),
        "elapsed_s": round(_time.monotonic() - t_wall0, 2),
    }
