"""A song as beat equations: its own tempo, hits, pitches and drop in a few KB.

The RES engine fits a waveform; this module writes a *score of equations*. The
song is cut on its own beat grid, and every step ``s`` is one decaying
equation in the step's own time ``u`` (0 to 1):

    y(t) = bass_s(u) + kick_s(u) + sum_b A_b * (E_b/A_b)^u * ( tones_b(t) + hiss_b(t) )

    bass_s(u)  = A * (E/A)^u * sin(2*pi*(f0*u + (f1-f0)*u^2/2) + phase)
    kick_s(u)  = a second one, for a kick that slides under a held note
    tones_b(t) = the strongest exact pitches in band b, cos(2*pi*f*t + phi)
    hiss_b(t)  = seeded noise in band b (hats, snares, breath)

Stereo adds a side signal, ``W_b`` times the same tones a quarter turn later
and the same hiss from elsewhere in its loop: left is mid + side, right is
mid - side, and the mono sum is unchanged.

That is the shape of the equations in the "math remix" reels
(``y = 6*exp(-3*(x mod 4)) - 3 + ...``), with the numbers measured from the
song instead of chosen by hand. Because each step starts exactly on the grid
and may jump there, hits land where the song's hits land; because every band
carries the song's level, the drop is as big as the song's drop.

What this is not: the recording. Voices become tones, and the noise is new
noise with the same level and colour. ``match_report`` measures what is kept
(tempo, hits, bass pitch, drop) against the original with detectors that do
not share this module's code.

Everything stored is a small integer, and everything rendered is closed form
over a documented PRNG, so ``site/beat.html`` renders the same samples in a
browser (tests/test_beat_player_parity.py).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import find_peaks, sosfilt

FORMAT = "m2m-beat"
VERSION = 1
SR = 44100

# Band edges in Hz. Below the first edge lives the bass oscillator.
EDGES = (170, 240, 340, 480, 680, 960, 1360, 1920, 2720, 3840, 5430, 7680, 10860, 15360)
LEVEL_DB = 3.0       # one level unit
SHARE_DB = 3.0       # one share unit: a tone's level below its band
FLOOR = 0            # level index that means silence
_REF_DB = -90.0      # level index 1 sits here
RAMP_S = 0.0015      # half-width of the crossfade between steps
BASS_SUB = 3         # bass segments per step
BASS_PHASE = 16      # phase units per cycle
BASS_DIV = 96        # bass pitch units per octave (an eighth of a semitone)
CEILING = 0.995      # a louder mix is turned down to this as a whole, never bent
# Powers are read this much before each line. Not every player hits together:
# in one intro a third of the clicks lead the line by 12 ms, and with a 4 ms
# guard they smeared into the step before (71% of the hits kept against 91%).
GUARD_S = 0.012
WIDTH_UNIT = 0.125   # one width unit: side amplitude over mid amplitude
_NOISE_LEN = 1 << 17


# --------------------------------------------------------------- shared maths
def _uniform(seed: int, n: int) -> np.ndarray:
    """mulberry32, vectorised: the same stream the browser player draws."""
    a = (np.uint64(seed) + np.uint64(0x6D2B79F5) * np.arange(1, n + 1, dtype=np.uint64))
    a = (a & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    with np.errstate(over="ignore"):
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
    return (t ^ (t >> np.uint32(14))).astype(np.float64) / 4294967296.0


def _edge_sections(fc: float, sr: int, high: bool) -> List[List[float]]:
    """Fourth-order Butterworth edge as two biquads (bilinear transform)."""
    k = np.tan(np.pi * min(fc, 0.49 * sr) / sr)
    out = []
    for q in (0.541196100146197, 1.3065629648763766):
        d = 1.0 + k / q + k * k
        if high:
            b = (1.0 / d, -2.0 / d, 1.0 / d)
        else:
            b = (k * k / d, 2.0 * k * k / d, k * k / d)
        out.append([*b, 1.0, 2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d])
    return out


def band_noise(band: int, lo: float, hi: float, sr: int) -> np.ndarray:
    """One seamless loop of unit-RMS noise in ``[lo, hi)``."""
    x = 2.0 * _uniform(1000 + band, _NOISE_LEN) - 1.0
    sos = np.array(_edge_sections(lo, sr, True) + _edge_sections(hi, sr, False))
    # Two passes over the same loop: the second starts in the state the loop
    # ends in, so the join is silent.
    y = sosfilt(sos, np.concatenate([x, x]))[_NOISE_LEN:]
    return y / np.sqrt(np.mean(y ** 2))


def tone_phase(index: int) -> float:
    """A fixed, scattered start phase per pitch (golden-ratio sequence)."""
    return 2.0 * np.pi * ((index * 0.6180339887498949) % 1.0)


def tone_hz(index: int, recipe: Dict[str, Any]) -> float:
    return 440.0 * 2.0 ** ((index / recipe["div"]) + recipe["tune"] / 1200.0)


def bass_hz(index: int) -> float:
    """Bass pitch in Hz; 0 is A1. Equal steps for the ear, not for the ruler:
    one whole Hz at 45 Hz is a third of a semitone."""
    return 55.0 * 2.0 ** (index / BASS_DIV)


def master(y: np.ndarray) -> np.ndarray:
    """Turn a mix that is too loud down as a whole.

    It used to round off peaks above 0.7 (tanh). In a loud song that bent 7 %
    of the samples, with distortion 24 dB under the music: the sound of a
    cheap amplifier (D16 in docs/WAVE_EQUATIONS.md).
    """
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y if peak <= CEILING else y * (CEILING / peak)


def level_amp(index: int) -> float:
    """RMS amplitude of a level index (0 is silence)."""
    return 0.0 if index <= FLOOR else 10.0 ** ((_REF_DB + LEVEL_DB * (index - 1)) / 20.0)


def step_lines(recipe: Dict[str, Any], count: int) -> np.ndarray:
    """Start times of steps ``0..count`` in seconds.

    A steady song needs only its tempo. Where the beat moves (a cut in a
    video, a band breathing), ``shift`` holds ``[step, ms]`` entries: from
    that step on every line sits that much later.
    """
    t = recipe["t0"] + np.arange(count + 1) * (60.0 / (recipe["bpm"] * recipe["spb"]))
    for step, ms in recipe["shift"]:
        t[step:] += ms / 1000.0
    return t


def part_lines(lines: np.ndarray, parts: int) -> np.ndarray:
    """Every step split into ``parts`` equal pieces."""
    k = np.arange(parts) / parts
    inner = lines[:-1, None] + np.diff(lines)[:, None] * k
    return np.append(inner.ravel(), lines[-1])


# ------------------------------------------------------------------ rendering
def _window(i0: int, i1: int, a: float, b: float, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sample times in ``[i0, i1)`` and their trapezoid weight for ``[a, b)``.

    Neighbouring steps share the ramp, and the two weights add up to one.
    """
    t = np.arange(i0, i1) / sr
    up = np.clip((t - a) / (2.0 * RAMP_S) + 0.5, 0.0, 1.0)
    down = np.clip((b - t) / (2.0 * RAMP_S) + 0.5, 0.0, 1.0)
    return t, np.minimum(up, down)


def _span(a: float, b: float, sr: int, n: int) -> Tuple[int, int]:
    return (max(0, int(np.ceil((a - RAMP_S) * sr))),
            min(n, int(np.floor((b + RAMP_S) * sr)) + 1))


def bass_segments(recipe: Dict[str, Any], voice: str = "bass") -> List[Dict[str, float]]:
    """Decode a bass stream (``bass`` or ``kick``) into one chirp per segment.

    Each row is ``[level, end level, phase step, pitch, end pitch]``. The phase step
    is relative to where the previous segment's phase ends, so a held note
    stores zeros.
    """
    out: List[Dict[str, float]] = []
    phase = 0.0
    at = part_lines(step_lines(recipe, len(recipe[voice]) // BASS_SUB), BASS_SUB)
    for j, (lev, end, dph, k0, k1) in enumerate(recipe[voice]):
        a, b = float(at[j]), float(at[j + 1])
        f0, f1 = bass_hz(k0), bass_hz(k1)
        phase = (phase + dph / BASS_PHASE) % 1.0
        out.append({"a": a, "b": b, "amp": level_amp(lev) * np.sqrt(2.0),
                    "drop": (lev - end) * LEVEL_DB, "phase": phase,
                    "f0": f0, "f1": f1})
        phase = (phase + 0.5 * (f0 + f1) * (b - a)) % 1.0
    return out


def _render_bass(recipe: Dict[str, Any], voice: str, n: int, sr: int) -> np.ndarray:
    y = np.zeros(n)
    for g in bass_segments(recipe, voice):
        if g["amp"] <= 0.0:
            continue
        i0, i1 = _span(g["a"], g["b"], sr, n)
        if i1 <= i0:
            continue
        t, w = _window(i0, i1, g["a"], g["b"], sr)
        d = t - g["a"]
        u = d / (g["b"] - g["a"])
        cyc = g["phase"] + g["f0"] * d + 0.5 * (g["f1"] - g["f0"]) * d * u
        y[i0:i1] += w * g["amp"] * 10.0 ** (-g["drop"] * u / 20.0) * np.sin(2.0 * np.pi * cyc)
    return y


def render(recipe: Dict[str, Any], layers: Tuple[str, ...] = ("bass", "tones", "hiss")) -> np.ndarray:
    """Evaluate the beat equations: ``(n,)`` mono, or ``(n, 2)`` with width.

    ``layers`` picks which parts sound.
    """
    sr, n = int(recipe["sr"]), int(recipe["n"])
    mid = np.zeros(n)
    if "bass" in layers:
        mid += _render_bass(recipe, "bass", n, sr) + _render_bass(recipe, "kick", n, sr)
    edges = recipe["edges"]
    n_bands = len(edges) - 1
    width = [WIDTH_UNIT * w for w in recipe["wide"]]
    side = np.zeros(n) if any(width) else None
    noise = [band_noise(b, edges[b], edges[b + 1], sr) for b in range(n_bands)] if "hiss" in layers else []
    lines = step_lines(recipe, len(recipe["lev"]))
    for s in range(len(recipe["lev"])):
        a, b_end = float(lines[s]), float(lines[s + 1])
        i0, i1 = _span(a, b_end, sr, n)
        if i1 <= i0:
            continue
        t, w = _window(i0, i1, a, b_end, sr)
        u = (t - a) / (b_end - a)
        tones: Dict[int, List[Tuple[float, float, float]]] = {}
        left = [1.0] * n_bands
        for idx, share in recipe["tones"][s]:
            f = tone_hz(idx, recipe)
            band = min(max(int(np.searchsorted(edges, f, side="right")) - 1, 0), n_bands - 1)
            p = 10.0 ** (-SHARE_DB * share / 10.0)
            left[band] -= p
            tones.setdefault(band, []).append((np.sqrt(2.0 * p), 2.0 * np.pi * f, tone_phase(idx)))
        at = np.arange(i0, i1)
        for b in range(n_bands):
            amp = level_amp(recipe["lev"][s][b])
            if amp <= 0.0:
                continue
            m = np.zeros(i1 - i0)
            q = np.zeros(i1 - i0)
            if "tones" in layers:
                for g_t, om, ph in tones.get(b, ()):
                    m += g_t * np.cos(om * t + ph)
                    if side is not None:
                        q += g_t * np.sin(om * t + ph)
            if "hiss" in layers and left[b] > 0.02:
                g_n = np.sqrt(left[b])
                m += g_n * noise[b][at % _NOISE_LEN]
                if side is not None:
                    q += g_n * noise[b][(at + _NOISE_LEN // 2) % _NOISE_LEN]
            fall = (recipe["lev"][s][b] - recipe["end"][s][b]) * LEVEL_DB
            env = w * amp * 10.0 ** (-fall * u / 20.0)
            mid[i0:i1] += env * m
            if side is not None:
                side[i0:i1] += env * width[b] * q
    return master(mid if side is None else np.stack([mid + side, mid - side], axis=1))


def find_drops(recipe: Dict[str, Any]) -> List[float]:
    """Times of the drops in seconds, in order; empty when nothing drops.

    A drop is a step where the bass comes back hard *and stays at the song's
    full level*: the next eight beats are within 3 dB of the loudest eight,
    against the two beats just before. Without the second half, the first bar
    of music after a quiet start would win. A dance track drops several times
    about equally hard, so every return within 3 dB of the hardest counts.
    """
    spb = int(recipe["spb"])
    e = np.array([sum(level_amp(v) ** 2 for v in (*a[:2], *b[:2]))
                  for a, b in zip(recipe["bass"], recipe["kick"])])
    steps = len(e) // BASS_SUB
    k = np.arange(8 * spb, steps - 8 * spb)      # it needs something to drop from
    if k.size == 0:
        return []
    c = np.concatenate([[0.0], np.cumsum(e[: steps * BASS_SUB].reshape(steps, BASS_SUB).mean(axis=1))])

    def level(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10((c[b] - c[a]) / (b - a) + 1e-12)

    after = level(k, k + 8 * spb)
    # Silence counts as 20 dB down; without a floor every step whose first
    # beat merely touches the drop would score the same.
    before = np.maximum(level(k - 2 * spb, k), after.max() - 20.0)
    # The first beat marks the moment, the eight beats show that it stays.
    jump = 0.5 * (after + level(k, k + spb)) - before
    jump = np.where(after >= after.max() - 3.0, jump, 0.0)
    least = max(4.0, float(jump.max()) - 3.0)
    lines, found = step_lines(recipe, steps), []
    while jump.max() >= least:
        i = int(np.argmax(jump))
        found.append(float(lines[k[i]]))
        jump[max(0, i - 8 * spb + 1): i + 8 * spb] = 0.0
    return sorted(found)


# ------------------------------------------------------------------- analysis
def _spectrum(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """``(spectrum, Hz, length)`` of a whole song.

    Single precision and a fitting length: with double precision and powers
    of two an eight-minute song took 2.6 GB, for digits nobody measures.
    """
    m = next_fast_len(y.size, real=True)
    return rfft(y.astype(np.float32), m), np.fft.rfftfreq(m, 1.0 / sr).astype(np.float32), m


def _novelty(y: np.ndarray, sr: int, hop: int = 128, n_fft: int = 1024) -> Tuple[np.ndarray, float]:
    """Log-spectral flux at a ~3 ms hop: rises when anything starts."""
    from numpy.lib.stride_tricks import sliding_window_view

    if y.size < 2 * n_fft:
        return np.zeros(0), hop / sr
    w = np.hanning(n_fft)
    pad = np.concatenate([np.zeros(n_fft // 2), y, np.zeros(n_fft // 2)])
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    cuts = np.searchsorted(f, np.geomspace(40.0, min(16000.0, 0.45 * sr), 25))
    cuts = np.unique(cuts)
    frames = sliding_window_view(pad, n_fft)[::hop]
    rows = []
    for k in range(0, len(frames), 4096):
        mag = np.abs(np.fft.rfft(frames[k:k + 4096] * w, axis=1)) ** 2
        rows.append(np.add.reduceat(mag, cuts[:-1], axis=1))
    e = np.log10(np.concatenate(rows) + 1e-7 * float(np.max(rows[0]) + 1e-12) + 1e-9)
    flux = np.maximum(e[2:] - e[:-2], 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux, [0.0]])
    slow = np.convolve(flux, np.ones(101) / 101.0, mode="same")
    return np.maximum(flux - slow, 0.0), hop / sr


def _attacks(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(seconds, weight)`` of every sharp attack, to about a millisecond.

    Three bands are searched separately so a hat under a bass note is still
    found. The time is where the rise starts, not where it is steepest: an
    808 takes 20 ms to reach full level, a hat takes one.
    """
    n = y.size
    spec, f, m = _spectrum(y, sr)
    k = max(1, int(round(0.001 * sr)))
    times, weights = [], []
    for lo, hi in ((0.0, 250.0), (250.0, 3500.0), (3500.0, 16000.0)):
        x = irfft(spec * ((f >= lo) & (f < hi)), m)[:n].astype(np.float64)
        c = np.concatenate([[0.0], np.cumsum(x ** 2)])
        i = np.arange(0, n - 4 * k, k)
        env = np.sqrt((c[i + 4 * k] - c[i]) / (4 * k))      # 4 ms RMS, 1 ms hop
        if env.size < 64 or env.max() <= 1e-6:
            continue
        loud = float(np.percentile(env, 99))
        log = np.log(env + 0.02 * loud)
        rise = np.zeros_like(log)
        rise[5:-5] = log[10:] - log[:-10]
        pk, _ = find_peaks(rise, height=0.6, distance=35)
        for j in pk:
            lo_j, hi_j = max(0, j - 14), min(env.size, j + 15)
            pre, post = env[lo_j:j + 1].min(), env[j:hi_j].max()
            q = lo_j + int(np.argmin(env[lo_j:j + 1]))
            while q < hi_j - 1 and env[q] < pre + 0.25 * (post - pre):
                q += 1
            times.append((q + 2) * k / sr)                  # window centre
            weights.append(min(rise[j], 2.5) * min(1.0, post / loud) ** 0.5)
    return np.array(times), np.array(weights)


def find_grid(y: np.ndarray, sr: int, bpm: Optional[float] = None) -> Dict[str, Any]:
    """Tempo and the exact time of a grid line.

    The tempo is the one whose beat, half-beat and sixteenth all resonate in
    the novelty curve. Tempo and offset are then fitted to the attacks
    themselves: the grid that has the most attack weight within a few
    milliseconds of a line over the whole clip, which is what keeps minute
    three as tight as minute one. ``moves`` lists ``(beat, seconds)`` where
    the beat itself shifts.
    """
    nov, dt = _novelty(y, sr)
    if nov.size < 64 or float(nov.max()) <= 0.0:
        return {"bpm": float(bpm or 120.0), "t0": 0.0, "confidence": 0.0, "moves": []}
    t = np.arange(nov.size) * dt
    total = float(nov.sum())

    def pull(freq: float) -> complex:
        """How strongly, and at which phase, the attacks repeat at ``freq``."""
        return complex(np.exp(-2j * np.pi * freq * t) @ nov) / total

    # The same strength at every tempo at once, on a grid eight times finer
    # than the song's length can tell apart.
    size = next_fast_len(8 * nov.size, real=True)
    comb = np.abs(rfft(nov, size)) / total

    def resonance(b: np.ndarray) -> np.ndarray:
        at_beat, at_half, at_sixteenth = (
            comb[np.round(b / q * size * dt).astype(int)] for q in (60.0, 30.0, 15.0))
        return at_beat + 0.8 * at_half + 0.8 * at_sixteenth

    span = float(t[-1])
    if bpm is None:
        cand = np.arange(84.0, 172.0, min(0.5, 3.0 / span))
        prior = np.exp(-0.5 * (np.log2(cand / 124.0) / 0.9) ** 2)
        bpm0 = float(cand[int(np.argmax(resonance(cand) * prior))])
    else:
        bpm0 = float(bpm)

    at, aw = _attacks(y, sr)
    if at.size < 8:
        off = float(-np.angle(pull(bpm0 / 15.0)) / (2.0 * np.pi) * 15.0 / bpm0)
        return {"bpm": bpm0, "t0": off % (60.0 / bpm0), "confidence": 0.0, "moves": []}
    if bpm is None:
        half = min(0.02 * bpm0, 45.0 / span)
        fine = np.linspace(bpm0 - half, bpm0 + half, 201)
        fit = np.array([_follow(at, aw, b, span, steady=True)[0] for b in fine])
        # Songs made in a sequencer sit on whole tempi: take one in reach when
        # it holds the attacks about as well as the best free estimate.
        best = float(fine[int(np.argmax(fit))])
        near = np.arange(np.ceil(min(bpm0, best) - 1.2), np.floor(max(bpm0, best) + 1.2) + 1)
        held = {float(b): _follow(at, aw, float(b), span)[0] for b in [best, *near]}
        whole = max((float(b) for b in near), key=held.__getitem__, default=best)
        bpm0 = whole if held[whole] >= 0.96 * held[best] else best
    held_best, offs = _follow(at, aw, bpm0, span)
    beat = 60.0 / bpm0
    beat_t = float(-np.angle(pull(bpm0 / 60.0)) / (2.0 * np.pi)) * beat
    k = round((beat_t - offs[0]) / (beat / 4.0))
    moves = [(i, float(offs[i] - offs[i - 1])) for i in range(1, len(offs))
             if abs(offs[i] - offs[i - 1]) >= 0.0015]
    return {"bpm": bpm0, "t0": float((offs[0] + k * beat / 4.0) % beat),
            "confidence": held_best, "moves": moves}


def _follow(
    at: np.ndarray, aw: np.ndarray, bpm: float, span: float, steady: bool = False
) -> Tuple[float, np.ndarray]:
    """Where the sixteenth lines sit in each beat, as a cheapest path.

    Every beat votes with its attacks for a line position (2 ms bins). The
    path collects the most votes while paying to move: a little for a drift
    of a few milliseconds, a lot for a jump. Returns the share of attack
    weight it caught and the position per beat, in seconds.
    """
    step = 15.0 / bpm
    bins = max(8, int(round(step / 0.002)))
    beats = max(1, int(np.ceil(span * bpm / 60.0)))
    pos = ((at / step) % 1.0) * bins
    which = np.minimum((at * bpm / 60.0).astype(int), beats - 1)
    votes = np.zeros((beats, bins))
    np.add.at(votes, (which, pos.astype(int) % bins), aw)
    reach = np.arange(-6, 7)
    kernel = np.exp(-0.5 * (reach * 2.0 / 4.0) ** 2)
    votes = sum(w * np.roll(votes, d, axis=1) for d, w in zip(reach, kernel))
    if steady:
        total = votes.sum(axis=0)
        i = int(np.argmax(total))
        return float(total[i] / aw.sum()), np.full(beats, (i + 0.5) / bins * step)
    unit = float(aw.sum()) / beats
    score = votes[0].copy()
    back = np.zeros((beats, bins), dtype=int)
    stay = np.arange(bins)
    for i in range(1, beats):
        best, src = score.copy(), stay.copy()
        for d in (-2, -1, 1, 2):
            other = np.roll(score, d) - 0.8 * unit
            take = other > best
            best, src = np.where(take, other, best), np.where(take, (stay - d) % bins, src)
        j = int(np.argmax(score))
        take = score[j] - 5.0 * unit > best
        best, src = np.where(take, score[j] - 5.0 * unit, best), np.where(take, j, src)
        back[i] = src
        score = best + votes[i]
    path = np.zeros(beats, dtype=int)
    path[-1] = int(np.argmax(score))
    for i in range(beats - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    # Unwrap: a move past half a step is a move the other way.
    turn = np.concatenate([[0], np.cumsum(((np.diff(path) + bins / 2) % bins) - bins / 2)])
    return float(score.max() / aw.sum()), (path[0] + turn + 0.5) / bins * step


def _band_signals(y: np.ndarray, sr: int, edges: Tuple[int, ...]):
    """Yield ``(band, signal)`` through zero-phase, power-complementary bands."""
    n = y.size
    spec, f, m = _spectrum(y, sr)

    def lowpass(fc: float) -> np.ndarray:
        x = np.clip((np.log2(np.maximum(f, 1.0) / fc) + 0.08) / 0.16, 0.0, 1.0)
        return np.cos(0.5 * np.pi * x) ** 2

    prev = lowpass(edges[0])
    yield -1, irfft(spec * prev, m)[:n].astype(np.float64)
    for b in range(len(edges) - 1):
        cur = lowpass(edges[b + 1])
        yield b, irfft(spec * np.maximum(cur - prev, 0.0), m)[:n].astype(np.float64)
        prev = cur


def _half_powers(x: np.ndarray, times: np.ndarray, sr: int) -> np.ndarray:
    """Mean power between consecutive ``times`` (seconds)."""
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    i = np.clip(np.round(times * sr).astype(int), 0, x.size)
    width = np.maximum(np.diff(i), 1)
    return (c[i[1:]] - c[i[:-1]]) / width


# How far below its start level an exponential step's two halves sit (dB), for
# a fall of d units across the step.
def _half_offsets(fall: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lam = np.asarray(fall, dtype=np.float64) * LEVEL_DB * np.log(10.0) / 20.0
    lam = np.where(np.abs(lam) < 1e-6, 1e-6, lam)
    first = 10.0 * np.log10((1.0 - np.exp(-lam)) / lam)
    return first, first - lam * 10.0 / np.log(10.0)


def _bits(d: np.ndarray) -> np.ndarray:
    """Roughly what the coder charges for a surprise of ``d`` units."""
    a = np.abs(d)
    return np.where(a == 0, 0.5, np.minimum(2.2 + 0.7 * a, 8.5))


def _fit_levels(
    p1: np.ndarray, p2: np.ndarray, bar: int, thrift: float, edges: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """Start and end level per step and band: close to the song, cheap to say.

    ``p1``/``p2`` are the half-step powers. Rounding each step on its own
    makes the levels jitter by a unit, which costs bits and is heard as extra
    attacks. So every bar is solved as a shortest path: squared error in dB
    plus ``thrift`` per bit, where repeating the previous bar is cheap.
    """
    n, nb = p1.shape
    d1, d2 = (10.0 * np.log10(p + 1e-12) for p in (p1, p2))
    ear = 10.0 * np.log10(_ear_weight(np.sqrt(np.array(edges[:-1]) * np.array(edges[1:], dtype=np.float64))))
    heard = np.maximum(d1, d2) + ear
    top = heard.max(axis=1, keepdims=True)
    silent = np.maximum(d1, d2) < _REF_DB + 12.0
    # Far under the loudest band nobody hears a small error. Loudness is
    # judged as the ear judges it: a soft hat over a loud low pad is 30 dB
    # down on a meter and still plain to hear.
    weight = 1.0 / (1.0 + np.maximum(top - heard - 25.0, 0.0) / 8.0)
    f1, f2 = np.maximum(d1, _REF_DB), np.maximum(d2, _REF_DB)
    fall0 = np.clip(np.round(2.0 * (f1 - f2) / LEVEL_DB), -10, 24)
    o1, o2 = _half_offsets(fall0)
    lev0 = np.round((0.5 * (f1 - o1 + f2 - o2) - _REF_DB) / LEVEL_DB) + 1
    grid = np.array([(i, j) for i in (-1, 0, 1) for j in (-2, -1, 0, 1, 2)])
    lags = (bar // 4, bar, 2 * bar, 4 * bar)
    lev, end = np.zeros((n, nb), dtype=int), np.zeros((n, nb), dtype=int)
    for start in range(0, n, bar):
        stop = min(start + bar, n)
        cost = np.zeros((nb, 1))
        ends = (end[start - 1] if start else np.zeros(nb, dtype=int))[:, None]
        back, cand_l, cand_e = [], [], []
        for s in range(start, stop):
            cl = np.maximum(lev0[s][:, None] + grid[None, :, 0], 1)
            cf = np.clip(fall0[s][:, None] + grid[None, :, 1], -12, 28)
            past = [s - k if start - (s - k) > 0 and s - k >= 0 else -1 for k in lags]
            olds = [(lev[k], end[k]) for k in past if k >= 0]
            for ol, oe in olds or [(lev0[s], lev0[s] - fall0[s])]:
                cl = np.concatenate([cl, np.maximum(ol, 1)[:, None]], axis=1)
                cf = np.concatenate([cf, (np.maximum(ol, 1) - oe)[:, None]], axis=1)
            cf = np.minimum(cf, cl - 1)                      # the end stays above silence
            q1, q2 = _half_offsets(cf)
            base = _REF_DB + LEVEL_DB * (cl - 1)
            err = 0.5 * ((base + q1 - f1[s][:, None]) ** 2 + (base + q2 - f2[s][:, None]) ** 2)
            cl = np.where(silent[s][:, None], FLOOR, cl)
            cf = np.where(silent[s][:, None], 0, cf)
            err = np.where(silent[s][:, None], 0.0, err) * weight[s][:, None]
            same = np.full(cl.shape, 9.0)
            fall_bits = _bits(cf)
            for ol, oe in olds:
                same = np.minimum(same, _bits(cl - ol[:, None]) + 0.6)
                fall_bits = np.minimum(fall_bits, _bits(cf - (ol - oe)[:, None]) + 0.6)
            step_bits = np.minimum(_bits(cl[:, None, :] - ends[:, :, None]), same[:, None, :])
            total = cost[:, :, None] + thrift * step_bits
            best = np.argmin(total, axis=1)
            cost = np.take_along_axis(total, best[:, None, :], axis=1)[:, 0] + err + thrift * fall_bits
            back.append(best)
            cand_l.append(cl.astype(int))
            cand_e.append((cl - cf).astype(int))
            ends = cand_e[-1]
        k = np.argmin(cost, axis=1)
        rows = np.arange(nb)
        for i in range(stop - start - 1, -1, -1):
            lev[start + i], end[start + i] = cand_l[i][rows, k], cand_e[i][rows, k]
            k = back[i][rows, k]
    return lev, end


def _phase_line(ang: np.ndarray, power: np.ndarray, t: np.ndarray, bend: bool) -> Tuple[float, float, float]:
    """Frequency at the window's ends and how straight the phase runs (0-1)."""
    sw = np.sqrt(power + 1e-15)
    cols = [sw, sw * t] + ([sw * t * t] if bend else [])
    coef, *_ = np.linalg.lstsq(np.stack(cols, 1), ang * sw, rcond=None)
    c2 = coef[2] if bend else 0.0
    miss = ang - (coef[0] + coef[1] * t + c2 * t * t)
    steady = np.abs(np.sum(power * np.exp(2j * np.pi * miss))) / (np.sum(power) + 1e-15)
    return coef[1] + 2.0 * c2 * t[0], coef[1] + 2.0 * c2 * t[-1], float(steady)


def _fit_bass(low: np.ndarray, sr: int, recipe: Dict[str, Any], n_steps: int, thrift: float) -> None:
    """Fill ``recipe["bass"]`` and ``recipe["kick"]`` from the low band.

    The second voice is fitted to what the first leaves.
    """
    whole = _local_power(low, sr)
    recipe["bass"] = _fit_voice(low, sr, recipe, n_steps, thrift, whole)
    rest = low - _render_bass(recipe, "bass", low.size, sr)
    recipe["kick"] = _fit_voice(rest, sr, recipe, n_steps, 1.4 * thrift, whole)


def _local_power(x: np.ndarray, sr: int) -> np.ndarray:
    """Mean power over the surrounding two seconds, once per millisecond."""
    k = max(1, sr // 1000)
    c = np.concatenate([[0.0], np.cumsum(x ** 2)])
    i = np.arange(0, x.size, k)
    lo, hi = np.maximum(i - sr, 0), np.minimum(i + sr, x.size)
    return (c[hi] - c[lo]) / (hi - lo)


def _fit_voice(
    low: np.ndarray, sr: int, recipe: Dict[str, Any], n_steps: int, thrift: float, whole: np.ndarray
) -> List[List[int]]:
    """One decaying chirp per third of a step, matched to the waveform itself.

    Below 170 Hz the ear and the meters follow the actual wave, so this layer
    keeps the phase: each segment picks the chirp that removes the most
    energy, and a held note or a repeated bar wins ties because it is cheaper
    to say. A segment is too short to hear a pitch in (36 ms is under two
    cycles at 45 Hz), so the pitch is read over a longer window and drifting
    away from it is charged for; without that the bass was in tune only
    40-67% of the time while every segment looked fine.
    """
    from scipy.signal import hilbert

    # Nothing above ~200 Hz is left in here, so 1.5 kHz holds all of it.
    hop = max(1, int(sr // 1470))
    slow = low[::hop]
    z = hilbert(slow, next_fast_len(slow.size))[: slow.size]
    fs = sr / hop
    ang_all = np.unwrap(np.angle(z)) / (2.0 * np.pi)
    pow_all = np.abs(z) ** 2
    idx = np.arange(z.size)
    at = part_lines(step_lines(recipe, n_steps), BASS_SUB)
    per_bar = BASS_SUB * recipe["spb"] * 4

    def unit(f: float) -> int:
        return int(np.clip(round(BASS_DIV * np.log2(max(f, 1.0) / 55.0)), -128, 230))

    rows: List[List[int]] = []
    phase, k_ref, end_prev = 0.0, -28, FLOOR
    for j in range(n_steps * BASS_SUB):
        a, seg = float(at[j]), float(at[j + 1] - at[j])
        reach = int(max(1.2 * seg, 0.045) * fs)
        i0, i1 = max(0, int(np.ceil(a * fs))), min(z.size, int(np.ceil((a + seg) * fs)))
        row = [FLOOR, FLOOR, 0, k_ref, k_ref]
        power = pow_all[i0:i1]
        if i1 - i0 >= 12 and 10.0 * np.log10(0.5 * float(power.mean()) + 1e-12) >= _REF_DB + 24.0:
            x = z[i0:i1]
            d = idx[i0:i1] / fs - a
            old = rows[j - per_bar] if j >= per_bar else None
            if old and old[0] <= FLOOR:
                old = None
            g0, g1, _ = _phase_line(ang_all[i0:i1], power, d, True)
            w0, w1 = max(0, i0 - reach // 2), min(z.size, i1 + reach)
            tw = idx[w0:w1] / fs - a
            h0, h1, steady = _phase_line(ang_all[w0:w1], pow_all[w0:w1], tw, True)
            slope = (h1 - h0) / (tw[-1] - tw[0])
            p0, p1 = h0 + slope * (d[0] - tw[0]), h0 + slope * (d[-1] - tw[0])
            u0, u1, v0, v1 = unit(g0), unit(g1), unit(p0), unit(p1)
            vm = unit(0.5 * (p0 + p1))
            pairs = {(k_ref, k_ref), (k_ref, v1), (k_ref, vm), (v0, v1), (vm, vm), (u0, u1), (k_ref, u1)}
            pairs |= {(vm + i, vm + i) for i in (-1, 1)}
            if old:
                pairs.add((old[3], old[4]))
            pk = np.array(sorted(pairs))
            pf = 55.0 * 2.0 ** (pk / BASS_DIV)
            half = max(1, (i1 - i0) // 2)
            q1, q2 = (10.0 * np.log10(0.5 * float(v.mean()) + 1e-12) for v in (power[:half], power[half:]))
            fall = int(np.clip(round(2.0 * (q1 - q2) / LEVEL_DB), -8, 16))
            falls = np.array(sorted({fall, fall - 1, fall + 1, 0} | ({old[0] - old[1]} if old else set())))
            env = 10.0 ** (-falls[:, None] * LEVEL_DB * d / seg / 20.0)              # falls x time
            ee = np.sum(env ** 2, axis=1)
            cyc = pf[:, :1] * d + 0.5 * (pf[:, 1:] - pf[:, :1]) * d * d / seg
            corr = np.exp(-2j * np.pi * cyc) @ (x[:, None] * env.T)                  # pairs x falls
            norm = float(np.sum(power)) + 1e-12
            # Errors count against the song's bass around here, so the second
            # voice stays silent unless it matters. |z|^2 is twice the power.
            scale = 2.0 * whole[min(int(max(a, 0.0) * 1000), whole.size - 1)] * (i1 - i0) + 1e-12
            free = ((np.angle(corr) / (2.0 * np.pi) + 0.25 - phase + 0.5) % 1.0) - 0.5
            snap = np.stack([np.zeros_like(free), np.round(free * BASS_PHASE)])      # keep or correct
            got = np.abs(corr) * np.cos(2.0 * np.pi * (free - snap / BASS_PHASE))
            got = np.maximum(got, 0.0)
            # Three ways to set the level: the best one, the level the last
            # segment ended on, and last bar's. The last two are cheap to say.
            best_lv = np.round((20.0 * np.log10(got / ee / np.sqrt(2.0) + 1e-9) - _REF_DB) / LEVEL_DB) + 1
            holds = [np.full_like(best_lv, v) for v in (end_prev, old[0] if old else FLOOR) if v > FLOOR]
            lvs = np.stack([np.maximum(best_lv, 1.0), *holds])
            amp = np.sqrt(2.0) * 10.0 ** ((_REF_DB + LEVEL_DB * (lvs - 1.0)) / 20.0)
            err = (norm - 2.0 * amp * got + amp * amp * ee) / scale
            say_lv, say_fall = _bits(lvs - end_prev), _bits(falls)
            k0, k1 = pk[:, 0], pk[:, 1]
            say0, say1 = _bits(k0 - k_ref), _bits(k1 - k0)
            if old:
                say_lv = np.minimum(say_lv, _bits(lvs - old[0]) + 0.4)
                say_fall = np.minimum(say_fall, _bits(falls - old[0] + old[1]) + 0.4)
                say0 = np.minimum(say0, _bits(k0 - old[3]) + 0.4)
                say1 = np.minimum(say1, _bits(k1 - k0 - old[4] + old[3]) + 0.4)
            bits = say_lv + np.where(snap == 0, 0.5, 4.0) + say_fall + (say0 + say1)[None, :, None]
            # Pitch drift, in eighths of a semitone, matters as far as the
            # note is steady and carries energy.
            drift = 0.5 * (k0 + k1) - 0.5 * (v0 + v1)
            off = np.minimum((drift / 4.0) ** 2, 9.0) * max(0.0, steady - 0.6) * min(1.0, norm / scale)
            cost = err + thrift * bits + 0.10 * off[None, None, :, None]
            cost = np.where(lvs - falls < 1.0, np.inf, cost)
            l_i, c_i, p_i, f_i = np.unravel_index(int(np.argmin(cost)), cost.shape)
            # Silence leaves the whole error but is cheap to say; the voice
            # speaks only when it removes more than it costs.
            hush = norm / scale + thrift * (0.5 if end_prev == FLOOR else 2.5)
            if cost[l_i, c_i, p_i, f_i] < hush:
                lv = int(lvs[l_i, c_i, p_i, f_i])
                row = [lv, lv - int(falls[f_i]), int(snap[c_i, p_i, f_i]), int(k0[p_i]), int(k1[p_i])]
        rows.append(row)
        if row[0] > FLOOR:
            k_ref = row[4]
        end_prev = row[1]
        phase = (phase + row[2] / BASS_PHASE + 0.5 * (bass_hz(row[3]) + bass_hz(row[4])) * seg) % 1.0
    return rows


def _step_peaks(
    y: np.ndarray, sr: int, a: float, b: float, edges: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Hz, power)`` of the peaks around one step, and each band's hiss.

    The hiss share is read under the peaks: for noise the median bin power is
    ln 2 of the mean, and a tone lifts the mean but not the median. Counting
    what the peaks explain instead made the render 1.5-3 dB too hissy, since
    a sliding or fading tone spreads past its peak.
    """
    nothing = np.zeros(0), np.zeros(0), np.ones(len(edges) - 1)
    mid, half = 0.5 * (a + b), max(0.75 * (b - a), 0.055)
    i0, i1 = int((mid - half) * sr), int((mid + half) * sr)
    seg = np.zeros(i1 - i0)
    lo, hi = max(i0, 0), min(i1, y.size)
    if hi - lo < 64:
        return nothing
    seg[lo - i0:hi - i0] = y[lo:hi]
    w = np.hanning(seg.size)
    m = 1 << int(np.ceil(np.log2(seg.size * 2)))
    mag = np.abs(np.fft.rfft(seg * w, m)) * 2.0 / w.sum()
    cut = np.clip((np.array(edges) * m / sr).astype(int), 1, mag.size - 1)
    hiss = np.array([
        min(1.0, float(np.median(q) / (np.log(2.0) * q.mean() + 1e-18))) if q.size > 3 else 1.0
        for q in (mag[i:j] ** 2 for i, j in zip(cut[:-1], cut[1:]))
    ])
    k, _ = find_peaks(mag)
    k = k[(k > 1) & (k < mag.size - 2)]
    if k.size == 0:
        return nothing
    la, lb, lc = (np.log(mag[k + o] + 1e-12) for o in (-1, 0, 1))
    p = np.clip(0.5 * (la - lc) / (la - 2.0 * lb + lc - 1e-12), -0.5, 0.5)
    amp = np.exp(lb - 0.25 * (la - lc) * p)
    return (k + p) * sr / m, 0.5 * amp ** 2, hiss


def _ear_weight(f: np.ndarray) -> np.ndarray:
    """A-weighting as a power ratio: which tones a listener notices."""
    f2 = np.maximum(f, 10.0) ** 2
    ra = 12194.0 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return ra ** 2


def _shifts(moves: List[Tuple[int, float]], lead: int, spb: int) -> List[List[int]]:
    """Beat moves as whole-millisecond ``[step, ms]`` entries.

    Rounding is carried over, so many small moves do not add up to an error.
    """
    out: List[List[int]] = []
    owed = 0.0
    for beat, sec in moves:
        owed += 1000.0 * sec
        ms = int(np.clip(round(owed), -120, 120))
        if ms:
            out.append([beat * spb + lead, ms])
            owed -= ms
    return out


def analyze(
    y: np.ndarray,
    sr: int,
    name: str = "song",
    bpm: Optional[float] = None,
    spb: int = 4,
    voices: int = 8,
    thrift: float = 1.0,
) -> Dict[str, Any]:
    """Measure the song's beat equations. ``y`` is ``(n,)`` or ``(n, 2)``.

    ``voices`` caps the tones per step and ``thrift`` says how hard to save
    bytes; together they are the size/quality dial.
    """
    y = np.asarray(y, dtype=np.float64)
    side = None
    if y.ndim == 2:
        side = 0.5 * (y[:, 0] - y[:, -1])
        y = y.mean(axis=1)
    if y.size < sr // 2:
        raise ValueError("the clip is shorter than half a second")
    if float(np.max(np.abs(y))) < 1e-4:
        raise ValueError("the clip is silent")
    grid = find_grid(y, sr, bpm)
    edges = tuple(e for e in EDGES if e < 0.48 * sr)
    step = 60.0 / (grid["bpm"] * spb)
    lead = int(np.ceil(grid["t0"] / step - 1e-9))
    recipe: Dict[str, Any] = {
        "format": FORMAT, "v": VERSION, "name": name, "sr": int(sr), "n": int(y.size),
        "bpm": round(grid["bpm"], 4), "t0": round(float(grid["t0"] - lead * step), 5),
        "spb": int(spb), "edges": list(edges),
        "shift": _shifts(grid["moves"], lead, spb),
    }
    total = sum(ms for _, ms in recipe["shift"]) / 1000.0
    n_steps = max(1, int(np.ceil((y.size / sr - recipe["t0"] - min(total, 0.0)) / step)))
    recipe["shift"] = [q for q in recipe["shift"] if q[0] < n_steps]
    lines = step_lines(recipe, n_steps)
    while n_steps > 1 and lines[n_steps - 1] >= y.size / sr:
        n_steps -= 1
    lines = lines[: n_steps + 1]
    halves = part_lines(lines, 2) - GUARD_S
    n_bands = len(edges) - 1
    first, second = np.zeros((n_steps, n_bands)), np.zeros((n_steps, n_bands))
    for b, x in _band_signals(y, sr, edges):
        if b < 0:
            _fit_bass(x, sr, recipe, n_steps, 0.004 * min(thrift, 2.5))
            continue
        p = _half_powers(x, halves, sr)
        first[:, b], second[:, b] = p[0::2], p[1::2]
    recipe["wide"] = [0] * n_bands
    if side is not None and float(np.max(np.abs(side))) > 1e-4:
        whole = {b: float(np.mean(x ** 2)) for b, x in _band_signals(side, sr, edges)}
        for b in range(n_bands):
            both = float(np.mean(0.5 * (first[:, b] + second[:, b])))
            ratio = np.sqrt(whole[b] / (both + 1e-15))
            recipe["wide"][b] = int(np.clip(round(ratio / WIDTH_UNIT), 0, 15))
    power = 0.5 * (first + second)

    # Pitches: collect every step's peaks, then learn the song's tuning.
    picked = []
    hiss = np.ones((n_steps, n_bands))
    quiet = 10.0 ** ((_REF_DB + 15.0) / 10.0)
    for s in range(n_steps):
        f, p, hiss[s] = _step_peaks(y, sr, float(lines[s]), float(lines[s + 1]), edges)
        band = np.searchsorted(edges, f, side="right") - 1
        ok = (band >= 0) & (band < n_bands)
        f, p, band = f[ok], p[ok], band[ok]
        share = p / (power[s][band] + 1e-15)
        # A peak that holds a real part of its band is a tone; noise spreads.
        ok = (share > 0.03) & (power[s][band] > quiet)
        picked.append((f[ok], p[ok], band[ok], share[ok]))
    all_f = np.concatenate([q[0] for q in picked]) if picked else np.zeros(0)
    all_w = np.concatenate([np.sqrt(q[1]) for q in picked]) if picked else np.zeros(0)
    div, tune = 48, 0.0
    if all_f.size:
        cents = 1200.0 * np.log2(all_f / 440.0)
        lock = np.sum(all_w * np.exp(2j * np.pi * cents / 100.0)) / np.sum(all_w)
        if np.abs(lock) > 0.35:         # the song sits on twelve-tone pitches
            div, tune = 12, float(np.angle(lock) / (2.0 * np.pi) * 100.0)
    recipe["div"], recipe["tune"] = div, round(tune, 1)
    fine, bar = div // 12, 4 * spb
    tones: List[List[List[int]]] = []
    kept_at: List[Dict[int, Tuple[int, int]]] = []
    for s, (f, p, band, share) in enumerate(picked):
        before = kept_at[s - 1] if s else {}
        last_bar = kept_at[s - bar] if s >= bar else {}
        cand: Dict[int, Tuple[float, int, int, float]] = {}
        for i in range(f.size):
            idx = int(round(div * (np.log2(f[i] / 440.0) - tune / 1200.0)))
            semi = idx // fine
            loud = 10.0 * np.log10(p[i] * _ear_weight(f[i]) + 1e-15)
            # A note that is already sounding, or that sounded here a bar
            # ago, wins a close call: notes hold and songs repeat.
            if semi in before:
                loud += 2.0 * thrift + 1.0
                if fine > 1 and abs(before[semi][0] - idx) <= 1:
                    idx = before[semi][0]
            if semi in last_bar:
                loud += 1.5 * thrift
            if tone_hz(idx, recipe) >= edges[0] and (semi not in cand or loud > cand[semi][0]):
                cand[semi] = (loud, idx, int(band[i]), float(min(share[i], 1.0)))
        best = sorted(cand.items(), key=lambda q: -q[1][0])[:voices]
        got = np.zeros(n_bands)
        for _, (_, _, bnd, sh) in best:
            got[bnd] += sh
        # With no tone to carry it, a tonal band would come back as pure hiss.
        bare = got <= 0.0
        first[s][bare] *= np.maximum(hiss[s][bare], 0.3)
        second[s][bare] *= np.maximum(hiss[s][bare], 0.3)
        now: Dict[int, Tuple[int, int]] = {}
        for semi, (_, idx, bnd, sh) in best:
            part = sh * min(1.0 - hiss[s][bnd], 0.98) / max(got[bnd], 1e-9)
            exact = -10.0 * np.log10(max(part, 1e-4)) / SHARE_DB
            q = int(np.clip(round(exact), 0, 8))
            held = before.get(semi) or last_bar.get(semi)
            if held and abs(held[1] - exact) < 0.5 + 0.3 * min(thrift, 1.5):
                q = held[1]
            now[semi] = (idx, q)
        kept_at.append(now)
        tones.append([[idx, q] for _, (idx, q) in sorted(now.items())])
    lev, end = _fit_levels(first, second, bar, 1.5 * thrift, edges)
    recipe["lev"], recipe["end"], recipe["tones"] = lev.tolist(), end.tolist(), tones
    return recipe


QUALITY = {
    # voices, thrift
    "tiny": (4, 3.0),
    "normal": (8, 1.0),
    "high": (14, 0.5),
}


def equation_text(recipe: Dict[str, Any], start: int = 0, steps: Optional[int] = None) -> str:
    """The equations written out, one line per sounding part of each step."""
    spb = int(recipe["spb"])
    last = len(recipe["lev"]) if steps is None else min(len(recipe["lev"]), start + steps)
    lines = step_lines(recipe, len(recipe["lev"]))
    drops = find_drops(recipe)
    out = [
        f"# {recipe['name']} - beat equations",
        f"# {recipe['bpm']:g} BPM, first step at {lines[0]:.4f} s, {spb} steps per beat"
        + (f", drop at {', '.join(f'{d:.2f}' for d in drops)} s" if drops else ""),
        "# y(t) = the sum of the lines whose step contains t",
        "# u runs 0 to 1 across its step, v across a third of a step, d is seconds since v = 0",
        "# hiss[a-b] is unit-RMS noise between a and b Hz",
        "",
    ]
    low = {v: bass_segments(recipe, v) for v in ("bass", "kick")}
    edges = recipe["edges"]
    for s in range(start, last):
        out.append(f"step {s}  (beat {s / spb + 1:.2f}, t = {lines[s]:.4f} s)")
        seg = (lines[s + 1] - lines[s]) / BASS_SUB
        for voice, k in ((v, k) for v in low for k in range(BASS_SUB)):
            g = low[voice][s * BASS_SUB + k]
            if g["amp"] > 0.0:
                bend = (g["f1"] - g["f0"]) / (2.0 * seg)
                out.append(
                    f"  {voice}   {g['amp']:.4f} * 10^({-g['drop'] / 20:+.2f}*v) * "
                    f"sin(2*pi*({g['f0']:.2f}*d {bend:+.1f}*d^2 + {g['phase']:.3f}))")
        by_band: Dict[int, List[str]] = {}
        left = [1.0] * (len(edges) - 1)
        for idx, share in recipe["tones"][s]:
            f = tone_hz(idx, recipe)
            b = min(max(int(np.searchsorted(edges, f, side="right")) - 1, 0), len(left) - 1)
            p = 10.0 ** (-SHARE_DB * share / 10.0)
            left[b] -= p
            by_band.setdefault(b, []).append(
                f"{np.sqrt(2.0 * p):.2f}*cos(2*pi*{f:.2f}*t + {tone_phase(idx):.2f})")
        for b in range(len(left)):
            amp = level_amp(recipe["lev"][s][b])
            if amp < 1e-4:
                continue
            fall = (recipe["end"][s][b] - recipe["lev"][s][b]) * LEVEL_DB / 20.0
            parts = by_band.get(b, [])
            if left[b] > 0.02:
                parts = parts + [f"{np.sqrt(left[b]):.2f}*hiss[{edges[b]}-{edges[b + 1]}]"]
            out.append(f"  band   {amp:.4f} * 10^({fall:+.2f}*u) * ( {' + '.join(parts)} )")
    return "\n".join(out) + "\n"


__all__ = ["analyze", "render", "find_grid", "find_drops", "equation_text",
           "bass_segments", "bass_hz", "step_lines", "tone_hz", "level_amp",
           "band_noise", "master",
           "QUALITY", "FORMAT", "VERSION", "SR"]
