# M2M (RES): Mathematical Audio Reverse Engineering and Multi-Formula Studio

<p align="left">
  <a href="https://github.com/Biswajit-Sahoo-13/Muisc2Math/actions/workflows/ci.yml"><img src="https://github.com/Biswajit-Sahoo-13/Muisc2Math/actions/workflows/ci.yml/badge.svg" alt="CI: lint + 3-OS test matrix + provenance + wheel" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/DSP-librosa%20%7C%20scipy%20%7C%20soundfile-005571?style=flat-square&logo=scipy&logoColor=white" alt="DSP Core" />
  <img src="https://img.shields.io/badge/Repository-Biswajit--Sahoo--13%2FMuisc2Math-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub Repository" />
  <img src="https://img.shields.io/badge/Architecture-M2M%20(RES)-6c5ce7?style=flat-square" alt="Architecture" />
  <img src="https://img.shields.io/badge/License-MIT-2ecc71?style=flat-square" alt="MIT License" />
  <a href="https://hub.xerj.org/contributors/Biswajit-Sahoo-13"><img src="https://hub.xerj.org/contributors/Biswajit-Sahoo-13/badge.svg" alt="XERJ Corpus Hub contributor" /></a>
</p>

> A mathematically rigorous digital signal processing (DSP) pipeline that reverse-engineers continuous instrumental and polyphonic audio files ($x(t)$) into compact analytical equations (JSON), reconstructing synthetic audio ($\hat{x}(t)$) using **Dictionary-Based Sparse Modeling**, **Constant-Q Spectrograms**, **Sinusoidal Modeling Synthesis (SMS)**, and an interactive **Multi-Track Equation DAW**.

## Turn a song into equations

<img src="docs/images/player.jpg" alt="The player: a waveform on graph paper, the cosine waves that make it, and switches for quality and pitch range" width="360" align="right" />

```bash
git clone https://github.com/Biswajit-Sahoo-13/Muisc2Math.git
cd Muisc2Math
pip install -e .
m2m serve                       # open http://127.0.0.1:8765/beat and drop a song on the page
m2m beat -i song.mp3 -o out     # or on the command line
```

The page plays the song from its equations, shows them while they sound, and
compares them with the original. Everything runs on your computer.

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Installation](INSTALL.md)

This project is listed in the [XERJ Corpus Hub](https://hub.xerj.org/corpus/biswajit-sahoo-13--muisc2math),
an open library of source code that AI coding agents search before they write code.

<br clear="right" />

## The radio

<a href="https://biswajit-sahoo-13.github.io/Muisc2Math/"><img src="docs/images/radio.jpg" alt="The website: a silver radio with a glass that shows the equations of the song, two knobs, a cassette, four keys and a tuner" width="100%" /></a>

**[Open the radio](https://biswajit-sahoo-13.github.io/Muisc2Math/)**. It runs in the browser, and there is nothing to
install. Scroll, and it opens to show how a song becomes waves.

- Drop in a song, an MP4 video, an `.m2m` file or a text of equations, and turn a
  knob to choose how many waves play.
- Read your song as equations, right below the radio: all of it, 99.8% of its power, as lines like
  `mid(t-1.486077)*(812cos48-455cos59+312cos70)`, with `cos` or with `e` and `i`. Change a
  number and hear it. Or a short version with one line for each sound:
  `0.12*exp(-19*(t-0.5))*cos(2*pi*55*(t-0.5))*(0.5<t<0.9)`.
- Check that nobody cheats: **Open in Dollchan** plays the equations in
  [dollchan.net/bytebeat](https://dollchan.net/bytebeat/), a player that is not ours and gets
  nothing but the text. A saved `.txt` can also be pasted there as it is, with `Funcbeat` and
  `44100Hz`.
- Take your song apart: the band's players are its kick, clap, hats, bass, chords and
  melody. Pull one out, or let the band's own drums follow the song's beat.
- Save it as `.m2m`. Levels writes your song in up to four qualities, reads each file back
  and shows how much is left. Three minutes take 1.2 to 1.8 MB at 99% and more, about half
  of what YouTube sends, or 0.3 MB if it only has to be recognised.
- Type or paste an equation with `sin`, `cos`, `exp` or complex numbers, and hear it.

**YouTube links**: YouTube gives its sound to no website. Paste a link next to the heading,
and the page lets you choose:

- **Listen along**, with nothing to install: the video plays in a small window, you share its
  sound in Chrome or Edge, and the radio takes it in. It lasts as long as the song.
- **In the background**: the engine on your own computer fetches it in a few seconds.

There are two engines to choose from:

- **On Windows, without Python:** get
  [`Music2Math-engine.exe`](https://biswajit-sahoo-13.github.io/Muisc2Math/Music2Math-engine.exe)
  (110 KB), open it once and press *Set it up*. It gets [yt-dlp](https://github.com/yt-dlp/yt-dlp)
  (about 23 MB) from its own page, keeps it only if the fingerprint is the published one, and
  lets the radio's page start it from then on; your browser asks first. You remove it in Windows'
  list of apps. The program is not signed, so Windows warns the first time: *More info*, then
  *Run anyway*. Its source is one file, [`engine/windows/Engine.cs`](engine/windows/Engine.cs),
  and `python tools/build_windows_engine.py` builds it with the compiler that is part of Windows.
- **With Python, on any system:**

  ```bash
  pip install yt-dlp              # a separate program that reads YouTube
  python src/engine.py start      # starts the engine without a window and opens the radio
  ```

  On Windows, `start-radio.bat` does the same with a double-click. The first time it asks whether
  the web page may start the engine by itself; that registers `music2math:` links for your
  account, and `python src/engine.py forget` takes it back. `python src/engine.py stop` ends it.

Either engine listens to your own computer only, and ends by itself after three hours without work.

YouTube's terms allow copies only with permission: use it for your own videos and for free
ones, such as Creative Commons.

It is plain HTML and JavaScript without a build step or a database, so any web server
can host the folder [`site/home/`](site/home/). The page loads [three.js](https://threejs.org) (MIT) from cdnjs, and Zalando
Sans and STIX Two (both OFL) from Google Fonts. Your song never leaves your computer.

> **Three ways to turn a song into equations.**
>
> **Wave equations** (`m2m beat`, [docs/WAVE_EQUATIONS.md](docs/WAVE_EQUATIONS.md)): any song as a sum of short cosine waves, clean enough to listen to. *MONA LISA* (16.4 MB) becomes 2.1 MB and keeps 99.1% of the waveform's power. For the same measured quality Opus needs 1.15 to 1.48 times the bytes on average, MP3 1.35 to 1.65 times.
>
> **Beat equations** (`m2m beat --quality normal`, [docs/BEAT_EQUATIONS.md](docs/BEAT_EQUATIONS.md)): the song's own tempo, hits, bass line and drop in a few kilobytes. All 2:17 of *MONA LISA*, a 16.4 MB FLAC, becomes **24.9 KB** and plays in any browser, with 92% of its hits within 30 ms and 98% of its held bass in tune. It is a version of the song, not the recording: voices turn into tones.
>
> **The RES engine** (`m2m res`): a close fit you can read, edit and re-render, scored on the **fidelity benchmark** (*the original = 100%*, four pillars: tone / spectrum / bands / loudness). A dense mastered hip-hop mix reaches **~70%**, a pure tonal song **86%**, a pure noise-percussion song **4.8%** (the honest information-theoretic floor). As playable files its equations weigh 7-23 KB per ten seconds of the frozen fixtures. The measured story: [docs/BEYOND_THE_LIMITS.md](docs/BEYOND_THE_LIMITS.md), [docs/PHYSICS_ROADMAP.md](docs/PHYSICS_ROADMAP.md), [docs/NOTE_LAYER.md](docs/NOTE_LAYER.md).

---

## Table of Contents

- [System Architecture & Dual Engine Framework](#system-architecture--dual-engine-framework)
  - [The RES Production Pipeline](#the-res-production-pipeline)
  - [The Equation Discovery Engine](#the-equation-discovery-engine)
- [Core Architecture and Engineering Principles](#core-architecture-and-engineering-principles)
  - [1. Spectrogram Mathematical Precision](#1-spectrogram-mathematical-precision)
  - [2. Polyphonic Peak Tracking vs Argmax Collapse](#2-polyphonic-peak-tracking-vs-argmax-collapse)
  - [3. 3-Tier Formula Architecture](#3-3-tier-formula-architecture)
- [Mathematical Formulations and Partial Atom Schema](#mathematical-formulations-and-partial-atom-schema)
  - [Continuous and Damped Cosines](#continuous-and-damped-cosines)
  - [Glide Trajectories with Quadratic Phase Correction](#glide-trajectories-with-quadratic-phase-correction)
  - [Class B Harmonic Strings](#class-b-harmonic-strings)
  - [Class C Modal Bundles and Class C++ / E Noise](#class-c-modal-bundles-and-class-c--e-noise)
  - [Partial Atom Schema Reference](#partial-atom-schema-reference)
  - [Tier 1 Acoustic Formula Bank](#tier-1-acoustic-formula-bank)
- [Physics Models, Refiners, and Flag Gates](#physics-models-refiners-and-flag-gates)
  - [Phase Origin Re-Referencing](#phase-origin-re-referencing)
  - [Main-Lobe Brent Refinement](#main-lobe-brent-refinement)
  - [Analytic Log-Linear Envelope Fitting](#analytic-log-linear-envelope-fitting)
  - [Heterodyne De-Chirp Demodulation](#heterodyne-de-chirp-demodulation)
  - [Whistle Suppression and Caustic Shadowing](#whistle-suppression-and-caustic-shadowing)
  - [Flag-Gated Physics and Environment Variables](#flag-gated-physics-and-environment-variables)
- [High-Fidelity Reconstruction: Sinusoidal Modeling Synthesis](#high-fidelity-reconstruction-sinusoidal-modeling-synthesis)
  - [Measured Benchmarks and Correction Values](#measured-benchmarks-and-correction-values)
  - [What Material Does This Reconstruct Best?](#what-material-does-this-reconstruct-best)
  - [Will It Work on Your Song?](#will-it-work-on-your-song)
  - [Where This Product Shines — and Where It Does Not](#where-this-product-shines--and-where-it-does-not)
  - [What the Metrics Mean](#what-the-metrics-mean)
  - [Performance and Footprint](#performance-and-footprint)
  - [Measured Limits (Not Projections)](#measured-limits-not-projections)
  - [Attribution of the +0.8437 Recovery](#attribution-of-the-08437-recovery)
- [Closed-Loop Error Correction and Alignment](#closed-loop-error-correction-and-alignment)
  - [Multi-Stage Alignment Pipeline](#multi-stage-alignment-pipeline)
  - [Energy Guard and Objective Function Constraints](#energy-guard-and-objective-function-constraints)
- [Reverse Engineering and Synthesis (RES) Engine](#reverse-engineering-and-synthesis-res-engine)
  - [The Production Loop and Tournament Bank](#the-production-loop-and-tournament-bank)
  - [LLM Hypothesis Proposers with Machine-Checked Receipts](#llm-hypothesis-proposers-with-machine-checked-receipts)
- [The Fidelity Benchmark and the Exact Mode](#the-fidelity-benchmark-and-the-exact-mode)
  - [The 4-Pillar Fidelity Benchmark](#the-4-pillar-fidelity-benchmark)
  - [The Exact Mode](#the-exact-mode)
- [Beat Equations: A Song in a Few Kilobytes](#beat-equations-a-song-in-a-few-kilobytes)
- [The Note Layer: Frequency-Native Equations](#the-note-layer-frequency-native-equations)
- [Handing This Project to an AI Agent](#handing-this-project-to-an-ai-agent)
- [Installation and Environment Setup](#installation-and-environment-setup)
  - [Prerequisites](#prerequisites)
  - [Virtual Environment Setup](#virtual-environment-setup)
  - [Tiered Package Installation](#tiered-package-installation)
  - [Unified Command Execution (python main.py and m2m)](#unified-command-execution-python-mainpy-and-m2m)
- [Multi-Interface Operational Usage Guide](#multi-interface-operational-usage-guide)
  - [1. CLI Reference & Execution Examples](#1-cli-reference--execution-examples)
    - [Flagship RES Subcommand (34 Flags)](#flagship-res-subcommand-34-flags)
    - [The 4-Preset Registry](#the-4-preset-registry)
    - [Complete 24-Subcommand Summary Table](#complete-24-subcommand-summary-table)
  - [2. Interactive Web Studio (app.py)](#2-interactive-web-studio-apppy)
  - [3. Local API Server (src/res_server.py)](#3-local-api-server-srcres_serverpy)
  - [4. Browser Extension (extension/)](#4-browser-extension-extension)
- [Testing and Verification Guide](#testing-and-verification-guide)
  - [Full Pytest Suite Execution](#full-pytest-suite-execution)
  - [The 10 Architectural Test Domains (All 94 Test Files)](#the-10-architectural-test-domains-all-94-test-files)
  - [Defect-Driven Development (Pinned Defects D9-D15)](#defect-driven-development-pinned-defects-d9-d15)
  - [Browser Extension Self-Test](#browser-extension-self-test)
  - [Scoreboard Provenance Verification](#scoreboard-provenance-verification)
  - [Bug-Class Code Linting](#bug-class-code-linting)
- [Project Directory Architecture](#project-directory-architecture)
- [License and Attribution](#license-and-attribution)

---

## System Architecture & Dual Engine Framework

The system ships **two complementary engines sharing a unified DSP analysis front-end**:

1. **The RES Production Pipeline (`main.py res`, `src/res_loop.py`):** The flagship reverse-engineering engine that converts full polyphonic tracks into analytic partial ledgers, iterates through coordinate lifting and hypothesis tournaments under a referee loop, and synthesizes verifiable audio scored on the 4-pillar fidelity benchmark.
2. **The Equation Discovery Engine (`main.py discover-equations`, `src/formula_bank.py`):** The symbolic regression subsystem that hunts closed-form acoustic formulas, balancing mean-squared error (MSE) against Abstract Syntax Tree (AST) complexity along a Pareto boundary.

### The RES Production Pipeline

The production pipeline decomposes continuous audio $x(t)$ into parametric mathematical equations across three distinct stages:

```mermaid
flowchart TD
    A["Raw Audio Input x(t)"] --> S["Stem Separation (optional)<br/>Demucs or HPSS band split"]

    subgraph Evidence ["1. Evidence (beat-aware)"]
        S --> B["Multi-Resolution Analysis<br/>(CQT + Reassigned STFT + STFT)"]
        B --> C["Polyphonic Peak Tracking & Salience"]
        C --> E["Beat-Aware Sections +<br/>First-Pass Partials (evidence ledger)"]
    end

    subgraph Loop ["2. The Loop (per section, per iteration)"]
        E --> L1["Coordinate Lifter<br/>(amplitude, phase, decay, frequency)"]
        L1 --> J1["Joint TRF Refiner (optional)<br/>collision clusters < 10 Hz"]
        J1 --> T["Hypothesis Tournament<br/>harmonic strings - percussive bundles<br/>filtered/LPC noise + band-envelope layers"]
        T --> R{"Referee<br/>corr + LSD + onset gates<br/>(spectral lane for stochastic classes)"}
        R -->|accepted| K["Commit + ledger receipt"]
        R -->|rejected| L1
        K --> NL["Note Layer: beat pairs,<br/>12-TET snap, 808 note events"]
        K --> CH["Chase: noise-layer matching pursuit<br/>on the remaining residual"]
    end

    subgraph Ship ["3. Shipped Render + Benchmark"]
        K --> O["OLA Crossfades + Smoothstep<br/>Seam Repair (de-click)"]
        O --> P["Loudness Parity<br/>(per-section gain, rms or ls)"]
        P --> Q["Fidelity Benchmark<br/>tone - spectrum - bands - loudness<br/>(original = 100%)"]
        Q --> OUT1["Equations<br/>(.m2m file, ~70% fidelity)"]
        Q --> OUT2["Exact Mode<br/>+ residual = the original's samples"]
    end
```

#### Stage 1: Evidence Stage (Sectioning, Multi-Resolution & Phase Alignment)
- **Tri-Mode Stem Separation (`src/res_evidence.py`):**
  - *Native DSP Partition of Unity:* Zero-phase 4th-order Butterworth low-pass filter (`scipy.signal.sosfiltfilt`, $<120\text{ Hz}$) combined with Harmonic-Percussive Source Separation (HPSS). Guarantees perfect acoustic reconstruction $y_{\text{bass}} + y_{\text{drums}} + y_{\text{vocals}} + y_{\text{other}} = y$ to machine precision ($<10^{-12}$).
  - *Deep-Learning Demucs Separation:* External subprocess integration (`--stems demucs` or `--stems auto`) isolating 4 musical stems via Hybrid Transformer models.
  - *Directory Ingestion:* Accepts pre-separated stem directories directly (`--stems <path>`).
- **Multi-Resolution Spectral Analysis (`src/res_evidence.py`):**
  - Low band ($<250\text{ Hz}$, $N=4096$): dense frequency resolution for fundamental bass notes.
  - Mid band ($250\text{--}2000\text{ Hz}$, $N=2048$): balanced temporal and spectral resolution for chords and vocals.
  - High band ($>2000\text{ Hz}$, $N=512$): high temporal precision for percussive attacks and sibilance, protected by a reserved high-frequency track quota preventing spectral tilt starvation.
- **Beat-Aware Sectioning:** Audio is cut into musical sections ($\sim 2.5\text{ s}$ or beat-quantised via multi-band spectral flux) to align optimization windows with musical timing.
- **Phase Origin Re-Referencing (`src/res_evidence.py`):**
  Resolves the fundamental coordinate mismatch between analysis window centers and section start boundaries:
  $$\Delta \phi = 2\pi f (t_{\text{origin}} - t_{\text{sec\_start}}) \quad \text{(for static and damped sinusoids)}$$
  $$\Delta \phi = 2\pi (f - f_{\text{ref}}) (t_{\text{origin}} - t_{\text{sec\_start}}) \quad \text{(for glides)}$$
  This correction recovers $+0.8095$ correlation on full mixes, preventing destructive inter-frame phase rotation.

#### Stage 2: The Loop & Hypothesis Tournament (`src/res_loop.py`, `src/res_bank.py`)
- **Coordinate Lifter:** Greedy matching pursuit refitting amplitude, phase, exponential decay rate, and frequency per section.
- **Joint TRF Refiner (`--joint-refine`):** Clustered trust-region reflective least-squares optimization over partials within $\le 10\text{ Hz}$ to decouple colliding sub-bass unisons without flanging.
- **Hypothesis Tournament:** Compares and proposes mathematical structures across 5 distinct model families:
  - *Class B:* Inharmonic harmonic strings (stiff string physical models).
  - *Class C:* Modal percussive bundles (exponentially decaying modal strike clusters).
  - *Class C++:* Shaped stochastic filtered noise with temporal envelope tracking.
  - *Class E:* Autoregressive LPC formant noise for sustained breath and resonance.
  - *Class D:* Sibilance burst models for vocal plosives and high-frequency friction.
- **Dual-Lane Referee:**
  - *Time-Domain Gate:* Demands strict reduction in residual energy and waveform correlation improvement beating overfit noise margins:
    $$\Delta E > \epsilon E_y + \frac{k \cdot p}{n} E_{\text{resid}}$$
  - *Spectral Acceptance Lane (`--spectral-lane`):* Evaluates stochastic classes on Log-Spectral Distance (LSD) and multi-resolution STFT rather than raw time-domain phase alignment.
- **Note Layer (`src/note_layer.py`):** Detects beat pairs ($|f_1 - f_2| \le 15\text{ Hz}$, $\le 60\text{ cents}$), snaps carriers to 12-TET tuning ($\le 25\text{ cents}$), and segments discrete 808 sub-bass note events.

#### Stage 3: Packaging, Shipped Render & Exact Mode
- **Continuous Hann Overlap-Add (OLA):** Raised-cosine crossfading between sections eliminating edge clicks.
- **Smoothstep Seam Repair:** Applies $C^1$-continuous $u^2(3-2u)$ polynomial repair across section seams when boundary jumps exceed $3\times$ the median step delta, eliminating 13.8× jump clicks.
- **Loudness Parity (`--energy-parity`):** Calibrates per-section output gain in `rms` mode (loudness parity) or `ls` mode (least-squares optimal).
- **Exact Mode (`src/exact_codec.py`):** Stores what the equations miss as an integer residual on the source's own PCM grid. Adding it back returns the original's samples, checked by a CRC.
- **4-Pillar Fidelity Benchmark (`src/fidelity.py`):** Evaluates overall fidelity against the original reference ($100\%$) across Tone, Spectrum, Bands, and Loudness.

### The Equation Discovery Engine

The symbolic-regression subsystem hunts closed-form formulas (Pareto trade-off between fit error and expression complexity) — the path the bytebeat and formula-bank tools build on:

```mermaid
flowchart TD
    A["Raw Audio Input x(t)"] --> B["Multi-Resolution DSP Analysis"]
    B --> C["Polyphonic Peak Tracking & Salience"]
    C --> D1["Tier 1: Acoustic Formula Bank"]
    C --> D2["Tier 2: Symbolic Regression (Genetic Search)"]
    C --> D3["Tier 3: Dynamic & Bytebeat Generators"]
    D1 --> E["Beam Search & L-BFGS-B Optimization"]
    D2 --> E
    D3 --> E
    E --> F["Pareto Front Selection (MSE vs AST Complexity)"]
    F --> G["Formula JSON + Rendered Audio"]
```

---

## Core Architecture and Engineering Principles

### 1. Spectrogram Mathematical Precision

Standard audio analysis setups default to linear Short-Time Fourier Transforms (STFT), creating fundamental resolution mismatches across the human auditory spectrum:

- **Python + `librosa` Discovery Core:** 100% of the equation fitting, parameter optimization, and synthesis logic is implemented directly in code without black-box proprietary dependencies.
- **`librosa.cqt` (Constant-Q Transform):** Spaces frequency bins logarithmically matching the Western musical scale (12 or 36 bins per octave). Low octaves receive dense frequency resolution to isolate fundamental bass notes, while upper octaves maintain high temporal precision.
- **`librosa.reassigned_spectrogram`:** Reassigns blurred energy centers using phase derivatives back to their exact instantaneous frequency and temporal coordinates, eliminating windowing smearing.
- **`librosa.stft` (Short-Time Fourier Transform):** Spaced linearly (5.38 Hz per bin). Used specifically to verify high-frequency overtone structures once fundamental frequencies are identified.

### 2. Polyphonic Peak Tracking vs Argmax Collapse

Many naive transcription pipelines apply global peak collapsing:

```python
pitches, magnitudes = librosa.piptrack(...)
idx = magnitudes.argmax(axis=0)  # Destroys polyphony
```

Collapsing across `axis=0` forces the spectrum into a single dominant frequency bin per frame, discarding concurrent harmonic layers, chords, and basslines. M2M (RES) resolves this via **per-frame multi-peak tracking** using `scipy.signal.find_peaks` across logarithmically spaced semitone bins, ensuring complete polyphonic retention.

### 3. 3-Tier Formula Architecture

Instead of allocating dozens of pure sine oscillators to reconstruct harmonic overtones (which leads to equation bloat), M2M uses a compact acoustic dictionary hierarchy:

```mermaid
graph TD
    subgraph T1 ["Tier 1: Built-in Acoustic Formula Bank"]
        F1["Pure Sine: x(t) = A * exp(-λt) * sin(2π f0 t)"]
        F2["Sawtooth (Arctan/Cot): x(t) = (2A/π) * exp(-λt) * arctan(cot(π f0 t))"]
        F3["Harmonic Power Saw: x(t) = A * exp(-λt) * Σ (1/h^p) * sin(2π h f0 t)"]
        F4["Soft-Square: x(t) = A * exp(-λt) * tanh(k * sin(2π f0 t))"]
        F5["FM Synthesis: x(t) = A * exp(-λt) * sin(2π f0 t + I * exp(-2λt) * sin(4π f0 t))"]
        F6["Inharmonic Series: x(t) = A * exp(-λt) * Σ (1/h^p) * sin(2π h f0 sqrt(1 + B h^2) t)"]
    end

    subgraph T2 ["Tier 2: Automated Symbolic Regression"]
        SR["Genetic Evolutionary Search over Elementary Operators (+, *, sin, cos, tanh, exp)"]
    end

    subgraph T3 ["Tier 3: Dynamic and Bytebeat Generators"]
        BB["External Formula Scripts, Csound, and Bytebeat Share-Links (Dollchan Integration)"]
    end
```

---

## Mathematical Formulations and Partial Atom Schema

Every sound object discovered by the engine is mapped to an analytical equation. To avoid representation drift between analysis and resynthesis, all parametric atoms are governed by strict mathematical laws and verified against the partial schema (`src/partial_schema.py`).

### Continuous and Damped Cosines

Stationary and exponentially decaying sinusoidal partials (`src/res_synthesis.py`) are rendered via:

$$s(t) = A \cdot e^{-\lambda \max(t - t_0, 0)} \cdot \cos(2\pi f_0 t_{\text{fit}} - \phi) \cdot M(t)$$

where:
- $A \in \mathbb{R}^+$ is the linear peak amplitude.
- $\lambda \ge 0$ is the exponential decay rate ($1/\text{s}$). Partials with $\lambda = 0$ represent undamped continuous tones.
- $f_0$ is the refined fundamental frequency (Hz).
- $t_{\text{fit}} = t - t_{\text{origin}}$ anchors phase integration to the section's reference origin.
- $\phi$ is the initial phase angle in radians.
- $M(t) = \mathbf{1}_{[t_{\text{start}}, t_{\text{end}}]}(t)$ is the rectangular temporal support mask.

### Glide Trajectories with Quadratic Phase Correction

Continuous glides and portamento trajectories (`src/sinusoidal_model.py`, `src/res_synthesis.py`) interpolate frequency across discrete frame boundaries:

$$s(t) = G \cdot A(t) \cdot \cos(\theta(t) - \phi) \cdot M(t)$$

The instantaneous phase accumulator integrates instantaneous frequency trajectories:

$$\theta(t) = \int_0^t 2\pi f(\tau) \, d\tau + 2\pi(f_{\text{ref}} - f_{\text{anchor}}) t_{\text{fit}}$$

To eliminate intra-frame phase velocity mismatch, a quadratic intra-frame correction is applied across normalized frame time $u \in [0, 1]$:

$$\Delta \theta_{\text{intra}}(u) = -\pi u(1-u) \Delta f \Delta t$$

where $\Delta f = f_{k+1} - f_k$ and $\Delta t$ is the frame hop duration. This guarantees $C^1$-continuous phase continuity across arbitrary vibrato and glissando transitions.

### Class B Harmonic Strings

Inharmonic string instruments (pianos, plucked guitars, acoustic basses) follow the stiff-string dispersion model formulated by Valette & Cuesta (`src/res_bank.py`):

$$f_m = m f_0 \sqrt{1 + B m^2}, \quad m \in \{1, 2, \dots, M\}$$

$$\sigma_m = a + b f_m$$

$$s(t) = \sum_{m=1}^M A_m e^{-\sigma_m \max(t - t_0, 0)} \cos(2\pi f_m t_{\text{fit}} - \phi_m)$$

where $B$ is the dimensionless inharmonicity coefficient and $\sigma_m$ models frequency-dependent viscoelastic damping.

### Class C Modal Bundles and Class C++ / E Noise

- **Class C (Percussive Modal Bundles):** Models percussive strikes (kick drums, toms, woodblocks) as bundles of decaying modes sharing a synchronous onset timestamp $t_0$:
  $$s_{\text{modal}}(t) = \sum_{k=1}^K A_k e^{-\lambda_k (t - t_0)} \cos(2\pi f_k (t - t_0) - \phi_k) \cdot u(t - t_0)$$
- **Class C++ (Filtered Stochastic Noise):** Generates wideband unpitched acoustic textures (cymbals, hi-hats, snare wires):
  $$X(f) = \text{FFT}(\mathbf{w}_{\text{seed}}) \cdot H_{\text{band}}(f)$$
  where $\mathbf{w}_{\text{seed}}$ is deterministic white noise derived from an explicit PRNG seed, shaped by multi-band frequency profiles and modulated by dynamic temporal amplitude trajectories `band_traj`.
- **Class E (Autoregressive LPC Formant Noise):** Models colored vocal breath, bowed friction, and wind instrument noise through all-pole linear predictive filters:
  $$s_{\text{lpc}}(t) = \sum_{k=1}^p a_k s_{\text{lpc}}(t - k) + e(t), \quad e(t) \sim \mathcal{N}(0, \sigma^2)$$

### Partial Atom Schema Reference

The partial representation is a rigid schema, not an untyped dictionary. Defined centrally in `src/partial_schema.py` and strictly validated by `tests/test_partial_schema.py`:

| Category | Field Name | Type | Applicable Models | Description |
|---|---|---|---|---|
| **Common** | `model` | `str` | All | Registered model family: `"constant"`, `"damped"`, `"glide"`, `"filtered_noise"`, `"lpc_noise"` |
| | `frequency` | `float` | Tonal | Fundamental or center frequency in Hz |
| | `amplitude` | `float` | All | Linear peak amplitude |
| | `phase` | `float` | Tonal | Initial phase angle in radians |
| | `envelope_decay` | `float` | All | Exponential decay rate $\lambda$ ($1/\text{s}$) |
| | `envelope_t0` | `float` | All | Temporal onset timestamp in seconds |
| | `start_time`, `end_time` | `float` | All | Active temporal boundary window $[t_{\text{start}}, t_{\text{end}}]$ in seconds |
| **Tonal** | `envelope_a0` | `float` | Tonal | Pre-decay peak amplitude at $t=t_0$ |
| | `projection_gain` | `float` | Tonal | Analytic least-squares orthogonal projection scalar |
| | `freq_spread_hz` | `float` | Tonal | Frequency divergence bandwidth across overtone clusters |
| | `phase_origin` | `float` | Tonal | Analysis window coordinate origin for phase re-referencing |
| | `phase_ref_hz` | `float` | Tonal | Reference frequency used for coordinate transformation |
| | `window_end` | `float` | Tonal | Termination timestamp of the enclosing analysis window |
| | `trajectory_refined` | `bool` | `"glide"` | Flag confirming bounded Brent trajectory refinement |
| | `m` | `int` | `"constant"` | Harmonic overtone order ($m \in \mathbb{N}$) |
| **Stochastic** | `seed` | `int` | Noise | Deterministic PRNG seed ensuring bit-exact resynthesis |
| | `band_centers`, `band_mags` | `list` | `"filtered_noise"` | Bandpass center frequencies (Hz) and linear magnitudes |
| | `band_edges`, `band_traj` | `list` | `"filtered_noise"` | Filter cutoff boundaries and time-varying envelope arrays |
| | `lpc_coeffs`, `lpc_order` | `list`, `int` | `"lpc_noise"` | Autoregressive coefficients $a_k$ and filter order $p$ |
| | `sibilance` | `bool` | Noise | Distinguishes vocal sibilance bursts from ambient noise |
| **Shared** | `trajectory` | `list` | `"glide"` | Sequence of $(t, f(t))$ instantaneous coordinate points |
| | `unit_step` | `bool` | All | Enforces causal Heaviside step $u(t - t_0)$ at onset |
| | `note_group` | `str` | All | Links partials belonging to the same 808 note or beat pair |

### Tier 1 Acoustic Formula Bank

The Equation Discovery Engine (`main.py discover-equations`) fits analytical closed-form equations via L-BFGS-B optimization over the core formula library (`src/formula_bank.py`):

| Formula Class | Analytical Formulation | Optimization Parameters |
|---|---|---|
| **Pure Sine** | $x(t) = A e^{-\lambda t} \sin(2\pi f_0 t)$ | $A, \lambda, f_0$ |
| **Sawtooth (Arctan/Cot)** | $x(t) = \frac{2A}{\pi} e^{-\lambda t} \arctan(\cot(\pi f_0 t))$ | $A, \lambda, f_0$ |
| **Harmonic Power Saw** | $x(t) = A e^{-\lambda t} \sum_{h=1}^H \frac{1}{h^p} \sin(2\pi h f_0 t)$ | $A, \lambda, f_0, p, H$ |
| **Soft-Square (Tanh)** | $x(t) = A e^{-\lambda t} \tanh(k \sin(2\pi f_0 t))$ | $A, \lambda, f_0, k$ |
| **FM Synthesis** | $x(t) = A e^{-\lambda t} \sin(2\pi f_0 t + I e^{-2\lambda t} \sin(4\pi f_0 t))$ | $A, \lambda, f_0, I$ |
| **Inharmonic Series** | $x(t) = A e^{-\lambda t} \sum_h \frac{1}{h^p} \sin(2\pi h f_0 \sqrt{1 + B h^2} t)$ | $A, \lambda, f_0, p, B$ |

#### Benchmark Partial Recovery Results
Evaluated on a synthetic triad benchmark with known analytical parameters:

| Partial | Detected Parameters | Ground Truth | Absolute Frequency Error |
|---|---|---|---|
| A4 | 439.9993 Hz, A=0.4850, λ=1.0982 | 440.0000 Hz, A=0.4987, λ=1.1000 | < 0.001 Hz |
| C#5 | 554.3639 Hz, A=0.2806, λ=1.4495 | 554.3650 Hz, A=0.2909, λ=1.4500 | < 0.002 Hz |
| E5 | 659.2550 Hz, A=0.1990, λ=1.7976 | 659.2550 Hz, A=0.2078, λ=1.8000 | < 0.001 Hz |

---

## Physics Models, Refiners, and Flag Gates

To guarantee that reconstructed equations reflect authentic acoustics rather than numerical artifacts, M2M incorporates physics-grounded refiners and gating heuristics.

### Phase Origin Re-Referencing

In classical Sinusoidal Modeling Synthesis, analysis windows slide across time while tracking peaks relative to the center of each analysis frame $t_{\text{origin}}$. However, the production resynthesis engine renders partials on the musical section's coordinate timeline $t_{\text{sec\_start}}$.

If uncorrected, this coordinate mismatch introduces a destructive phase rotation of $2\pi f(t_{\text{origin}} - t_{\text{sec\_start}})$, rotating high frequencies through hundreds of arbitrary cycles. `src/res_evidence.py::_rephase_to_section` executes an analytical coordinate transform prior to loop entry:

$$\phi_{\text{corrected}} = \phi_{\text{raw}} - \Delta \phi \pmod{2\pi}$$

This single physical correction accounts for **+0.8095** of the +0.8437 waveform correlation recovery on full mixes (`mix_lost`).

### Main-Lobe Brent Refinement

STFT bin quantization introduces frequency estimation errors up to $\pm \frac{f_s}{2N}$. To achieve sub-Hertz precision, `src/sinusoidal_model.py::_main_lobe_refine` executes a bounded 1D Brent minimization constrained strictly within the Dirichlet sinc main lobe of the analysis window:

$$|df| < \frac{1}{T_{\text{window}}}$$

A coarse grid search with step size $\le \frac{0.40}{T_{\text{window}}}$ locates the primary bracket before Brent minimization, preventing convergence onto sidelobes (fixed in Defect D12).

### Analytic Log-Linear Envelope Fitting

Window edge tapering distorts frame amplitude measurements at partial onset and offset boundaries. Rather than taking raw boundary values, `src/sinusoidal_model.py::_fit_exponential_decay` discards edge-padded frames and performs linear regression over internal logarithmic magnitudes:

$$\ln A(t) = \ln A_0 - \lambda (t - t_0)$$

This yields unbiased physical damping rates $\lambda$ and stable initial amplitudes $A_0$.

### Heterodyne De-Chirp Demodulation

Rapid frequency sweeps (such as fast synth arpeggios and vocal glissandos) smear energy across multiple STFT bins. Heterodyne de-chirp demodulation (`src/sinusoidal_model.py`) shifts the partial down to complex baseband:

$$y_{\text{base}}(t) = y(t) \cdot e^{-j \theta_{\text{approx}}(t)}$$

The baseband signal is filtered through a 4th-order zero-phase Butterworth low-pass filter at $0.4 f_{\text{base}}$, and its unwrapped instantaneous phase is differentiated to reconstruct the exact instantaneous frequency trajectory $f(t)$ without tracking lag.

### Whistle Suppression and Caustic Shadowing

- **Anti-Birdie Whistle Suppression (`src/res_synthesis.py`):** Low-amplitude partials above 1000 Hz sustaining longer than 100 ms can create unmusical parasitic whistling artifacts. The engine enforces an exponential decay floor $\lambda \ge \lambda_{\text{min}}$ on high-frequency partials, terminating runaway whistles.
- **Caustic Corridor Shadowing (`src/sinusoidal_model.py`):** Upper vibrato harmonics frequently shatter into fragmented stationary caustics. Caustic shadowing links harmonic tracks $m \cdot f_0(t)$ with a multi-harmonic guard ($\ge 3$ harmonics) to protect vibrato continuity.

### Flag-Gated Physics and Environment Variables

To protect published scoreboard metrics against drift, experimental refiners and computational heuristics remain flag-gated until fully benchmarked:

| Flag / Environment Variable | Component | Default | Description |
|---|---|---|---|
| `M2M_EXCITER` | Exciter physics (`src/res_bank.py`) | Disabled (`0`) | Enables broadband strike bursts for percussive attacks |
| `RES_NO_HETERODYNE` | Demodulation (`src/sinusoidal_model.py`) | Enabled (unset) | Set to `1` to disable heterodyne de-chirp demodulation |
| `RES_NO_SHADOW` | Caustic tracking (`src/sinusoidal_model.py`) | Enabled (unset) | Set to `1` to disable caustic corridor shadowing |
| `RES_EXPAND_UNGATED` | Harmonic expansion | Disabled (unset) | Set to `1` to permit harmonic glide expansion for unrefined glides |
| `--polish` | CLI flag (`src/res_loop.py`) | Disabled (`False`) | Activates continuous decay refinement around grid points |
| `--mrstft-lane` | CLI flag (`src/res_loop.py`) | Disabled (`False`) | Activates multi-resolution STFT referee lane |
| `--joint-refine` | CLI flag (`src/res_loop.py`) | Disabled (`False`) | Activates trust-region reflective joint least-squares optimization |

---

## High-Fidelity Reconstruction: Sinusoidal Modeling Synthesis

Classic Sinusoidal Modeling Synthesis (SMS) forms the foundation of the high-fidelity reconstruction module:

$$s(t) = \sum_{k} A_k(t) \cdot \sin(\theta_k(t)), \quad \theta_k(t) = \int_0^t 2\pi f_k(\tau) \, d\tau$$

Phase is integrated continuously over time rather than sampled as a static scalar, ensuring zero phase discontinuity across frame boundaries.

### Measured Benchmarks and Correction Values

| Test Signal | Signal-to-Noise Ratio (SNR) | Pearson Waveform Correlation ($\rho$) |
|---|---|---|
| Stationary Pure Tone (440 Hz, 1.0 s) | **102.2 dB** | **1.00000** |
| Decaying Benchmark Triad (Sinusoids Only) | **44.46 dB** | **0.99998** |
| Decaying Benchmark Triad (Sines + Noise) | **41.38 dB** | **0.99996** |

Key architectural insights derived from empirical testing:
- **Refined Constant Frequency vs Instantaneous Trajectories:** Instantaneous STFT peak picking introduces approximately 0.1 Hz of frame-to-frame jitter. Integrating noisy instantaneous frequency leads to large phase drift. Stationary partials benefit from refined fixed frequencies (yielding 44.7 dB vs 10.2 dB).
- **Least-Squares Amplitude and Phase Projection:** Windowing offsets are compensated via simultaneous two-column orthogonal projection.
- **Analytic Log-Linear Envelope Fitting:** Envelopes are fitted to internal frame decay ($A(t) = A_0 e^{-\lambda t}$) rather than raw boundary-distorted frame gains.

### What Material Does This Reconstruct Best?

Measured, not assumed. The engine is a sinusoidal model, so what it can express is
what it reconstructs well — and the correlation tracks the **tonal energy
fraction** of the input at **r = +0.935** across the frozen fixture set:

| fixture | harmonic energy | percussive energy | correlation | LSD |
|---|---|---|---|---|
| `stem_other` | 91.5 % | 2.2 % | 0.7376 | 9.50 |
| `stem_vocals` | 82.3 % | 3.6 % | 0.7535 | 9.11 |
| `mix_lost` (full mix) | 79.9 % | 8.6 % | **0.8518** | **3.61** |
| `stem_bass` | 51.8 % | 20.3 % | 0.6160 | 3.03 |
| `stem_drums` | 3.1 % | 83.5 % | **0.4107** | 18.04 |

Synthetic probes, same engine, known musical character:

| material | correlation | LSD | partials | wall-clock |
|---|---|---|---|---|
| Plucked string (harmonic decay) | **1.0000** | 0.35 | 23 | 13 s |
| Four-on-the-floor beat (modelled kick + hat) | 0.9963 | 2.01 | 102 | 16 s |
| Linear sweep | 0.8738 | 5.25 | 27 | 23 s |
| Sustained organ | 0.8590 | 3.93 | 40 | 23 s |
| Sustained chord pad | 0.8495 | 3.01 | 33 | 14 s |
| Gated bass only | 0.5852 | 3.83 | 78 | 9 s |
| **Vibrato tone** | **0.5196** | 12.54 | 942 | 91 s |
| Snare roll | 0.4690 | 21.97 | 515 | 65 s |
| White noise | 0.2342 | 29.52 | 821 | 150 s |

**Best material:** sustained or exponentially decaying *harmonic* content with
stable pitch — plucked strings, organs, pads, clean bass, and tonal percussion
(a kick modelled as a decaying sine). The literature agrees: sinusoidal models
are "unreasonably effective" for tonal sound and inefficient for noise and
sudden transients (Sethares & Smith; Verma, Levine & Meng's S+N+T model).

**The vibrato result is not a fluke.** Vibrato is *tonal*, yet it is the worst
tonal case, because the engine's evidence stage separates harmonic from
percussive content by median filtering the spectrogram, which assumes harmonic
content forms *horizontal* structures. Vibrato and glissandos break that
assumption (Park & Lee, ISMIR 2015), so a vibrato-heavy signal is split
incorrectly before modelling even starts.

**Beats:** beat-quantised sectioning helps, and now helps *without* the old
collapse, because the phase origin is re-referenced to the section:

| sectioning | correlation | LSD | SNR | partials | wall-clock |
|---|---|---|---|---|---|
| beat-quantised | **0.8518** | **3.61** | **5.61 dB** | 391 | 213 s |
| fixed window | 0.8379 | 3.91 | 5.23 dB | 345 | 198 s |

**For demos and the pitch deck, lead with sustained harmonic material** — a
clean bass line, a chord pad, a plucked motif. Use the drum-heavy material as
the *honest limit* case, where the engine reports 0.41 and LSD 18 dB, because
that contrast is the argument for the transient/noise model rather than a
liability.

---

### Will it work on *your* song?

One number decides it: **the tonal energy fraction of the input.** The
correlation tracks it at **r = +0.935**, and the engine has no way to
represent what is not tonal. So:

| your material looks like | tonal energy | expect |
|---|---|---|
| ambient pad, organ, clean synth, plucked motif | 80–100 % | **0.75–1.00** — this is the sweet spot |
| a vocal or a clean bass line | 50–85 % | **0.60–0.80** |
| a full mix with drums | 40–80 % | **0.60–0.85**, and the drums are the part that suffers |
| a drum bus, a breakbeat, a noise texture | 0–20 % | **0.23–0.50** — use it as the honest limit, not the demo |

Two things raise the score and two things lower it, all measured:

- **Raises it:** unmastered or lightly processed source (a stem, a raw
  bounce), sustained/exponentially decaying notes, stable pitch, a single
  voice at a time.
- **Lowers it:** brickwall limiting and heavy saturation on the master
  (the waveform is already destroyed before we read it), a wide stereo
  image collapsed to mono, and dense percussion.

So: **give it the stem, not the master.** `stem_other` reconstructs at
0.7376 from 91.5 % tonal content; the same material inside the full mix
lands at 0.8518 for the whole 10 s but with the drums dragging the stem
figures down to 0.4107. Work on the harmonic layers and the engine is
strong; work on the percussion and it is telling you the truth.

---

### Where this product shines — and where it does not

**The output is not an audio file. It is a short set of equations you can
open, read, edit and re-render.** That is the product, and it is what
separates this from a codec, a stem separator or a mastering tool.

On the 10 s drum-stem fixture the whole reconstruction is **442 partials in
a 9.4 KB playable file, against 441 KB of raw audio — 47× smaller** — and
every number in it is a frequency, an amplitude, a phase, a decay, a support
window or a point on a glide. That compression is only useful if the numbers
mean something, and here they do.

**Where it shines:**

1. **Reverse engineering as an instrument.** "What *is* this sound,
   mathematically?" gets an answer you can read: a decaying cosine at
   381.563 Hz with λ = 0.999, not a black-box embedding.
2. **Resynthesis you can edit.** Change one partial's decay, re-render,
   hear the difference. The equation sheet is the source of truth, and the
   renderer honours it — `tests/test_res_replica.py` pins that the render
   reproduces the analyser's own model.
3. **Transparent analysis for MIR.** Because the model is explicit,
   everything downstream is inspectable: pitch tracks, note events,
   per-partial timing.
4. **Teaching and prototyping a generative instrument.** The equation
   language is the score format, so "write a new instrument" is writing
   equations, not training a model.

**Where it does not, stated plainly:**

- **It is not a codec and not a mastering tool.** 0.8518 waveform
  correlation on a dense master is not a transparent codec result, and
  anyone promising bit-accurate reconstruction from this representation
  is wrong. A finished commercial master caps near **0.65–0.75**
  correlation for *any* sum-of-sinusoids method, because brickwall
  limiting and microsecond phase jitter are not invertible.
- **It does not reconstruct percussion.** A kick, a snare and a hi-hat
  are not sums of sinusoids. 0.4107 on the drum stem, LSD 18.04 dB, and
  the residual has to carry the attack.
- **It does not preserve the room.** Reverb is not modelled; it lands in
  the residual.
- **It is not a stem separator.** Separation is a *pre-step*; the
  separated stems reconstruct worse than the mix does, because the mix's
  correlation is helped by everything in it.
- **It is not fast enough for real time.** See below.
- **It cannot track a moving pitch well yet.** A vibrato tone scores
  0.5196 using 942 partials, because a moving frequency is being
  approximated by many stationary ones. This is the largest remaining
  physics gap and the other agent is on it.

**The honest summary:** this is a *reverse-engineering* tool for tonal
material, not a universal audio codec. Feed it the harmonic layers of a
song and it gives you something remarkable — the music as maths. Feed it a
drum bus and it gives you the truth about a sum of sinusoids.

---

### What the metrics mean

Every number the engine prints is a row in `data/output/scoreboard.json`
pointing at a ledger produced by a real run. These are the four that
matter, and which to trust:

| metric | range | what it measures | trust it for |
|---|---|---|---|
| **waveform correlation** | 0–1 | how much of the reconstructed waveform matches, sample for sample | the single number, but it punishes transients hardest |
| **log-spectral distance (LSD)** | dB, lower is better | the average log-magnitude error across the spectrum — timbre | **timbre**, and it is the metric to watch for percussion |
| **onset correlation** | 0–1 | how well the *timing* of attacks matches | **timing**; the drums score 0.684 here, their best metric |
| **SNR / segmental SNR** | dB | energy of the residual against the signal, overall and per segment | energy; segmental SNR can be negative while correlation is fine, which means the residual is noisy rather than the reconstruction wrong |

Read them together. A drum stem at **0.4107 correlation but 0.684 onset
correlation** means *the hits are in the right place and their shape is
wrong* — a modelling problem, not a timing problem. A result with 0.80
correlation and **negative** segmental SNR means the residual is
energy-bloated rather than the reconstruction being wrong.

Two of them must never be mixed up:

- **Synthetic fixture (exact ground truth): corr 0.999921, SNR 38.03 dB,
  LSD 0.33.** This is the *representation's* ceiling when the input is
  exactly what a sum of sinusoids can express. It says the engine is not
  the limit.
- **Real material: 0.4107 – 0.8518.** This is the *engine's* limit on
  material that is not.

**The 2026-10-25 metrics upgrade** adds three first-class measures to
every ledger: the **fidelity benchmark** (`src/fidelity.py` — the
original = 100%, from four pillars: tone / spectrum / bands / loudness),
**MR-STFT** (multi-resolution spectral distance — sees textural errors a
single window misses) and **band_corr** (per-band correlation — *where*
in the spectrum the error lives). The benchmark table with the measured
extremes is in [The Fidelity Benchmark and the Exact Mode](#the-fidelity-benchmark-and-the-exact-mode).

---

### Performance and footprint

Measured on this machine, 8 workers, one 60 s input:

| | |
|---|---|
| end to end | **169 s** (73 s evidence, 94 s loop, 2 s render) |
| throughput | **0.355× realtime** — a 60 s song takes about 3 minutes |
| 90 s input | 224 s |
| peak memory | **2.7 GB** |
| worker scaling | 1 w 441 s, 4 w 207 s, **8 w 185 s**, 16 w 219 s |

Throughput does **not** improve past 8 workers, and 16 workers is worse
than 8. Inside the evidence stage, the refinement inner loop
(`refine_track` / `project` / `minimize_scalar`) is **98.4 %** of the
time; streaming the scorer was tried and rejected as 0.9 % of the total.
So: batch overnight, not interactively, and treat the Streamlit app as a
job runner rather than a live instrument.

---

### Measured Limits (Not Projections)

Every figure below is measured by `tools/bottleneck_scoreboard.py` on a frozen fixture set and recorded in `data/output/scoreboard.json`, with the exact command and the ledger path stored alongside it. Provenance is verified by `tools/verify_scoreboard.py`.

#### Canonical Scoreboard Benchmark: Label `after` (10 s, 6 iterations)

| Fixture | Signal Type | Pearson Correlation | Initial Correlation | SNR (dB) | Log-Spectral Dist (LSD dB) | Onset Correlation | Segmental SNR (dB) | Partials |
|---|---|---|---|---|---|---|---|---|
| `mix_lost` | Full Mix (*Metre - Lost.mp3*) | **0.851825** | 0.651107 | **5.607** | **3.611** | 0.538581 | -0.633 | 391 |
| `stem_vocals` | Vocal Stem (*MONA LISA*) | **0.753545** | 0.627144 | **3.600** | **9.112** | 0.477438 | 2.091 | 540 |
| `stem_other` | Instrumental Stem (*MONA LISA*) | **0.737649** | 0.638948 | **3.397** | **9.504** | 0.308074 | 1.726 | 347 |
| `stem_bass` | Bass Stem (*MONA LISA*) | **0.616000** | 0.518189 | **1.995** | **3.029** | 0.429034 | -4.249 | 109 |
| `stem_drums` | Drum Stem (*MONA LISA*) | **0.410701** | 0.179497 | **0.449** | **18.035** | 0.684113 | -0.398 | 442 |

#### Four Canonical Provenance Labels

| Label | Tree State / Provenance | `mix_lost` Correlation | Verification Status |
|---|---|---|---|
| `after` | Current production tree (full loop + phase-origin fix + acceptance gate) | **0.851825** | `consistent=True, improved=True` |
| `bisected_d2` | Production tree minus class-C gate hunk | **0.817686** | `consistent=True, improved=True` |
| `baseline_head` | Release commit re-run in-tree (pre-phase fix) | **0.008146** | `consistent=True, improved=False` (expected regression) |
| `baseline` | Historical reference baseline | **0.008146** | `consistent=True, improved=False` (expected regression) |

### Attribution of the +0.8437 Recovery

Reverting one file at a time against the release commit establishes the exact mathematical attribution of the recovery from $0.008146$ to $0.851825$:

1. **Phase Origin Re-Referencing (`src/res_evidence.py::_rephase_to_section`):** Accounts for **+0.8095** (95.9% of the recovery) on `mix_lost`. The SMS analysis window origin and the section start origin differed by hundreds of phase cycles; rotating the phase once at build time restored inter-section coherence.
2. **Class-C Modal Acceptance Gate (`src/res_bank.py`):** Accounts for **+0.0341** on `mix_lost`, while remaining slightly negative ($-0.0087$) on `stem_drums`. The gate prevents overfit noise insertion but was never the root cause of the initial collapse.
3. **Replica Invariant Guarantee:** `tests/test_res_replica.py` and `tests/test_res_phase_origin.py` pin the agreement between analyser parameters and RES resynthesis to $>0.98$ correlation (agreement $<10^{-11}\text{ rad}$), preventing future representation drift.

**2026-10-25 Engine Update Measured Milestones:**
- **The drums wall moved:** With real Demucs stems and stochastic noise physics, the drums stem of *MONA LISA* reconstructs at **0.79 correlation** (up from 0.4107 on the synthetic drum fixture) — demonstrating that input separation quality, not modeling capacity, was the previous constraint.
- **De-clicked and loudness-matched renders:** Continuous Hann OLA crossfades and smoothstep seam repair ($u^2(3-2u)$ eliminating a 13.8× boundary jump) run on every shipped render alongside RMS loudness parity (`--energy-parity --parity-mode rms`).
- **Exact mode:** Equations + residual return the source's own samples. (The first version did not: it scaled the residual to its own peak, and 44.6% of the samples of a real run came back up to two steps wrong — defect D14, fixed 2026-12-24.)
- **Frequency-native note layer:** Detects sub-bass 808 note events (e.g. $43.2 \to 42.3\text{ Hz}$ attack pitch drop), 12-TET carrier snapping, and detuned unison beat pairs.
- **Fidelity extremes:** Pure 12-TET tonal song hits **86.0%** (engine ceiling), while pure noise percussion lands at **4.8%** (information-theoretic floor).

---

## Closed-Loop Error Correction and Alignment

```mermaid
flowchart LR
    A["Raw Reference"] --> D["FFT Cross-Correlation"]
    B["Synthesized DAW Track"] --> C["RMS Level Matching"]
    C --> D
    D --> E["Lag Alignment (Δt)"]
    E --> F["Beat-Segmented Residual Refinement"]
    F --> G["Energy Guard Validation"]
    G --> H["Final High-Fidelity Output"]
```

### Multi-Stage Alignment Pipeline

1. **RMS Level Matching:** Peak-normalized stems are level-matched against the reference before computing difference signals.
2. **FFT Cross-Correlation Lag Alignment:** Global temporal offsets (often 20 to 60 ms in real recordings) are aligned via circular cross-correlation.
3. **Segmented Residual Correction:** Residual passes are executed on single-beat window partitions where stationary decay assumptions hold true.

### Energy Guard and Objective Function Constraints

Optimizing raw SNR can result in pathological behavior: emitting pure silence scores 0 dB. The M2M `energy_guard()` enforces:

$$\text{RMS}_{\text{candidate}} \in [0.35 \times \text{RMS}_{\text{ref}}, \, 3.0 \times \text{RMS}_{\text{ref}}]$$

Any correction candidate that collapses signal energy or causes runaway gain is rejected.

---

## Reverse Engineering and Synthesis (RES) Engine

### The Production Loop and Tournament Bank

The RES loop (`src/res_loop.py`) incorporates Phase 5 stabilization:

- **Raised-Cosine Hann Overlap-Add (OLA):** Replaced hard-boundary slicing with continuous Hann crossfades, eliminating transient edge clicks on vocal plosives and pads.
- **Gated Linear Predictive Coding (LPC) Noise:** LPC noise modeling is strictly gated by Spectral Flatness Measure (SFM) and Zero-Crossing Rate (ZCR). Clean sub-bass bypasses LPC modeling entirely.
- **Dampened Clustered Frequency Refinement:** Joint least-squares frequency shifts are clamped to $\pm 2.0$ Hz with quadratic regularization, eliminating bass phasing and flanging artifacts.
- **Log-Spectral Distance (LSD) Referee Metric:** Balances time-domain correlation with spectral fidelity, prioritizing auditory timbre matching over microsecond phase jitter.

> **Which of these actually run.** Since the 2026-10-24/25 engine update, the OLA seam smoother and the smoothstep seam repair run on **every shipped render** (raw section pastes clicked — measured as a 13.8× sample jump at a real boundary), the clustered joint refinement is wired behind `--joint-refine` (it decouples the detuned-808 collisions the per-partial lifter cannot), and loudness parity (`--energy-parity`, `--parity-mode ls|rms`) restores the shipped level, which the scale-invariant correlation referee never enforces. The LPC noise class is reached only with `--noise`, and its gate is calibrated on measurement rather than on the SFM threshold this list implies — whole-spectrum SFM is ~0 on real residuals and can never be the primary trigger, so the zero-crossing rate carries the gate. `docs/res_research.md` § Phase 7 records which claims are live and which are not.

### LLM Hypothesis Proposers with Machine-Checked Receipts

**An LLM may propose edits; it never decides.** `--provider` selects where hypothesis proposals originate:
- `numeric` (the default — continuous coordinate refit, no model in the loop)
- `auto` (auto-detects first working installed backend)
- `api` (any OpenAI-compatible HTTP endpoint; reads `OPENAI_API_KEY`)
- Installed agent CLIs: `agy`, `opencode`, `claude`, `gemini`, `qwen`, `codex`, `crush`, `goose`, `amp`, `ollama`.

Run `m2m llm-backends` (or `python main.py llm-backends --check`) to verify which backends are installed and responsive.

The architectural boundary is absolute: the language model returns **candidate edits to existing fitted partials** (amplitude, phase, decay, frequency offset, or prune) in a machine-checked JSON shape. The numeric refit executes, and **the referee scores the result under the exact same acceptance gate as a numeric iteration**. Any candidate that fails to improve correlation or decrease residual energy is rejected and rolled back. The CLI backends leverage their own local authentication; `--provider api` is stateless and tool-free. Every LLM iteration records an auditable receipt in `res_ledger.json` (backend ID, exact argv, exit code, duration, raw response, and individual rejected edits with failure reasons).

---

## The Fidelity Benchmark and the Exact Mode

### The 4-Pillar Fidelity Benchmark

Every reconstruction is scored on the **fidelity benchmark** (`src/fidelity.py`, report via `tools/fidelity_report.py`): *the original reference is 100%, ours is what?* The overall score is the mean of four orthogonal acoustic pillars:

| Pillar | Metric Formulation | Catches |
|---|---|---|
| **Tone** | Waveform Pearson correlation ($\rho$) | Time-domain shape agreement |
| **Spectrum** | $10^{-\text{MR-STFT}/20}$ | Tonal-vs-textural spectral errors across multiple window scales |
| **Bands** | Energy-weighted sub-band correlation | Frequency localization of residual error |
| **Loudness** | RMS energy parity ratio | Gain attenuation/amplification errors correlation is blind to |

Measured benchmark results across distinct musical extremes (`data/test_songs/`):

| Musical Material | Fidelity Benchmark | Measured Breakdown & Notes |
|---|---|---|
| Pure 12-TET tonal song | **86.0%** | Measured engine ceiling on ideal harmonic material (Tone 93.4%) |
| *Metre – Lost.mp3* (full mix, stems + parity) | **70.9%** | Mastered commercial hip-hop mix |
| *MONA LISA* (Demucs stems, 6 iters) | **70.6%** | Dense mastered trap production; drum stem achieves 0.79 correlation |
| Pure noise-percussion break | **4.8%** | Information-theoretic floor (Tone 0.0% by sinusoidal orthogonality) |

### The Exact Mode

The **exact mode** (`src/exact_codec.py`) stores what the equations miss, so that nothing is lost:

$$x(t) = \hat{x}_{\text{equations}}(t) + r(t)$$

For any PCM source (a decoded WAV, FLAC or MP3) both signals are taken to the source's own integer grid. The residual is an integer difference, FLAC-compressed, and adding it back returns **the original's own samples**, checked by a CRC. A different render is refused rather than turned into noise. For floating-point sources, or at 8 bits, the error is bounded by $\frac{\text{peak}}{2^{\text{bits}-1}}$ and the payload says it is not lossless.

```bash
m2m pack -i res_ledger.json --exact original.wav -o song.m2m
m2m unpack -i song.m2m -o back.wav        # the same samples as original.wav
```

**It does not beat FLAC.** On all five frozen fixtures equations + residual are 4% to 40% *larger* than plain FLAC of the same audio, because an independent render is mostly unrelated to the source sample by sample. Use it when you want the equations *and* the original in one file. Reproduce with `python tools/size_report.py`; the measured rows are in `data/output/_scoreboard/after/size_report.json`.

---

## Beat Equations: A Song in a Few Kilobytes

```bash
m2m beat -i song.mp3 -o out/beat --quality normal   # writes song.m2m, song.html, a WAV, the equations and a report
m2m unpack -i out/beat/song.m2m       # turns the .m2m back into sound
m2m serve                             # then open http://127.0.0.1:8765/beat and drop a song on the page
python tools/build_beat_page.py out/beat/*.m2m -o out/beat/songs.html   # all your songs on one web page
```

The song is cut on its own beat grid and every sixteenth note becomes one decaying equation, the form the "math remix" reels use:

$$y(t) = A\left(\tfrac{E}{A}\right)^{u}\sin\!\left(2\pi\left(f_0u + \tfrac{f_1-f_0}{2}u^2\right)+\varphi\right) + \sum_{\text{bands}} A_b\left(\tfrac{E_b}{A_b}\right)^{u}\big(\text{tones}_b(t) + \text{hiss}_b(t)\big)$$

Measured on the finished files by `src/beat_match.py`, which listens to both sounds and shares no code with the extractor:

| Song | Length | The file | As equations | Hits kept | Held bass in tune | Bass waveform | Drop: song / equations |
|---|---|---|---|---|---|---|---|
| *Metre – Lost*, whole song | 7:49 | 18.8 MB | 50.4 KB | 91.8% | 99.9%, 4.0 cents | 0.98 | 271.00 s / 271.02 s |
| *MONA LISA*, whole song | 2:17 | 16.4 MB | 24.9 KB | 91.5% | 98.2%, 11.8 cents | 0.97 | 4.02 s / 4.10 s |
| The "math remix" reel, from 0:20 | 0:15 | part of a video | 2,671 bytes | 68.5% | 99.3%, 10.5 cents | 0.95 | 7.82 s / 7.82 s |

`song.html` is a complete player with the song inside: it opens with a double-click, needs no server, and draws the equation while it plays. Its decoder produces the same samples as the Python renderer (`tests/test_beat_player_parity.py`). It also carries songs that were *written* as equations, among them the reel's drop with every sound an equation, 545 bytes.

**What it is not:** a copy of the recording. A voice on its own scores 34 on the fidelity benchmark, against 56 for the RES engine. How it works, the file format, the full comparison and the open problems: [docs/BEAT_EQUATIONS.md](docs/BEAT_EQUATIONS.md).

---

## The Note Layer: Frequency-Native Equations

Rather than treating frequencies purely as unconstrained floating-point numbers, the note layer (`src/note_layer.py`) extracts musical structures and writes equations natively:

- **Detuned Beat Pairs:** Identifies partial pairs within $\le 60\text{ cents}$ ($|f_1 - f_2| \le 15\text{ Hz}$) with overlapping temporal support. The ledger records their carrier frequency, beat rate $|f_1 - f_2|$, individual damping curves, and 12-TET carrier pitch. Detuned unisons are fundamental to bass punch and analog synth warmth.
- **12-TET Pitch Snapping:** Carriers within a quarter-tone ($\le 25\text{ cents}$) of standard Western 12-tone equal temperament are snapped to analytical note frequencies ($f = 440 \cdot 2^{(n-69)/12}$), storing residual microtonal detuning explicitly.
- **Sub-Bass 808 Note Events:** Segmented into discrete musical note events capturing real physical attack pitch drops (e.g., $43.2 \to 42.3\text{ Hz}$, $\sim 35\text{ cents}$ drop over 250 ms in *MONA LISA*), replacing fragmented multi-octave trajectory slices with coherent note envelopes.

Every run records `note_layer` metadata directly in `res_ledger.json` without altering resynthesis math. Full documentation: [docs/NOTE_LAYER.md](docs/NOTE_LAYER.md).

---

## Handing This Project to an AI Agent

**Start with `AGENTS.md`** in the repository root — the authoritative entry point loaded by AI coding environments (Codex, Claude, Cursor, Gemini CLI). It documents:
- The 5 inviolable conventions: measured numbers require committed ledgers, analyser/renderer replica parity ($<10^{-11}\text{ rad}$), rigid partial schema adherence, flag-gated physics defaults, and defect-driven regression testing.
- The repository hot-spot map and execution commands.
- `GLOSSARY.md` contains the official domain vocabulary.

For architecture and physics tasks, consult `docs/AGENT_PROMPT_PHYSICS_ARCHITECTURE.md` and generate a fresh context bundle:

```bash
python tools/build_project_bundle.py
```

This generates `PROJECT_BUNDLE.md` and `PROJECT_BUNDLE.zip` containing all critical engine sources in dependency order.

## Installation and Environment Setup

### Prerequisites
- **Python:** Python **3.10, 3.11, or 3.12** is required (verified in CI across Ubuntu, macOS, and Windows).
- **Node.js:** Node.js v18+ (tested on v25) is required if running browser extension encoding self-tests (`node extension/selftest.cjs`).
- **FFmpeg:** Optional but recommended for decoding non-standard audio containers and video formats (`.mp4`, `.m4a`, `.aac`).
- **Libsndfile:** Pre-bundled with `soundfile>=0.12.0` on Windows and macOS. On minimal Linux distributions (e.g. Debian/Ubuntu headless):
  ```bash
  sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg
  ```

### Virtual Environment Setup

Always install inside an isolated virtual environment:

- **Windows (PowerShell / Command Prompt):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  ```

- **Linux / macOS (Bash / Zsh):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Tiered Package Installation

Install in editable mode (`-e`) to register the unified `m2m` console script:

```bash
# 1. Core Engine (DSP analysis, SMS synthesis, Web Studio, API Server, Formula Bank)
pip install -e .

# 2. Core + Development & Testing Suite (pytest)
pip install -e ".[dev]"

# 3. Core + Deep Learning Stem Separation (Demucs, PyTorch, TorchAudio ~200 MB)
pip install -e ".[separators]"

# 4. Core + Spotify Basic-Pitch Note Extraction (falls back to pYIN without it)
pip install -e ".[notes]"

# 5. Full Stack (Production Engine + Demucs + Basic-Pitch + Pytest)
pip install -e ".[separators,notes,dev]"
```

*Alternative:* You can also install core dependencies via `pip install -r requirements.txt`.

### Unified Command Execution (python main.py and m2m)

Installing with `pip install -e .` registers the `m2m` console entry point defined in `pyproject.toml` (`[project.scripts] m2m = "main:main"`). The following invocations are completely interchangeable across all operational platforms:

```bash
# Standard Python invocation
python main.py <subcommand> [flags]

# Console script invocation
m2m <subcommand> [flags]
```

---

## Multi-Interface Operational Usage Guide

M2M provides four distinct production interfaces designed for musicians, researchers, and automated pipelines:

1. **CLI Reference & Execution Examples** — High-throughput batch processing, parameter exploration, and automated headless runs.
2. **Interactive Web Studio (`app.py`)** — Streamlit dual-tab DAW for visual equation decomposition, live progress streaming, and benchmark evaluation.
3. **Local API Server (`src/res_server.py`)** — Lightweight, zero-dependency REST HTTP server enabling programmatic and external client access.
4. **Browser Extension (`extension/`)** — Chromium Manifest V3 thin client capturing tab audio or uploaded media directly into editable equations.

---

### 1. CLI Reference & Execution Examples

#### Command Execution Examples

- **Quick 15-second Reverse Engineering:**
  ```bash
  m2m res -i input_track.wav -o data/output/res_run -d 15.0 --iterations 3
  ```

- **Full-Fidelity Production Run (Demucs Stems, Noise Classes, Loudness Parity):**
  ```bash
  m2m res -i song.mp3 -o data/output/res_run -d 10.0 --preset full-stems
  python tools/fidelity_report.py data/output/res_run
  ```

- **Run with Specific Physics Overrides:**
  ```bash
  m2m res -i audio.wav -o data/output/res_run --iterations 6 \
      --noise --spectral-lane --joint-refine --energy-parity --parity-mode rms
  ```

- **Symbolic Regression Equation Hunting:**
  ```bash
  m2m discover-equations -i acoustic_sample.wav -o data/output/equations.json --max-terms 4
  ```

- **Resynthesize Audio from Equations:**
  ```bash
  m2m synthesize -i data/output/equations.json -o data/output/rendered.wav --normalize
  ```

#### Flagship RES Subcommand (34 Flags)

The `res` subcommand (`main.py res` / `m2m res`) provides 34 fine-grained flags controlling evidence extraction, hypothesis tournament rules, referee thresholds, and refiners:

| Flag | Argument Type | Default Value | Description |
|---|---|---|---|
| `--input`, `-i` | `str` | *Required* | Path to input audio file (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`) |
| `--output-dir`, `-o` | `str` | `data/output/res` | Target directory for generated audio, ledgers, and equation sheets |
| `--duration`, `-d` | `float` | `20.0` | Maximum seconds of input audio to analyze |
| `--sr` | `int` | `22050` | Analysis and synthesis sampling rate in Hz |
| `--threshold` | `float` | `0.01` | Relative peak detection threshold in evidence stage |
| `--max-tracks` | `int` | `400` | Maximum concurrent sinusoidal frequency tracks tracked in evidence |
| `--window`, `-w` | `float` | `2.5` | Section window duration in seconds (`0` analyzes entire duration as one section) |
| `--iterations` | `int` | `None` (resolves to 6) | Maximum number of RES loop refinement iterations |
| `--preset` | `str` | `None` (uses `standard`) | Preset selection: `fast`, `standard`, `full`, `full-stems` |
| `--auto-iterations` | `store_true` | `False` | Executes `--iterations` as probe, measures gain trajectory, extends to optimal budget |
| `--stop-on-no-improvement`| `store_true` | `False` | Halts loop immediately on first iteration failing to beat overfit margin |
| `--min-gain` | `float` | `0.0` | Halts loop when correlation improvement drops below this threshold |
| `--no-bank` | `store_true` | `False` | Disables Class B-E hypothesis bank; executes greedy Class A coordinate lifter only |
| `--spectral-lane` | `bool` flag | `None` (preset gated) | Accepts stochastic bursts on Log-Spectral Distance (LSD) improvement |
| `--mrstft-lane` | `bool` flag | `None` (preset gated) | Evaluates iteration acceptance on Multi-Resolution STFT spectral distance |
| `--polish` | `bool` flag | `None` (preset gated) | Refines continuous exponential decay rates around discrete grid points |
| `--k-hits` | `int` | `12` | Maximum percussive modal hit hypotheses nominated per section |
| `--k-notes` | `int` | `2` | Maximum harmonic note hypotheses nominated per section |
| `--energy-parity` | `bool` flag | `None` (preset gated) | Refits output gain per section to match input reference energy |
| `--parity-mode` | `choice` | `None` (`ls` or `rms`)| With `--energy-parity`: `ls` (least-squares optimal) or `rms` (loudness parity) |
| `--joint-refine` | `bool` flag | `None` (preset gated) | Jointly refits collision clusters $\le 10\text{ Hz}$ via Trust-Region Reflective least-squares |
| `--noise` | `bool` flag | `None` (preset gated) | Enables Class E LPC formant autoregressive noise modeling |
| `--target-corr` | `float` | `0.98` | Early stopping target correlation |
| `--provider` | `str` | `numeric` | Hypothesis edit provider: `numeric`, `auto`, `api`, or CLI (`claude`, `gemini`, etc.) |
| `--llm-model` | `str` | `""` | Model identifier passed to external LLM provider |
| `--llm-cmd` | `str` | `""` | Custom command template containing `{prompt_file}` |
| `--llm-timeout` | `float` | `300.0` | Maximum seconds before LLM subprocess tree is terminated |
| `--llm-extra-args` | `str` | `""` | Extra CLI flags passed to the LLM agent binary |
| `--llm-base-url` | `str` | `https://api.openai.com/v1` | Base URL for `--provider api` |
| `--llm-api-key` | `str` | `""` (reads `$OPENAI_API_KEY`) | Authentication key for `--provider api` |
| `--json` | `store_true` | `False` | Emits final run summary and metrics as machine-readable JSON |
| `--spectral-fill` | `float` | `0.0` | Injects deterministic shaped residual noise ($0.0\text{ to }1.0$) |
| `--spectral-seed` | `int` | `0` | PRNG seed for deterministic spectral fill |
| `--stems` | `str` (optional) | `None` (`auto` if passed) | Stem separation: `auto`, `native`, `demucs`, or directory path containing stems |

#### The 4-Preset Registry

The preset registry (`src/res_presets.py`) provides standardized configurations shared across the CLI, Web Studio, API server, and browser extension:

| Preset Name | Target Use Case | Iterations | Noise (`--noise`) | Spectral Lane | Parity Mode | Polish | MR-STFT Lane | Joint Refine | Stem Mode |
|---|---|---|---|---|---|---|---|---|---|
| `fast` | Rapid test & draft preview | 2 | Disabled | Disabled | `ls` | Disabled | Disabled | Disabled | `none` |
| **`standard`** *(default)* | Balanced fidelity & speed | 6 | **Enabled** | **Enabled** | `rms` | Disabled | Disabled | Disabled | `none` |
| `full` | High-fidelity master | 8 | **Enabled** | **Enabled** | `rms` | **Enabled**| **Enabled** | **Enabled** | `none` |
| `full-stems` | Maximum fidelity isolation | 6 | **Enabled** | **Enabled** | `rms` | **Enabled**| **Enabled** | **Enabled** | `auto` |

**Precedence & Override Rules:**
1. Explicit CLI flags always take highest precedence (e.g. `--iterations 4 --preset standard` executes 4 iterations).
2. Preset values override engine defaults.
3. If no preset or flags are specified, `standard` is resolved.

#### Complete 24-Subcommand Summary Table

`main.py` exposes 24 purpose-built DSP and research subcommands:

| Subcommand | Description | Primary Inputs & Outputs | Key CLI Options |
|---|---|---|---|
| `res` | Flagship iterative equation reverse engineering loop | Audio In $\to$ Reconstructed WAV, residual WAV, equations JSON | `--preset`, `--stems`, `--iterations`, `--noise` |
| `beat` | Turns a song into beat equations: its tempo, hits, pitches and drop | Any audio or video $\to$ `.m2m`, player page, WAV, equations, report | `--start`, `--duration`, `--quality`, `--bpm` |
| `pack` | Packs a Math-DAW project or a RES ledger into one playable file | JSON $\to$ `.m2m` | `--exact ORIGINAL` |
| `unpack` | Turns an `.m2m` file back into sound | `.m2m` $\to$ WAV | `--output`, `--subtype` |
| `serve` | Runs local HTTP REST API server for extension and clients | HTTP requests $\to$ JSON metrics, audio, equation text | `--host` (127.0.0.1), `--port` (8765) |
| `res-recommend` | Extrapolates iteration gain decay and recommends iteration budget | `res_ledger.json` $\to$ Recommended iteration count | `--ledger`, `--min-gain`, `--max-iterations` |
| `llm-backends` | Probes and validates installed LLM hypothesis providers | Environment check $\to$ Table of available backends | `--check` (dispatches verification prompt) |
| `synthesize` | Reconstructs audio from mathematical equation definitions | Equations JSON $\to$ Rendered master WAV | `--input`, `--output`, `--duration`, `--normalize` |
| `analyze` | Extracts sinusoidal frequency tracks using STFT peak tracking | Audio WAV $\to$ Equations JSON | `--n_fft`, `--hop_length`, `--threshold`, `--no-projection` |
| `verify` | Evaluates acoustic error metrics between original and reconstructed audio | Original WAV + Reconstructed WAV $\to$ Metric report | `--save-residual`, `--report-json`, `--dashboard` |
| `refine` | Executes closed-loop iterative residual minimization | Input audio $\to$ Refined equation JSON + rendered WAV | `--max-iterations`, `--target-snr` |
| `visualize` | Generates inspection plots (waveform, spectrogram, FFT spectra) | Audio WAV $\to$ PNG plot figures | `--input`, `--output-dir` |
| `extract-notes` | Detects musical notes and pitch events using pYIN tracking | Audio WAV $\to$ Note events JSON | `--input`, `--output` |
| `benchmark` | Generates ground-truth analytical test signals (chords, sweeps) | Ground truth equations $\to$ Synthetic test WAVs | `--type` (`chord`, `melody`, `all`), `--duration` |
| `tone-id` | Identifies musical tones with Shazam-style landmark fingerprints | Audio WAV $\to$ Tone identification report JSON | `--segment`, `--sr` |
| `tone-remake` | Reconstructs song from dominant detected tones | Audio WAV $\to$ Multi-tone project + rendered WAV | `--duration`, `--no-refine` |
| `sms-remake` | Classic Sinusoidal Modeling Synthesis (sines + noise) decomposition | Audio WAV $\to$ Deterministic sines + noise WAVs | `--threshold`, `--max-tracks`, `--no-noise` |
| `math-daw` | Renders Multi-Track Math-DAW project JSON to master audio | Project JSON $\to$ Rendered WAV + optional spectrogram | `--bpm`, `--duration`, `--plot`, `--spectrogram` |
| `math-daw-demo` | Generates built-in multi-track mathematical demo compositions | Code generators $\to$ Suite of rendered demo WAVs | `--output-dir` |
| `fit-formula` | Optimizes parameters for single acoustic formula from library | Segment WAV $\to$ Fitted WAV + parameter JSON | `--f0`, `--output-wav` |
| `discover-equations` | Symbolic regression Pareto front search over formula dictionary | Audio WAV $\to$ Equations JSON (MSE vs AST complexity) | `--max-terms`, `--f0`, `--duration` |
| `recreate-song` | Rebuilds a song from its own measured beat, with a comparison plot | Song audio $\to$ `.m2m`, player page, WAV, plot | `--duration`, `--sr` |
| `viral-phonk` | Generates animated mathematical phonk walkthrough reel | Code generator $\to$ Master demo audio and animations | `--bpm`, `--duration`, `--sr` |
| `run-all` | Executes full end-to-end benchmark and validation pipeline | System validation $\to$ Verification status report | Runs full test harness across signals |

---

### 2. Interactive Web Studio (app.py)

The web studio is an interactive, browser-based digital audio workstation implemented in Streamlit:

```bash
# Launch the web application
streamlit run app.py
```
Open your browser at `http://localhost:8501`. The interface features a custom dark acoustic theme (`#07090e`, `#ff007f`, `#66fcf1`) and provides two primary tabs:

#### Tab 1: "RES: Song -> Equations -> Replay"
- **Interactive Controls (Left Panel):**
  - Audio file uploader supporting `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`.
  - Built-in demo button (`_DemoClip`) loading a 15-second vocal stem (`data/output/_fixtures/stem_vocals.wav`).
  - Preset selectbox: Fast (6s, 2 iters), Balanced (8s, 4 iters), Quality (15s, 6 iters).
  - Duration slider (4.0s to 30.0s) and iterations slider (1 to 6).
  - Stem separation selector (`none`, `auto`, `demucs`) with live Demucs status detection.
  - Toggles for hypothesis tournament, LPC noise model, spectral acceptance lane, and loudness parity (`rms` vs `ls`).
  - Dynamic wall-clock runtime estimator.
- **Real-Time Progress Streaming (Right Panel):**
  - Powered by `@st.fragment(run_every=1.0)` to update UI every second while asynchronous worker threads execute.
  - Live stage table tracking progress percentage and elapsed seconds across 4 stages: `prepare` $\to$ `evidence` $\to$ `loop` $\to$ `package`.
  - Live metric cards for correlation, SNR (dB), and Log-Spectral Distance (LSD dB), coupled with real-time iteration convergence line charts.
- **Results & Inspection:**
  - **4-Pillar Headline Banner:** Displays overall fidelity percentage ("Ours = X.X% of original") with distance percentage and pillar breakdown (tone %, spectrum %, bands %, loudness %).
  - **3-Tab Audio Player (Original vs Recreated vs Residual):** Implemented using base64-encoded data URIs inside HTML5 `<audio>` tags to bypass Chromium's HTTP 204 Range request playback truncation bug.
  - **Equation Inspector:** Dropdown equation explorer per section, full equation text display, and download button.
  - **Stem Solo Players:** Independent audio players and correlation meters for Bass, Drums, Vocals, and Other stems when separated.
  - **Download Artifacts:** One-click downloads for `res_recreation.wav` and `res_ledger.json`.

#### Tab 2: "Benchmarks: sample tests"
- Drives frozen fixture benchmarks across 5 evaluation targets: the 4 discrete stem WAV files in `data/output/_fixtures/` (`stem_vocals.wav`, `stem_bass.wav`, `stem_drums.wav`, `stem_other.wav`) and the full-mix target `mix_lost` (dynamically loaded and reconstructed by the test runner from root source audio `Metre - Lost.mp3`, rather than stored as a static fixture WAV).
- Select fixture subsets, duration, iteration limits, and record custom label names (e.g. `after`).
- Spawns background worker thread updating progress bars in real-time.
- Displays committed scoreboard historical runs (`data/output/scoreboard.json`).
- Automatically executes scoreboard provenance verification (`src.scoreboard.verify()`) and renders CLI reproduction commands.

---

### 3. Local API Server (src/res_server.py)

M2M includes a local HTTP REST API server allowing external clients (including the browser extension) to submit audio and receive equations:

```bash
# Start local API server on default 127.0.0.1:8765
m2m serve

# Bind custom host and port
m2m serve --host 0.0.0.0 --port 9000
```

#### Architectural Security & Concurrency Guarantees
- **Zero External Dependencies:** Built entirely with Python standard library `http.server.ThreadingHTTPServer` and `BaseHTTPRequestHandler`.
- **Localhost Binding:** Binds `127.0.0.1` by default to prevent unauthorized network access.
- **Single-Job Concurrency Lock:** Audio reverse engineering is CPU-intensive. The server enforces strictly one job at a time via `JOB_LOCK = threading.Lock()`. If an incoming request arrives while a job is running, the server immediately returns **HTTP 409 Conflict** with header `Retry-After: 30` and body `{"ok": false, "error": "engine busy - one job at a time"}`.
- **Payload Size Cap:** Requests are strictly capped at 40 MB (`MAX_BODY_BYTES = 40 * 1024 * 1024`), or 110 MB for `/api/beat`, which takes whole songs in stereo. Payloads exceeding this limit return **HTTP 413 Payload Too Large**.
- **WAV Validation:** Validates RIFF/WAVE header magic bytes; non-WAV bodies return **HTTP 400 Bad Request**.

#### REST API Endpoints Contract

| Endpoint | Method | Payload / Parameters | Response Status | Description |
|---|---|---|---|---|
| `/api/health` | `GET` | None | `200 OK` | Liveness health check. Returns `{"ok": true, "engine": "m2m-res", "links": true}`; `links` says whether yt-dlp is installed |
| `/api/presets`| `GET` | None | `200 OK` | Serves public preset registry: `{"ok": true, "default": "standard", "presets": {...}}` |
| `/beat` | `GET` | None | `200 OK` | The beat-equation player (`site/beat.html`) |
| `/site/home/index.html` | `GET` | None | `200 OK` | The radio, a website about the same equations (`site/home/`) |
| `/api/beat` | `POST` | Body: WAV, any rate, mono or stereo.<br>Query params: `name`, `quality` (best/good/small, or tiny/normal/high) | `200 OK`<br>`400 Bad Request`<br>`409 Conflict`<br>`413 Too Large` | The song as beat equations: base64 `.m2m`, tempo, drop and the match report |
| `/api/link` | `POST` | JSON `{"url": ...}` of a YouTube video. Only from this server's pages, the public radio or the extension | `200 OK`<br>`400 Bad Request`<br>`403 Forbidden`<br>`409 Conflict`<br>`502 Bad Gateway` | The video's sound as it is, its title in `X-Song-Name`; fetched by yt-dlp |
| `/api/recreate`| `POST` | Body: Mono 22.05 kHz PCM16 WAV.<br>Query params: `preset`, `duration`, `audio` (1/0), flag overrides | `200 OK`<br>`400 Bad Request`<br>`409 Conflict`<br>`413 Too Large` | Runs RES loop on uploaded WAV. Returns metrics, 4 pillars, equation text, and base64-encoded audio WAV |

---

### 4. Browser Extension (extension/)

The browser extension (`extension/`) is a Manifest V3 thin-client that brings the equation engine into Chromium browsers (Chrome, Brave, Edge).

```
extension/
├── manifest.json       # Manifest V3 configuration (tabCapture, storage, host permissions)
├── popup.html          # Extension UI popup structure
├── popup.js            # Capture orchestration, resampling, and API server client
├── popup.css           # Styling matching Web Studio dark acoustic theme
├── wav.js              # In-browser PCM16 WAV encoder & Web Audio resampler
├── selftest.cjs        # Node.js self-test verifying bit-exact WAV serialization
└── README.md           # Extension installation and operational documentation
```

#### Installation (Chromium Unpacked)
1. Open Google Chrome, Brave, or Microsoft Edge.
2. Navigate to `chrome://extensions` (or `edge://extensions`).
3. Toggle **Developer mode** on (top-right switch).
4. Click **Load unpacked** (top-left button).
5. Select the `extension/` directory inside this repository.

#### Audio Ingestion Workflows
1. **File Upload Mode:** Click "Upload File" to select any local audio or video file. The browser decodes audio via Web Audio API `AudioContext.decodeAudioData()`, resamples to mono 22.05 kHz using `OfflineAudioContext`, and serializes a standard PCM16 WAV payload using `wav.js`.
2. **Tab Audio Capture Mode:** Click "Record Tab". Uses `chrome.tabCapture.capture({audio: true, video: false})` to tap into the active tab's audio stream. Audio is recorded via `MediaRecorder` with an active countdown timer, decoded to mono 22.05 kHz PCM16 WAV, and POSTed to `/api/recreate`.

#### Operational Constraints & Features
- **Local Processing:** Audio never leaves your computer; all analysis is processed locally via `127.0.0.1:8765`.
- **Server Health Indicator:** Real-time indicator dot shows green ("engine online") or red ("offline — run: m2m serve").
- **Popup Persistence:** In Chromium Manifest V3, the popup window must remain open while recording and processing. Clicking outside the popup closes the execution context and aborts active fetches.
- **Results View:** Displays 4-pillar visual bars (Tone, Spectrum, Bands, Loudness), correlation score, equation count, an embedded audio player, and a "Download equations .txt" button.

---

## Testing and Verification Guide

### Full Pytest Suite Execution

The repository contains a comprehensive automated test suite consisting of **838 tests across 95 test files**:

```bash
# Run complete test suite (quiet mode)
pytest tests/ -q

# Run with verbose output
pytest tests/ -v

# Run a specific test subsystem
pytest tests/test_res_loop.py tests/test_res_bank.py -v
```

> **Deprecation Notice for `unittest discover`:**  
> Do **NOT** use `python -m unittest discover tests`. Standard `unittest` only discovers tests defined in classes inheriting from `unittest.TestCase`. Out of 90 test files, 68 files are written using modern functional pytest conventions (`def test_*`). Running `unittest discover` silently skips 537 tests (~73% of the test suite), giving false confidence. Always use `pytest`.

### The 10 Architectural Test Domains (All 94 Test Files)

The entire test suite is categorized into 10 architectural domains:

| Architectural Domain | Test Module Files | Invariants & System Behaviors Verified |
|---|---|---|
| **1. RES Engine Loop & Convergence** | `test_res_loop.py`<br>`test_res_loop_fastpath.py`<br>`test_res_loop_glide_lifter.py`<br>`test_res_iterations.py`<br>`test_res_early_stopping_parallel.py`<br>`test_res_speed_and_incremental.py`<br>`test_res_time_alignment.py`<br>`test_res_ola_boundary.py`<br>`test_res_transient_ola.py`<br>`test_res_phase5_stabilization.py`<br>`test_res_pool_guard.py` | Iterative equation synthesis loop convergence; coordinate lifter updates; process pool worker guards; sub-sample time alignment; early-stopping heuristics; Overlap-Add (OLA) smoothstep boundary stitching; Phase 5 stabilization (smooth Hann crossfades, LPC noise gating, 2.0 Hz refinement damping). |
| **2. Hypothesis Bank & Physics Models** | `test_res_bank.py`<br>`test_res_bank_accepts_burst.py`<br>`test_res_bank_noise.py`<br>`test_res_lpc_noise.py`<br>`test_noise_envelope.py`<br>`test_res_percussive.py`<br>`test_res_whistle_suppression.py`<br>`test_res_attack_phase.py`<br>`test_res_instantaneous_phase.py` | Class B harmonic strings; Class C++ stochastic noise; Class D modal burst percussives; Class E broadband exciter strikes; LPC formant noise; anti-birdie / parasitic whistle suppression; Hilbert instantaneous phase. |
| **3. Referee, Gating & Metric Lanes** | `test_res_spectral_lane.py`<br>`test_res_mrstft_lane.py`<br>`test_res_lane_floor.py`<br>`test_res_metric_honesty.py`<br>`test_eval_metrics.py`<br>`test_fidelity.py`<br>`test_exact_codec.py` | Spectral magnitude acceptance lane; Multi-Resolution STFT (MR-STFT) referee; 4-pillar fidelity benchmark (tone, spectrum, bands, loudness; original = 100%); exact mode (equations + residual = the source's own samples). |
| **4. Refinement, Lifter & Invariants** | `test_res_replica.py`<br>`test_res_phase_origin.py`<br>`test_res_polish.py`<br>`test_res_joint_refinement.py`<br>`test_res_clustered_refinement.py`<br>`test_joint_refine_wiring.py`<br>`test_res_joint_freq_refine.py`<br>`test_res_energy_parity.py`<br>`test_res_render_slicing.py`<br>`test_res_precision_m2.py`<br>`test_res_trajectory_defects.py` | Non-tautological replica parity (analyser vs renderer agreement < 1e-11 rad); origin rephasing (`_rephase_to_section`); polish continuous decay refiner; clustered TRF joint optimization (<10 Hz collisions); RMS/LS loudness parity; pinned defects D9–D12. |
| **5. Evidence & Separation** | `test_res_evidence_hpss_beat.py`<br>`test_res_multi_resolution.py`<br>`test_res_band_quota.py`<br>`test_res_track_band_selection.py`<br>`test_res_phase6_stems.py`<br>`test_res_stem_partition.py`<br>`test_res_web_stems.py` | Beat-aware sectioning; CQT + reassigned STFT evidence; band-reserved peak quotas preventing high-frequency starvation (-13 dB deficit guard); tri-mode stem separation (auto, demucs, dir) & 4-stem partition. |
| **6. Formula Architecture & Symbolic Engine** | `test_partial_schema.py`<br>`test_formula_bank.py`<br>`test_equation_discovery.py`<br>`test_math_track_engine.py`<br>`test_note_layer.py`<br>`test_note_extraction.py`<br>`test_res_presets.py` | Strict partial key schema validation; Tier 1-3 acoustic formula bank; Pareto front symbolic regression; Math-DAW multi-track engine & continuous phase; note layer (beat pairs, 12-TET snap, 808 note events); central preset flag registry (`src/res_presets.py`). |
| **7. Classical DSP, SMS & Synthesis** | `test_analysis.py`<br>`test_spectrogram_math.py`<br>`test_sinusoidal_model.py`<br>`test_sinusoidal_precision.py`<br>`test_synthesis.py`<br>`test_residual.py`<br>`test_error_correction.py`<br>`test_closed_loop.py`<br>`test_beat_detection.py`<br>`test_toneprint.py`<br>`test_tone_remake.py`<br>`test_sms_remake.py`<br>`test_song_recreation.py`<br>`test_timeline.py` | Coherent gain window normalization; parabolic peak interpolation; Sinusoidal Modeling Synthesis (SMS); closed-loop error correction; Shazam-style landmark audio fingerprinting; multi-band spectral-flux beat tracking. |
| **8. Web App, API & Extension** | `test_app_structure.py`<br>`test_app_res.py`<br>`test_app_upload.py`<br>`test_app_benchmarks.py`<br>`test_res_ui.py`<br>`test_res_server.py`<br>`test_extension_static.py` | Streamlit `app.py` AST structure & UI state; live stage streaming; local HTTP API server contract (`/api/health`, `/api/presets`, `/api/recreate`, single-job 409 lock); Manifest V3 extension static contract. |
| **9. Tooling, Packaging & Integrations** | `test_architecture_imports.py`<br>`test_bytebeat_url.py`<br>`test_viral_math_reels.py`<br>`test_llm_backends.py`<br>`test_res_psychoacoustic.py`<br>`test_res_benchmark_fixture.py`<br>`e2e/test_tier1_features.py`<br>`e2e/test_tier2_boundaries.py`<br>`e2e/test_tier3_combinations.py`<br>`e2e/test_tier4_realworld.py` | Circular import prevention; Dollchan bytebeat share-link encoding; viral phonk video equations; 11 headless LLM backend adapters with safe subprocess isolation; psychoacoustic masking losses; end-to-end runs in four tiers, from single features to whole songs. |
| **10. Beat Equations & Playable Files** | `test_wave_equation.py`<br>`test_beat_equation.py`<br>`test_beat_player_parity.py`<br>`test_beat_song.py`<br>`test_m2m_file.py`<br>`test_score_text.py`<br>`test_website_band.py`<br>`test_link_song.py`<br>`test_engine.py`<br>`test_pattern_timing.py`<br>`test_res_shipped_equations.py` | Tempo, hits, bass pitch and drop against a synthetic song with known answers; browser player vs Python renderer sample by sample; `.m2m` round trips and damaged files; songs as text; files saved in the website played by Python; the band's beat finder on drums with known times; who may use the link route, start the engine and stop it; equations in shared files never run as code; packed ledgers play back exactly the shipped audio; pinned defects D13 and D15. |

### Defect-Driven Development (Pinned Defects D9-D15)

Measured architectural defects are pinned as automated regression tests, D9-D12 in `tests/test_res_trajectory_defects.py`:
- **Defect D9:** 9-frame (104.5 ms) frequency median filter previously flattened 36.3% of 6 Hz vocal vibrato excursions $\to$ fixed with an adaptive 3-frame median filter.
- **Defect D10:** Upper vibrato harmonics shatter into discontinuous stationary caustics $\to$ pinned honestly as `@pytest.mark.xfail(strict=True)` so CI alerts when fixed.
- **Defect D11:** Outlier rejection referenced to static median clipped 28.8% of rapid pitch sweeps $\to$ fixed with running local medians.
- **Defect D12:** Bounded Brent frequency search previously left the Dirichlet projection main lobe ($|df| < 1/T$) $\to$ fixed with constrained `_main_lobe_refine`.
- **Defect D13:** Stems mode saved the equations of a prune it had rejected (542 of the 4,839 that made the audio) $\to$ the prune now works on copies (`tests/test_res_shipped_equations.py`).
- **Defect D14:** The exact mode scaled the residual to its own peak, so 44.6% of the samples of a real run were wrong $\to$ integer residual on the source's grid, CRC-checked (`tests/test_exact_codec.py`).
- **Defect D15:** Sixteen-step patterns played one step per beat, four times too slow, and no two kicks matched $\to$ patterns have a step grid and sweeps use the note's own time (`tests/test_pattern_timing.py`).

### Browser Extension Self-Test

Verify the browser extension's audio conditioning and PCM16 WAV encoder using Node.js:

```bash
node extension/selftest.cjs
```
*Expected output:* `OK: wrote 2205 samples (4454 bytes) to out/_wav_selftest.wav`.

### Scoreboard Provenance Verification

Ensure that committed benchmark numbers in `data/output/scoreboard.json` match real execution ledgers:

```bash
# Display full scoreboard comparison table across all labels
python tools/bottleneck_scoreboard.py --show

# Verify scoreboard provenance against on-disk ledgers
python tools/verify_scoreboard.py

# Reproduce and re-run a specific canonical label
python tools/bottleneck_scoreboard.py --label after
```

#### Canonical Committed Benchmarks vs. Experimental Sweeps
- **4 Canonical Committed Labels:** The repository tracks and commits ledgers (`data/output/_scoreboard/<label>/`) exclusively for four canonical benchmarks:
  - `after`: Current production engine with all refiners active (**0.8518** correlation on `mix_lost`; `consistent=True, improved=True`).
  - `bisected_d2`: Production engine without class-C modal gate (**0.8177** correlation on `mix_lost`; `consistent=True, improved=True`).
  - `baseline_head`: Release commit tree state prior to phase-origin fix (**0.0081** correlation; captured regression, `expect_improvement=False`).
  - `baseline`: Historical reference baseline (**0.0081** correlation; captured regression, `expect_improvement=False`).
- **Verification Scope:** Running `python tools/verify_scoreboard.py` checks all labels recorded in `data/output/scoreboard.json`. In a clean repository clone, the 4 canonical committed labels are guaranteed to pass. During active development, experimental sweeps (e.g. `phys8`, `phys12`) may append entries to `scoreboard.json`; because transient experiment ledgers are deliberately excluded from git commits to avoid repository bloat, `verify_scoreboard.py` will flag any uncommitted sweeps whose ledgers are not present on disk.

#### Verification Verdicts
The verification tool returns two distinct verdicts:
- **`consistent`:** Confirms the recorded row numbers match the underlying `res_ledger.json` on disk within $10^{-9}$ tolerance.
- **`improved`:** Confirms the run beat its own initial render (`best >= initial_correlation`), preventing undetected regressions. (Captured baseline regressions are explicitly exempted via `expect_improvement: false`).

### Bug-Class Code Linting

The project enforces strict bug-class linting via Ruff (configured in `pyproject.toml`):

```bash
# Run latest ruff linter
uvx ruff@latest check .

# Or using locally installed ruff
ruff check .
```

---

## Project Directory Architecture

```text
├── app.py                      # Streamlit app: RES reverse-engineering studio + benchmark harness
├── main.py                     # Unified CLI entry point (24 subcommands, 34 flags on res)
├── pyproject.toml              # Build specification, dependencies, and m2m console script
├── requirements.txt            # Python core dependencies (numpy, scipy, librosa, soundfile, ...)
├── LICENSE                     # MIT Open Source License
├── GLOSSARY.md                 # Domain vocabulary (partial, referee, ledger, ...)
├── AGENTS.md                   # AI agent guidance, invariants, and architecture map
├── extension/                  # Manifest V3 browser extension thin client
│   ├── manifest.json           # MV3 configuration, tabCapture, and host permissions
│   ├── popup.html              # Extension user interface popup
│   ├── popup.js                # Extension audio capture and API client logic
│   ├── popup.css               # Extension visual styles (dark acoustic theme)
│   ├── wav.js                  # In-browser PCM16 WAV encoder and audio resampler
│   ├── selftest.cjs            # Node.js self-test verifying bit-exact WAV encoding
│   └── README.md               # Unpacked extension installation and usage guide
├── src/
│   ├── res_presets.py          # Central preset registry (fast, standard, full, full-stems)
│   ├── res_server.py           # Zero-dependency local HTTP API server (127.0.0.1:8765)
│   ├── partial_schema.py       # Rigid partial atom schema and key validation registry
│   ├── res_loop.py             # RES iterative equation synthesis loop and orchestrator
│   ├── res_bank.py             # Hypothesis tournament bank (Classes B, C, C++, D, E)
│   ├── res_synthesis.py        # Render kernels, Hann OLA, and smoothstep seam repair
│   ├── res_evidence.py         # Tri-mode stem separation, multi-res STFT, phase-origin fix
│   ├── res_percussive.py       # Percussive resonant-burst and broadband-exciter hypotheses
│   ├── note_layer.py           # Frequency-native equations: beat pairs, 12-TET snap, 808 notes
│   ├── fidelity.py             # The 4-pillar fidelity benchmark (tone, spectrum, bands, loudness)
│   ├── exact_codec.py          # The exact mode: equations + integer residual = the source's samples
│   ├── wave_equation.py        # Any song as a sum of cosine waves: ear model, bit coder, both directions
│   ├── beat_equation.py        # Beat equations: tempo grid, bass voices, tones, hiss, renderer
│   ├── beat_match.py           # Independent check: hits, bass pitch, loudness, drop
│   ├── beat_song.py            # Song file -> .m2m, player page, WAV, report
│   ├── m2m_file.py             # The .m2m container: beat equations, projects, RES ledgers
│   ├── score_text.py           # Songs as text: one decaying wave or burst of noise on each line
│   ├── engine.py               # The engine in the background: start, stop, and who may start it
│   ├── link_song.py            # The sound behind a YouTube link, fetched by yt-dlp on this computer
│   ├── m2m_codec.py            # Integer-only context-mixing bit coder (shared with the browser)
│   ├── formula_bank.py         # 3-tier formula bank, L-BFGS-B optimizer, Pareto selection
│   ├── sinusoidal_model.py     # SMS analysis: Brent refinement, de-chirp, envelope fitting
│   ├── spectrogram_math.py     # CQT, reassigned spectrogram, and polyphonic peak tracking
│   ├── beat_detection.py       # Multi-band spectral-flux tempo and beat tracking
│   ├── error_correction.py     # Lag alignment, level matching, and energy guard validation
│   ├── toneprint.py            # Landmark audio fingerprinting and tone identification
│   ├── tone_remake.py          # Tone-to-equation recreation and bytebeat export
│   ├── song_recreation.py      # Automated song reverse engineering and recreation
│   ├── math_track_engine.py    # Math-DAW multi-track engine and continuous phase synthesis
│   ├── math_track_visualize.py # Waveform and spectrogram visualization for equation tracks
│   ├── safe_eval.py            # AST-whitelisted safe mathematical expression evaluator
│   ├── synthesis.py            # Phase-integrated additive synthesis
│   ├── analysis.py             # STFT with window normalization and parabolic interpolation
│   ├── tracking.py             # Sinusoidal track continuation and log-linear envelope fitting
│   ├── note_extraction.py      # pYIN melody extraction and harmonic grouping
│   ├── residual.py             # Quantitative error metrics (MSE, SNR, LSD)
│   ├── res_ui.py               # Streamlit UI state management and custom components
│   ├── scoreboard.py           # Scoreboard verification, ledger checks, and harness runner
│   ├── llm_backends.py         # 11 agent-CLI and OpenAI-compatible API hypothesis adapters
│   ├── bytebeat_url.py         # Dollchan-compatible share-link encoder/decoder
│   ├── viral_math_reels.py     # Mathematical video animation and waveform visualization
│   └── visualize.py            # Waveform, FFT spectrum, and comparison plotting utilities
├── tests/                      # 838 tests across 95 modules spanning 10 architectural domains
│   ├── test_res_loop*.py       # Domain 1: Loop convergence, OLA stitching, worker guards
│   ├── test_res_bank*.py       # Domain 2: Hypothesis bank, modal bundles, noise classes
│   ├── test_res_*lane*.py      # Domain 3: Spectral/MR-STFT referee lanes, fidelity, exact codec
│   ├── test_res_replica*.py    # Domain 4: Replica invariant, phase origin, joint TRF, defects
│   ├── test_res_evidence*.py   # Domain 5: Stem separation, multi-res STFT, band quotas
│   ├── test_partial_schema.py  # Domain 6: Partial atom schema, formula bank, presets
│   ├── test_analysis.py        # Domain 7: Classical DSP, SMS tracking, error correction
│   ├── test_app_*.py           # Domain 8: Web Studio, local API server, extension static
│   ├── test_llm_backends.py    # Domain 9: LLM CLI adapters, bytebeat URLs, import hygiene
│   └── test_beat_*.py          # Domain 10: Beat equations, .m2m files, browser parity
├── tools/
│   ├── bottleneck_scoreboard.py # Frozen-fixture scoreboard execution harness
│   ├── verify_scoreboard.py     # Scoreboard ledger consistency and improvement verifier
│   ├── fidelity_report.py       # Reproduces 4-pillar fidelity report for any run directory
│   ├── size_report.py           # Every format on the same audio: bytes against fidelity
│   ├── build_beat_page.py       # Example songs into site/beat.html, or your songs on one page
│   ├── build_site.py            # Copies the player's decoder into the website
│   ├── beat_player_core.cjs     # Runs the player's decoder in Node for the parity tests
│   ├── build_project_bundle.py  # Assembles self-contained AI agent context bundle
│   ├── make_fixtures.py        # Regenerates frozen fixture set with separated stems
│   ├── res_bytebeat.py         # Bytebeat formula conversion utility
│   ├── res_floatbeat.py        # Floatbeat synthesis and URL exporter
│   └── check_render_fidelity.py # Validates saved ledger metrics against fresh resynthesis
├── docs/
│   ├── WAVE_EQUATIONS.md       # Wave equations: quality against Opus, AAC and MP3, noise, defects D16-D17
│   ├── BEAT_EQUATIONS.md       # Beat equations: how they work, the file format, measured limits
│   ├── math_model.md           # Mathematical derivation and DSP equations reference
│   ├── res_pipeline.html       # Interactive RES pipeline diagram documentation
│   ├── res_research.md         # Comprehensive research logs, benchmarks, and ablation studies
│   ├── PHYSICS_ROADMAP.md      # The measured 100%-recreation roadmap (P0-P3 error budget)
│   ├── BEYOND_THE_LIMITS.md    # Research sweep: acoustic walls and physical breakers
│   ├── NOTE_LAYER.md           # Frequency-native note equations design and measurements
│   ├── EXTENSION_ROADMAP.md    # Browser extension architecture, tabCapture, and roadmap
│   └── AGENT_PROMPT_PHYSICS_ARCHITECTURE.md # Self-contained prompt for AI coding agents
├── site/                       # The radio (home/), beat-equation player (beat.html), studio, and the Dollchan player
├── bytebeat-composer/          # Embedded Bytebeat composer and visualizer tool
└── data/
    ├── input/                  # Benchmark audio files (math_chord.wav, math_melody.wav)
    ├── output/                 # Generated project outputs (preserves folder structure)
    │   ├── scoreboard.json     # Committed benchmark scoreboard with canonical labels
    │   └── _fixtures/          # Frozen stem fixture WAVs (stem_vocals.wav, stem_bass.wav, ...)
    └── uploads/                # Temporary web uploads directory
```

---

## License and Attribution

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for complete details.

Developed by **Biswajit Sahoo** (KIIT Bhubaneswar). If you use this software or the M2M (RES) mathematical modeling pipeline in your research, please cite this repository:

```bibtex
@software{sahoo2026m2m,
  author = {Biswajit Sahoo},
  title = {M2M (RES): Mathematical Audio Reverse Engineering and Multi-Formula Studio},
  year = {2026},
  url = {https://github.com/Biswajit-Sahoo-13/Muisc2Math}
}
```
