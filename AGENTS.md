# AGENTS.md

Guidance for AI coding agents working in this repository. Human-readable
context: `README.md` (short on purpose; the long part is `docs/ENGINE.md`, the
website is `docs/RADIO.md`). Deep context: `GLOSSARY.md` (domain vocabulary),
`docs/`, and `PROJECT_BUNDLE.md` (generated — run
`python tools/build_project_bundle.py`; it is not tracked).

## What this project is

An audio DSP engine ("M2M / RES") that reverse-engineers songs into
editable analytic equations (damped cosines, glide trajectories, harmonic
strings, percussive modal bundles, stochastic noise classes), fitted by a
coordinate lifter plus a hypothesis tournament under a referee loop.
Python 3.10+, NumPy/librosa/scipy; Streamlit UI; CLI entry `m2m`
(`main.py`); a local API (`python main.py serve`) plus a Manifest V3
browser extension (`extension/`) that captures any tab's audio into
equations — the extension is a thin client over the API, all analysis
runs locally in Python.

## Commands

- Run tests: `.venv/Scripts/python.exe -m pytest tests/ -q` (a venv-less
  `python -m pytest tests/ -q` also works; the suite is green on
  ubuntu/windows/macos in CI).
- Lint (bug-class rules only, config in `pyproject.toml`): CI runs the
  NEWEST ruff — verify locally with `uvx ruff@latest check .` before
  pushing, not just the cached version.
- Web app: `streamlit run app.py`
- One CLI run: `python main.py res -i data/output/_fixtures/stem_vocals.wav -o out/demo -d 8 --iterations 2 --energy-parity`
  (or `--preset standard|full|full-stems` — the same registry the
  extension uses; explicit flags still override).
- Extension API server: `python main.py serve` (127.0.0.1:8765); the
  extension's WAV encoder self-test: `node extension/selftest.cjs`.
- Scoreboard provenance check: `python tools/verify_scoreboard.py`
- A song to a few KB: `python main.py beat -i song.mp3 -o out/beat`; back to
  sound: `python main.py unpack -i out/beat/song.m2m`. The player page is
  `site/beat.html`, served at `/beat`; after changing an example song run
  `python tools/build_beat_page.py`. With `.m2m` files as arguments it writes
  one page that carries them all.
- The website ("the radio") is `site/home/`, served at `/site/home/index.html`:
  plain scripts, no build step. Its decoder `core.js` is generated: after changing
  `site/beat.html` run `python tools/build_site.py`. It is public at
  https://biswajit-sahoo-13.github.io/Muisc2Math/ from the `gh-pages` branch.
  A change goes live with
  `git push origin "$(git subtree split --prefix site/home)":refs/heads/gh-pages`
  (GitHub does not rebuild the page when a workflow pushes that branch).
  YouTube links go through `ear.js` to `/api/link` (`src/link_song.py`), which runs the
  user's own yt-dlp on their own computer. `src/engine.py` runs that engine without a
  window; keep it light (no NumPy at start: the page waits for it) and never register
  its `music2math:` link without the user's yes. Without an engine the page can record a tab
  the visitor shares. Never fetch from YouTube on a public server, and never record its
  embedded player: YouTube's terms forbid both.
- The same for people without Python: `engine/windows/Engine.cs`, one C# 5 file for the
  `csc.exe` that is part of Windows. After changing it run `python tools/build_windows_engine.py`:
  `site/home/Music2Math-engine.exe` is committed, and a test compares its fingerprint. It gives
  the same answers as `src/res_server.py` on `/api/health`, `/api/link` and `/api/stop`; change one
  and change the other (`tests/test_windows_engine.py`). It changes nothing in Windows before
  somebody pressed *Set it up*: never do that for them.
- Bytes against fidelity for every format: `python tools/size_report.py`
  (`--check` compares with the committed report).

## Conventions that will bite you if ignored

1. **Measured numbers need provenance.** Every number cited in README/docs
   comes from a scoreboard label backed by committed ledgers
   (`data/output/scoreboard.json` + `data/output/_scoreboard/<label>/`).
   Do not change engine defaults that move published numbers without
   re-running labels and committing their ledgers.
2. **Analyser/renderer parity is sacred.** `sinusoidal_model` (analyser)
   and `res_synthesis` (renderer) are deliberately kept in lockstep; tests
   pin their agreement (e.g. 1e-11 rad on trajectories). If you touch the
   render math, both sides and `tests/test_res_replica.py` must agree.
3. **The partial is a schema, not a bag.** The single definition site is
   `src/partial_schema.py` (key registry + `validate_partial`;
   `GLOSSARY.md` keeps the vocabulary). New model classes must register
   their keys there — `tests/test_partial_schema.py` runs the real
   constructors and fails on unregistered keys (`p.get(key, default)`
   typos are silent otherwise).
4. **Physics work is flag-gated.** Experimental classes and refiners
   (exciter, heterodyne, harmonic expansion, `--polish`,
   `--mrstft-lane`, `--joint-refine`, `--stems`) ship default-off until
   re-measured (`M2M_EXCITER`, `RES_NO_HETERODYNE`, ...). Presets that
   turn them on live in `src/res_presets.py` — the one registry shared by
   the CLI, the API server, and the extension; a registry field that is
   not a real engine parameter fails `tests/test_res_presets.py`.
5. **Defect-driven development.** Measured defects are pinned as tests
   (`tests/test_res_trajectory_defects.py` D9–D12, `docs/res_research.md`
   D1–D8, `docs/BEAT_EQUATIONS.md` D13–D15, `docs/WAVE_EQUATIONS.md` D16–D17,
   `tests/test_res_stem_partition.py` D18). Reproduce → pin → fix; keep the
   numbers in docstrings.
6. **The browser player is a second renderer.** `site/beat.html` decodes and
   plays `.m2m` files with its own copy of the codec, the wave and beat equations and
   the Math-DAW engine. Change a formula, a constant or the bit coder in
   `src/` and you must change it there too; `tests/test_beat_player_parity.py`
   holds them to the same samples. The website's `site/home/pen.js` also *writes*
   wave files and songs as text; `tests/test_score_text.py` and
   `tests/test_website_band.py` hold it to Python.
   The coder is integer-only so that both
   sides predict alike: keep `exp` and `log` out of it.
7. **A ledger must play back what shipped.** `render_shipped` rebuilds
   `res_best.wav` from the ledger alone. Anything that changes the shipped
   audio after `render_ledger` has to be recorded in the ledger as well.

## Architecture map (hot spots)

- `src/res_loop.py` — the loop + orchestration (god module; see review)
- `src/res_bank.py` — hypothesis tournament (classes B/C/C++/D/E)
- `src/sinusoidal_model.py` — tracks → partials, envelopes, trajectories
- `src/res_synthesis.py` — the renderer kernels (shared with the analyser)
- `src/res_evidence.py` — sections, stems, initial ledger
- `src/partial_schema.py` — the partial's single definition site
- `src/res_server.py` — the local API for the extension; its HTTP
  contract (health/presets/recreate, one-job 409) is pinned by
  `tests/test_res_server.py`
- `src/res_presets.py` — the preset/flag registry (CLI + server + popup)
- `src/wave_equation.py` — any song as cosine waves (`--quality best|good|small`):
  transform, ear model, bit coder; version 1 is frozen, version 2 adds a mirrored
  stream above 16 kHz
- `src/beat_equation.py` — beat equations: grid, bass voices, tones, hiss,
  renderer; `src/beat_match.py` grades them and must stay independent of it
- `src/m2m_file.py`, `src/m2m_codec.py` — the `.m2m` container and bit coder
- `site/home/band.js` — a song's six parts and its beats, for the website
- `src/score_text.py` — songs as text, one sound on each line (`.m2m` kind `T`). The page saves
  a `.txt` as a program for dollchan.net/bytebeat (`PEN.program` in `site/home/pen.js`), and
  `inside()` gets the plain text back out of it, on both sides
- `extension/` — the MV3 popup (see `extension/README.md`;
  `tests/test_extension_static.py` pins its contract with the server;
  roadmap: `docs/EXTENSION_ROADMAP.md`)
- Roadmaps: `docs/PHYSICS_ROADMAP.md`, `docs/BEYOND_THE_LIMITS.md`,
  and the architecture review notes in `docs/AGENT_PROMPT_PHYSICS_ARCHITECTURE.md`.
