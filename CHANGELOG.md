# Changelog

## Unreleased

### Added
- **Wave equations** (`m2m beat`, `src/wave_equation.py`): any song as a sum of
  short cosine waves, in the qualities `best`, `good` and `small`.
  See [docs/WAVE_EQUATIONS.md](docs/WAVE_EQUATIONS.md).
- **Beat equations** (`m2m beat --quality normal`): a sketch of a song in a few
  KB. See [docs/BEAT_EQUATIONS.md](docs/BEAT_EQUATIONS.md).
- The `.m2m` file format, with `m2m pack` and `m2m unpack`.
- A browser player (`site/beat.html`, served at `/beat`) that draws the
  equations while they play, and `tools/build_beat_page.py` to put songs on one page.
- [The radio](https://biswajit-sahoo-13.github.io/Muisc2Math/) (`site/home/`): a website that plays a song from its waves, opens to
  show how that works, takes videos, and saves `.m2m` files in the page.
- The radio listens to another browser tab: paste a YouTube link, and its sound becomes
  waves while it plays. Links to sound files open directly.
- Songs as text (`.m2m` kind `T`, `src/score_text.py`): one decaying wave or
  burst of noise on each line. The website writes them, and `m2m unpack` plays them.
- Noise from a single equation: white noise, rain and ocean waves.

### Fixed
- Stems mode saved fewer equations than it had rendered (D13).
- Exact mode was not bit-exact (D14).
- 16-step patterns played four times too slowly (D15).
- Loud songs were distorted by an overload stage (D16).
- Clean high tones could come back as noise (D17).
- Sounds shorter than 0.07 seconds could crash Python (D18).

## 0.1.0

First release. See [RELEASE_NOTES.md](RELEASE_NOTES.md).
