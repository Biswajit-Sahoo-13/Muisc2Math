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
- YouTube links in the radio: with the engine and yt-dlp on your computer, a pasted link is
  fetched and turned into waves in the background. The engine runs without a window
  (`src/engine.py`, or `start-radio.bat` on Windows), and the page can start it if you allow it. Without the engine the radio can listen to a shared browser
  tab. Links to sound files open directly.
- Two ways to play a YouTube link, side by side on the page: listen along with nothing to
  install, or let the engine fetch it in the background.
- A small engine for Windows, for people without Python: `Music2Math-engine.exe` (110 KB,
  `engine/windows/`). It gets yt-dlp by itself, sits beside the clock, and Windows' list of
  apps removes it.
- The band plays your song: its players are the song's kick, clap, hats, bass, chords and
  melody, and its own rhythms follow the song's beat.
- The score writes any song down by itself, and Levels measures the song that is playing.
- Clear files: `--quality clear` and `studio`, up to 22 kHz (wave format version 2).
- Songs as text (`.m2m` kind `T`, `src/score_text.py`): the whole song, one moment on each
  line, or a short version with one decaying wave or burst of noise on each line. The
  website writes them, and `m2m unpack` plays them.
- Open in Dollchan: a song's equations play in dollchan.net/bytebeat, a player that is not
  ours. A saved `.txt` is a program for it, and the website and `src/score_text.py` read the
  same file.
- Levels says how many waves an `.m2m` file holds, and how many bits each one takes.
- The score sits right below the radio, with Levels after it. It opens songs, `.m2m` and
  `.txt` files, and goes back and forth between a song and its equations at the same moment.
- Noise from a single equation: white noise, rain and ocean waves.

### Changed
- The README is a front page now. Its long technical part is `docs/ENGINE.md`, and the website
  has `docs/RADIO.md`.

### Fixed
- Stems mode saved fewer equations than it had rendered (D13).
- Exact mode was not bit-exact (D14).
- 16-step patterns played four times too slowly (D15).
- Loud songs were distorted by an overload stage (D16).
- Clean high tones could come back as noise (D17).
- Sounds shorter than 0.07 seconds could crash Python (D18).
- The website sent recordings through a limiter, and its files stopped at 16 kHz.
- The first song put in the radio did not start at its beginning.
- The website's text gave back about 72% of a song. It now holds 99.8%.
- The website saved files bigger than the original: 8.4 MB for a song that YouTube sends in
  3.1 MB. It now uses the engine's ear model, and no quality is offered that would be
  bigger than the original.
- A YouTube link failed when YouTube turned the first request away. The engine asks again.
- The website's pointer and its trail were dark on the dark parts of the page.
- Open in Dollchan did nothing while a song was still being written down, and Chrome blocked
  it when copying the text took over five seconds. It is now a plain link, made ahead.
- Titles of YouTube videos in other scripts, such as Korean or Hindi, came out as question marks.
- A hostile website could point its own name at your computer and make the engine fetch videos.

## 0.1.0

First release. See [RELEASE_NOTES.md](RELEASE_NOTES.md).
