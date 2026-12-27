<h1 align="center">Music2Math</h1>

<p align="center"><b>A radio that turns any song into equations, and plays the equations back.</b></p>

<p align="center">
  <a href="https://biswajit-sahoo-13.github.io/Muisc2Math/"><b>Open the radio</b></a> ·
  <a href="#check-it-yourself">Check it yourself</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#on-your-own-computer">Install</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <a href="https://github.com/Biswajit-Sahoo-13/Muisc2Math/actions/workflows/ci.yml"><img src="https://github.com/Biswajit-Sahoo-13/Muisc2Math/actions/workflows/ci.yml/badge.svg" alt="Tests on Windows, macOS and Linux" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-2a6b67" alt="MIT licence" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-2a6b67" alt="Python 3.10 or newer" />
  <a href="https://hub.xerj.org/contributors/Biswajit-Sahoo-13"><img src="https://hub.xerj.org/contributors/Biswajit-Sahoo-13/badge.svg" alt="XERJ Corpus Hub contributor" /></a>
</p>

<a href="https://biswajit-sahoo-13.github.io/Muisc2Math/"><img src="docs/images/radio.webp" alt="The website: a silver radio plays while a knob turns from 2048 waves down to 1 and up again. Then a sheet with the equations of the song slides over it" width="100%" /></a>

Put in a song, and it comes out as lines like this one:

```text
mid(t-1.486077)*(812cos48-455cos59+312cos70)
```

`812cos48` is a cosine wave of 48 Hz with strength 812. A full song needs 14,000 to 21,000 of
these waves for every second. Add up all the lines, and you hear the song again.

**[Open the radio](https://biswajit-sahoo-13.github.io/Muisc2Math/)** in your browser. It is free, there
is nothing to install, and your song stays on your computer.

## What you can do with it

- **Hear a song appear.** Turn the big knob down to one wave, then slowly up.
- **Read a whole song as equations**, right below the radio. Change a number and hear what it does.
- **Compare by ear.** Two keys switch between the song and its equations at the same moment.
- **Take a song apart.** The band's players are its kick, clap, hats, bass, chords and melody.
- **Keep it.** Save it as a small `.m2m` file or as text. The page reads every file back and tells
  you how much of the song is in it.
- **Write your own sound** with `sin`, `cos`, `exp` or complex numbers.

It opens songs, videos, `.m2m` and `.txt` files, and [YouTube links](docs/RADIO.md#youtube-links).

<img src="docs/images/score.jpg" alt="The score: a sheet with 380,856 waves in 692 lines, and keys to open, compare, save and check them" width="100%" />

## Check it yourself

You do not have to trust this page. *Open in Dollchan* sends the equations to
[dollchan.net/bytebeat](https://dollchan.net/bytebeat/), a player made by other people. It knows
nothing about this project and gets nothing but the text, and it plays the song.

By hand it works too: save a song as `.txt`, choose `Funcbeat` and `44100Hz` there, and paste all of it.

## How it works

<img src="docs/images/waves.jpg" alt="A cassette opened up, with six ribbons that show the strongest wave in each range from sub bass to treble" width="100%" />

1. The song is cut into short moments that overlap.
2. Each moment becomes a sum of cosine waves. All of them together are exactly the sound.
3. A model of the ear finds the waves you would not miss, and those are left out.
4. What stays is written as text, or packed bit by bit into an `.m2m` file.

What comes out, measured on 25 seconds of two songs and scaled to three minutes:

| Quality | Three minutes | Share of the sound's power that comes back |
|---|---|---|
| Studio, for a song from YouTube | 1.9 to 2.6 MB | 99.6 to 99.8% |
| Clear | 1.2 to 1.8 MB | 99.1 to 99.5% |
| Small | 0.6 to 0.9 MB | 96.5 to 98.0% |
| Tiny | 0.3 to 0.4 MB | 88 to 96% |
| *MP3 at 128 kbit/s, to compare* | *2.9 MB* | *99.1 to 99.9%* |

The numbers are in [`page.json`](data/output/_scoreboard/wave/page.json), next to AAC, Opus and
other settings. This is not magic: MP3 and AAC do something similar inside. A recording
with its voice does not fit into a few kilobytes. A sketch of its beat and bass does.

## On your own computer

```bash
git clone https://github.com/Biswajit-Sahoo-13/Muisc2Math.git
cd Muisc2Math
pip install -e .

m2m beat -i song.mp3 -o out      # a song to equations: an .m2m file, a page that plays it, and a report
m2m unpack -i out/song.m2m       # and back to sound
m2m serve                        # the radio and the players on your own computer
```

There are three engines inside:

| Engine | What you get | Command |
|---|---|---|
| [Wave equations](docs/WAVE_EQUATIONS.md) | The whole song, clean enough to listen to | `m2m beat -i song.mp3 -o out` |
| [Beat equations](docs/BEAT_EQUATIONS.md) | A sketch in a few kilobytes: beat, bass and drop, without the voice | `m2m beat -i song.mp3 -o out --quality normal` |
| [RES](docs/ENGINE.md) | Single sounds with pitch, attack and decay, to read, edit and render again | `m2m res -i song.wav -o out` |

## Documentation

| Document | What is in it |
|---|---|
| [The radio](docs/RADIO.md) | Files, YouTube links, the small engine for Windows, hosting the page |
| [Wave equations](docs/WAVE_EQUATIONS.md) | The `.m2m` format, the ear model, and the comparison with MP3, AAC and Opus |
| [Beat equations](docs/BEAT_EQUATIONS.md) | How a song becomes a few kilobytes, and what gets lost |
| [The engine in detail](docs/ENGINE.md) | The mathematics, all commands, the benchmarks, the structure of the project |
| [Installing](INSTALL.md) | Step by step, also for people who are new to the command line |
| [Browser extension](extension/README.md) | Captures the sound of a tab and turns it into equations |
| [Changelog](CHANGELOG.md) | What is new, and what was wrong and is fixed |

## Contributing

Songs that sound wrong are the best help: [open an issue](https://github.com/Biswajit-Sahoo-13/Muisc2Math/issues) with
the name of the song and what you hear. For code, see [CONTRIBUTING.md](CONTRIBUTING.md). 838
tests run on Windows, macOS and Linux for every change, and a number in these documents needs a
committed measurement behind it.

## Credits

Made by [Biswajit Sahoo](https://github.com/Biswajit-Sahoo-13), KIIT Bhubaneswar.

The page uses [three.js](https://threejs.org) (MIT), Zalando Sans and STIX Two (OFL). The engines
stand on NumPy, SciPy and [librosa](https://librosa.org). YouTube links use
[yt-dlp](https://github.com/yt-dlp/yt-dlp), which everybody installs for themselves. The folders
`bytebeat-composer/` and `site/dollchan/` are the work of
[SthephanShi and others](https://github.com/SthephanShinkufag/bytebeat-composer), under their own
licences.

This project is listed in the [XERJ Corpus Hub](https://hub.xerj.org/corpus/biswajit-sahoo-13--muisc2math),
an open library of source code that AI coding agents search before they write code.

[MIT licence](LICENSE). To cite it, use *Cite this repository* at the top of the GitHub page.
