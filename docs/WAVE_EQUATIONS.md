# Wave equations: any song as a sum of short cosine waves

```bash
python main.py beat -i song.mp3 -o out/beat                  # best sound (the default)
python main.py beat -i song.mp3 -o out/beat --quality good   # about half the size; "small" halves it again
python main.py unpack -i out/beat/song.m2m                   # back to a WAV
```

[Beat equations](BEAT_EQUATIONS.md) sketch a song in a few KB. Wave equations
write down the sound itself. The song is cut into blocks of 128 to 4096
samples, and every block is

    y(t) = w(t) * ( A1*cos(2*pi*f1*t) + A2*cos(2*pi*f2*t) + ... )

`w` is a smooth window that hands over to the next block, `f = (k + 1/2) * 44100 / (2N)`.
Keep every wave and the sum is the recording, to 12 decimal places
(`tests/test_wave_equation.py`). A file keeps the ones the ear needs, each
rounded as coarsely as the ear allows, and nothing else: no beat, no tempo and
no kind of music is assumed.

## What you get

| Song | Original | Best | Match | Good | Match |
|---|---|---|---|---|---|
| *MONA LISA*, 2:17 | 16.4 MB FLAC | 2.09 MB | 99.1% | 1.11 MB | 96.9% |
| *Metre – Lost*, 7:49 | 18.8 MB MP3 | 5.82 MB | 99.5% | 3.20 MB | 98.4% |
| The reel, 0:15 | part of a video | 157 KB | 99.3% | 78 KB | 97.7% |

*Match* is the share of the waveform's power that the equations reproduce
(`data/output/_scoreboard/wave/songs.json`).

Against ffmpeg's encoders on 18 clips of 10 s (pop, house, stems, and
synthesised piano, strings, guitar, castanets, glockenspiel, applause and a
jazz trio without a steady tempo), at matched volume: how many times the bytes
does each need for the same grade?

| Quality, average size | Opus | AAC | MP3 |
|---|---|---|---|
| best, 95 kbit/s | 1.15 / 1.40 / 1.48 | 1.46 / 1.52 / 1.56 | 1.35 / 1.47 / 1.65 |
| good, 53 kbit/s | 1.15 / 1.35 / 0.70 | 1.71 / 1.88 / 1.08 | 1.63 / 1.49 / 1.34 |
| small, 24 kbit/s | 1.23 / 1.51 / 1.26 | 2.48 / 2.33 / 2.11 | 2.83 / 2.72 / 2.85 |

The three grades: spectral similarity (ViSQOL-style) / added noise against a
masking threshold / share of moments with audible added noise. The masking
judge was written separately from the encoder's ear model. Per clip:
`data/output/_scoreboard/wave/comparison.json`. The average hides a spread:
tonal music gains most (glockenspiel 5 times), and on dense, loud pop the good
quality is only level with Opus or somewhat behind it. These are measurements,
not a listening test; seven clips are synthesised, and ffmpeg's own AAC encoder
is not the best one there is.

## Clear files: version 2

The qualities above stop at 16 kHz and allow noise up to the edge of what the ear
notices. `--quality clear` and `studio` keep far below that edge and reach 22 kHz.
Such a file (version 2 in the header) holds two streams of the same kind: the
waves up to 16 kHz, and what lies above, mirrored (`y[n] * (-1)^n` turns 22 kHz
into 0) so that the same coder writes it. Old files play as before.

Measured on 25 s of each song, written by the website (`data/output/_scoreboard/wave/clear.json`):
bit rate, match, and signal to error between 2 and 6 kHz.

| Quality | *MONA LISA* | *Metre – Lost* |
|---|---|---|
| small | 117 kbit/s, 98.72%, 12 dB | 99 kbit/s, 99.28%, 13 dB |
| clear | 393 kbit/s, 99.9885%, 32 dB | 304 kbit/s, 99.9897%, 32 dB |
| studio | 643 kbit/s, 99.9993%, 44 dB | 497 kbit/s, 99.9994%, 44 dB |

## Can noise be an equation?

Yes, in three ways, and they cost very different amounts:

- **Noise made by a formula**: `2*mod(43758.5453*sin(12.9898*n), 1) - 1` hisses
  for ever in one line. *White noise*, *Rain* and *Ocean waves* on the player
  page are made of it.
- **Recorded noise that sounds the same**: its loudness per band and moment,
  filled with noise from a seeded formula. That is what cymbals and breath
  become in a small file.
- **Recorded noise, exactly**: also a sum of cosines, but it needs as many
  numbers as it has samples. Noise has no pattern, so there is nothing to save.

## The parts that had to be right

| What | What went wrong without it |
|---|---|
| D16: no overload stage | Peaks above 0.7 were rounded off; 7% of the samples of a loud song were bent. Loud songs are now turned down as a whole |
| D17: texture only where the song is noise | A clean 12 kHz tick came back as a burst of noise from 12 to 14 kHz |
| Kept waves carry the power of the dropped ones | Quiet bands came back up to 1 dB too soft, unevenly |
| Bookkeeping shared between short blocks | It took up to 14 of 48 kbit/s |

## Two decoders

`site/beat.html` decodes the same files in the browser. All predictions are
integer arithmetic; the tables that come from `atan` are written out in the
page. The tests compare both decoders wave by wave and sample by sample.

The website in `site/home/` uses a generated copy of that decoder (`core.js`), and
its `pen.js` writes these files in the browser with a simpler ear model. Any
decoder plays them; `m2m beat` makes the better file.
