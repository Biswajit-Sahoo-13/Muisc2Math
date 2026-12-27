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

Measured on 25 s of each song (`data/output/_scoreboard/wave/page.json`): bit rate
and match.

| Quality | *MONA LISA* | *Metre – Lost* |
|---|---|---|
| clear | 430 kbit/s, 99.99% | 331 kbit/s, 99.99% |
| studio | 675 kbit/s, 99.999% | 520 kbit/s, 99.999% |

## The website's files

The website writes the same files with the same ear model (`ear` in `site/home/pen.js`).
Two things are its own. Loud waves are kept more exactly than the ear asks for: that
costs little and brings the sum closer to the song (`most`). And the best quality depends
on what came in, because a file bigger than the original helps nobody.

| Level | *MONA LISA* | *Metre – Lost* | Three minutes |
|---|---|---|---|
| Studio, from a WAV or FLAC | 321 kbit/s, 99.99% | 243 kbit/s, 99.99% | 5.5 to 7.2 MB |
| Studio, from a 320 kbit/s file | 214 kbit/s, 99.95% | 155 kbit/s, 99.98% | 3.5 to 4.8 MB |
| Studio, from YouTube | 114 kbit/s, 99.6% | 84 kbit/s, 99.8% | 1.9 to 2.6 MB |
| Clear | 79 kbit/s, 99.1% | 55 kbit/s, 99.5% | 1.2 to 1.8 MB |
| Small | 41 kbit/s, 96.5% | 26 kbit/s, 98.0% | 0.6 to 0.9 MB |
| Tiny | 17 kbit/s, 88.3% | 15 kbit/s, 96.0% | 0.3 to 0.4 MB |

By two judges that share nothing with the writer, *Studio from YouTube* is level with AAC
and MP3 at 128 kbit/s, *Clear* lies between AAC and Opus at 64 kbit/s, and *Small* does not
reach Opus at 32 kbit/s. The numbers are in the same file; it was not a listening test.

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
its `pen.js` writes these files in the browser. `tests/test_score_text.py` holds the
page's files and its ear to Python's.

There is also a player that is not ours. dollchan.net/bytebeat runs JavaScript, and in its
`Funcbeat` mode at `44100Hz` it plays a saved `.txt`: the lines of the song between two
backticks, and about 30 lines of code that add them up. The same test runs that code the way
Dollchan does and compares it with Python, sample by sample.
