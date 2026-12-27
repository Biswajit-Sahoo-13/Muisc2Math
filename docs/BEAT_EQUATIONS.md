# Beat equations: a song's beat, pitch and drop in a few kilobytes

```bash
python main.py beat -i song.mp3 -o out/beat --quality normal   # song -> .m2m, a player page, a WAV, a report
python main.py unpack -i out/beat/song.m2m      # .m2m -> sound, on any machine with this repo
python main.py serve                            # then open http://127.0.0.1:8765/beat
python tools/build_beat_page.py out/beat/*.m2m -o out/beat/songs.html     # all your songs on one page
```

The RES engine fits a waveform. This one writes a score: the song is cut on
its own beat grid, and each sixteenth note is one decaying equation.

    y(t) = bass(u) + kick(u) + sum over bands of  A * (E/A)^u * (tones(t) + hiss(t))

    bass, kick   A * (E/A)^u * sin(2*pi*(f0*u + (f1 - f0)*u^2/2) + phase)
    tones        the strongest exact pitches, cos(2*pi*f*t + phi)
    hiss         seeded noise inside one band: hats, snares, breath

`u` runs from 0 to 1 across a step. It is the form the "math remix" reels use
(`y = 6*exp(-3*(x mod 4)) - 3 + 0.4*sin(20*(x mod 6))`), with the numbers
measured from the song instead of picked by hand.

## What you get, and what you do not

You get the song's tempo, its hits, its bass line, its notes and its drop, at
the right moments and the right loudness. You do not get the recording: voices
turn into tones, and the noise is new noise of the same level and colour. For
a copy that sounds the same, use Opus or FLAC.

For a song that sounds like the song, use [wave equations](WAVE_EQUATIONS.md).

Are the equations right? A checker that shares no code with the engine looked
for each audible tone equation in the original: 89% are there in *MONA LISA*,
94% in *Lost* and 72% in the reel, within 30 cents; tones moved by random
semitones are "there" 24%, 25% and 5% of the time. But only 57%, 70% and 11%
of the tone equations are audible at all: the rest is covered by hiss
(`data/output/_scoreboard/beat/audit_notes.md`).

Measured on whole songs by `src/beat_match.py`, which listens to the two
sounds and shares no code with the extractor. The reports, with the SHA-256 of
each source, are in `data/output/_scoreboard/beat/`.

| Song | Length | The file | As equations | Hits kept | Held bass in tune | Bass waveform | Drop: song / equations |
|---|---|---|---|---|---|---|---|
| *Metre – Lost*, whole song | 7:49 | 18.8 MB | 50.4 KB | 91.8% | 99.9%, 4.0 cents | 0.98 | 271.00 s / 271.02 s |
| *MONA LISA*, whole song | 2:17 | 16.4 MB | 24.9 KB | 91.5% | 98.2%, 11.8 cents | 0.97 | 4.02 s / 4.10 s |
| The "math remix" reel, from 0:20 | 0:15 | part of a video | 2,671 bytes | 68.5% | 99.3%, 10.5 cents | 0.95 | 7.82 s / 7.82 s |

- **Hits kept**: hits of the song that have a hit within 30 ms in the equations.
- **Held bass in tune**: energy-weighted share of steady bass notes within half
  a semitone, and the average distance in cents.
- **Bass waveform**: sample-by-sample correlation below 150 Hz.
- **Drop**: one drop of the song, and its counterpart in the equations. Dance
  music drops more than once; the player marks every drop within 3 dB of the
  hardest (`find_drops`): six in *Lost*, three in *MONA LISA*, one in the reel.

The same ten-second fixtures in every format, graded by the project's own
fidelity benchmark (`python tools/size_report.py`; saved in
`data/output/_scoreboard/after/size_report.json`):

| Ten seconds of | Beat equations | RES equations | Opus at 12 kbit/s | RES + exact residual | FLAC |
|---|---|---|---|---|---|
| *score for lossy formats* | *bytes (score)* | *bytes (score)* | *bytes (score)* | *bytes, exact* | *bytes, exact* |
| `mix_lost` | 1,448 (63) | 9,460 (80) | 14,890 (96) | 196,178 | 168,110 |
| `stem_bass` | 859 (91) | 7,084 (55) | 16,771 (86) | 94,620 | 67,684 |
| `stem_drums` | 2,448 (37) | 9,363 (26) | 15,850 (70) | 323,585 | 310,819 |
| `stem_other` | 1,693 (63) | 10,924 (56) | 16,081 (81) | 283,280 | 265,796 |
| `stem_vocals` | 1,481 (34) | 23,121 (56) | 15,735 (88) | 215,419 | 170,118 |

On the bass, drum and instrument stems the beat equations score above the RES
engine at a fraction of the size. On the full mix, and above all on a **voice
alone**, the RES engine is closer. An ordinary codec at 12 kbit/s beats both
almost everywhere (the bass stem is the exception). Beat equations are for the
range below that: Opus starts at 6 kbit/s, and these files run at 0.6-2.

## Why it is this small

A stored song is tables of small whole numbers, and songs repeat. Each number
is predicted from the step before, the same step one beat, one bar and two
bars ago, and the neighbouring band; an arithmetic coder charges only for the
surprise (`src/m2m_codec.py`). The fitter knows what the coder charges, so
between two values nobody could tell apart it picks the one the song already
used.

## The parts that had to be right

| What | What went wrong without it |
|---|---|
| The grid is fitted to sharp attacks only | The slow rise of an 808 pulled the lines 20 ms late, and hats smeared over two steps: 80% of hits kept instead of 92% |
| Powers are read 12 ms before each line | In one intro a third of the clicks lead the beat by 12 ms: 71% kept instead of 91% |
| Bass pitch in eighths of a semitone, read over 45 ms or more | Whole Hz is a third of a semitone at 45 Hz, and one segment is under two cycles long |
| A second bass voice | A kick slides from 150 to 40 Hz under a held note; one oscillator followed the kick and left the note |
| Hiss is read under the peaks | Counting what the peaks explain made the result 1.5-3 dB too noisy |
| The grid may shift | A video cut, or a band that breathes, moves the beat; `shift` stores where and by how much |

## The `.m2m` file

    "M2M"  kind (1 byte)  CRC-32 of the payload  payload

| kind | holds | made by |
|---|---|---|
| `B` | beat equations | `m2m beat --quality normal` |
| `W` | a song as waves (version 2 reaches 22 kHz), see [WAVE_EQUATIONS.md](WAVE_EQUATIONS.md) | `m2m beat`, or the website |
| `T` | a song as text | the website (`site/home/`) |
| `P` | a Math-DAW project: music *written* as equations | `m2m pack -i project.json` |
| `R` | a RES ledger, every number its renderer reads | `m2m pack -i res_ledger.json` |
| `X` | a RES ledger plus the exact residual | `m2m pack -i res_ledger.json --exact original.wav` |

Kind `P` is the one that is small *and* exact: "Math remix", the reel's drop
with every sound an equation, is 545 bytes. Kind `X` returns the
original's own samples, checked by a CRC, and is **larger than plain FLAC** on
every fixture above: a residual from an independent render costs about as many
bits as the audio did. It is there for when the equations are wanted as well.

A damaged file is refused, never played.

### Songs as text

A file of kind `T`, or a plain `.txt` file, holds lines that are added together. They
come in two sorts. The first is the whole song, one moment on each line:

    # mid(u) = 0.0001*sin(pi/2*sin(pi*(10.7666*u+1/4))^2) from u = -0.0232 to 0.0697, else 0
    # length 137.22993
    mid(t-1.486077)*(812cos48-455cos59+312cos70-98cos81)
    side(t-1.486077)*(14cos48-14cos59-16cos70)
    re(mid(t-1.532517)*(650e^(48i)-100e^(59i)))

`812cos48` is short for `812*cos(2*pi*48*u)`, and `u` runs from the start of the moment,
here `t - 1.486077`. `mid(u)` is a hill of 93 ms. The moments start 2048 samples apart
and overlap, so that their sum is the song: it is the transform of
[WAVE_EQUATIONS.md](WAVE_EQUATIONS.md) with blocks of one size, written out. `side` is the
same hill, added on the left and taken away on the right, and `e^(48i)` inside `re( )` is
the same wave as a turning arrow. The website keeps every wave the ear would miss and
all the strong ones: 99.8% of the song's power, in 14,000 to 21,000 waves a second
(`data/output/_scoreboard/wave/page.json`). That is some 30 MB of text for three minutes.
The `.m2m` file of the same song holds the same kind of sums in 1 to 2 MB, so the text is
for reading and changing, and the file for keeping.

The second sort is short, one struck sound on each line:

    # length 137.20
    # name My song
    0.183*exp(-7.1*(t-0.512))*cos(2*pi*48.4*(t-0.512)+1.57)*(0.512<t<0.862) # pan 0.2
    0.021*exp(-38*(t-1.204))*noise(5200,9500)*(1.204<t<1.31)
    re(0.183*exp((-7.1+304.11i)*(t-0.512)+1.57i))*(0.512<t<0.862)

They are a struck wave, a burst of noise between two pitches, and the first line
again as a complex number. The website finds some 110 such lines a second in a song,
one struck sound after the other. The result is a sketch, about 70 to 80% of the song's
power. `src/score_text.py` plays every form shown here. The website
also plays free formulas, such as `y = 3sin(2π·220t)e^(-5·mod(t,0.5))`; Python
refuses those.

## Two players, one instrument

`site/beat.html` contains its own decoder and synthesizer, so a page with a
song inside plays from a double-click with no server and no other file.
`tests/test_beat_player_parity.py` runs that code in Node and holds it to the
Python renderer: the same numbers, and the same samples to 1e-7. If you change
a formula or a constant on one side, change the other. Two exceptions are
deliberate: `R` and `X` files need the Python engine, and hand-written songs
that use `rnd` get another draw of the same white noise.

A song file may come from anyone, so equations in it are parsed into a tree of
known names and never run as text. For the same reason the page also works on
sites that forbid making code from text. Shown inside another site, it hides
the buttons that need what the site does not allow.

## Defects fixed on the way

Pinned as tests; the numbering continues D1-D12 in `docs/res_research.md`.

- **D13** Stems mode kept the audio of a rejected prune but saved the pruned
  equations: a real ledger held 542 of the 4,839 equations that made its
  audio, and re-rendered at 0.89-0.95 correlation instead of 1.0
  (`tests/test_res_shipped_equations.py`).
- **D14** The exact mode scaled the residual to its own peak instead of the
  source's 16-bit grid: 44.6% of the samples of a real run came back up to two
  steps wrong (`tests/test_exact_codec.py`).
- **D15** Sixteen-step patterns advanced one step per *beat*, so the phonk
  suite's kick hit every 1.71 s instead of every 0.43 s, and kick sweeps used
  absolute time, so no two kicks matched. `recreate-song` rendered one fixed
  composition whatever the input was (`tests/test_pattern_timing.py`,
  `tests/test_beat_song.py`).

## Not solved

- Voices. A voice alone scores 34 out of 100; do not expect to follow the words.
- Hits between the sixteenths (fast hat rolls, triplets) snap to the nearest
  step.
- Buzzing sounds with their own slow pulse, like equation B under the reel's
  drop, keep fewer hits (see the reel's row). Its level swings 14 dB every
  20-30 ms inside one held note, and the detector counts the restart of that
  pulse as a hit; the reel's other hits are within 12 ms.
