```text
Independent check of the tone equations (tests of the checker first).

window 10546 samples = 239 ms; share of its energy inside the step: 97.7 %; -6 dB width 11.4 Hz
white   false peaks/step at >=10,12,13,15 dB: [3.677, 0.131, 0.011, 0.0] | random pitch 'confirmed' at >=6,10,12,15 dB:  ['48.4%', '2.6%', '0.1%', '0.0%']
pink    false peaks/step at >=10,12,13,15 dB: [3.992, 0.111, 0.006, 0.0] | random pitch 'confirmed' at >=6,10,12,15 dB:  ['48.6%', '2.9%', '0.1%', '0.0%']
bursts  false peaks/step at >=10,12,13,15 dB: [2.304, 0.064, 0.014, 0.0] | random pitch 'confirmed' at >=6,10,12,15 dB:  ['31.1%', '1.4%', '0.0%', '0.0%']
tones over pink noise at -50 dBFS total:
   level -20..0 dB:  138 tones, found (>=12 dB) 100.0 %, pitch error median 0.0 / P90 0.2 cents, level error median -0.55 dB, P90 |1.0| dB
   level -30..-20 dB:  569 tones, found (>=12 dB) 100.0 %, pitch error median 0.0 / P90 0.3 cents, level error median -0.47 dB, P90 |1.0| dB
   level -40..-30 dB:  670 tones, found (>=12 dB) 100.0 %, pitch error median 0.0 / P90 0.5 cents, level error median -0.45 dB, P90 |0.9| dB
   level -50..-40 dB:  601 tones, found (>=12 dB)  96.8 %, pitch error median 0.0 / P90 1.8 cents, level error median -0.44 dB, P90 |1.0| dB
   level -70..-50 dB:  214 tones, found (>=12 dB)  92.5 %, pitch error median 0.1 / P90 2.1 cents, level error median -0.29 dB, P90 |1.3| dB
   'clear' peaks (>=12 dB, within 30 dBA of the strongest): 3032, not a true tone of this or a neighbouring step: 15 (0.49 %)
tones over pink noise at -35 dBFS total:
   level -20..0 dB:  138 tones, found (>=12 dB) 100.0 %, pitch error median 0.0 / P90 0.3 cents, level error median -0.54 dB, P90 |1.0| dB
   level -30..-20 dB:  569 tones, found (>=12 dB) 100.0 %, pitch error median 0.0 / P90 0.6 cents, level error median -0.48 dB, P90 |1.0| dB
   level -40..-30 dB:  670 tones, found (>=12 dB)  99.7 %, pitch error median 0.1 / P90 1.2 cents, level error median -0.39 dB, P90 |1.0| dB
   level -50..-40 dB:  601 tones, found (>=12 dB)  89.2 %, pitch error median 0.1 / P90 2.4 cents, level error median -0.35 dB, P90 |1.5| dB
   level -70..-50 dB:  214 tones, found (>=12 dB)  60.7 %, pitch error median 0.1 / P90 1.6 cents, level error median -0.14 dB, P90 |2.4| dB
   'clear' peaks (>=12 dB, within 30 dBA of the strongest): 3251, not a true tone of this or a neighbouring step: 6 (0.18 %)

reel orig  window 1.1 steps: clear peaks per step   3.96
reel orig  window 2.2 steps: clear peaks per step   5.53
reel orig  window 4.4 steps: clear peaks per step   6.71
reel self  window 2.2 steps: clear peaks per step   1.11
reel hiss  window 2.2 steps: clear peaks per step   0.21
--- reel: % of tone equations confirmed at >=12 dB within 30 c   (unweighted | loudness-weighted)
   orig  1.1 steps: engine   6.1 |  14.5   semitone-shifted   0.6 |   1.3   random step   0.9 |   2.2
   orig  2.2 steps: engine   9.9 |  21.1   semitone-shifted   1.2 |   2.1   random step   1.0 |   1.8
   orig  4.4 steps: engine  11.7 |  23.7   semitone-shifted   1.6 |   2.6   random step   1.4 |   2.6
   self  2.2 steps: engine  11.0 |  25.7   semitone-shifted   0.9 |   2.0   random step   1.5 |   3.6
   hiss  2.2 steps: engine   0.1 |   0.1   semitone-shifted   0.0 |   0.0   random step   0.1 |   0.1
   any of the 3 windows: engine  13.2 |  26.1   semitone-shifted   1.7 |   2.9   random step   1.6 |   3.1
   tones that stand out in the equations' own sound: 11.0 % of all; of these confirmed in the original:  71.6 |  73.2 (any window),  63.8 |  64.0 (2.2 steps); semitone-shifted   5.2 |   5.5
mona orig  window 1.1 steps: clear peaks per step  13.78
mona orig  window 2.2 steps: clear peaks per step  19.69
mona orig  window 4.4 steps: clear peaks per step  27.36
mona self  window 2.2 steps: clear peaks per step   5.04
mona hiss  window 2.2 steps: clear peaks per step   0.39
--- mona: % of tone equations confirmed at >=12 dB within 30 c   (unweighted | loudness-weighted)
   orig  1.1 steps: engine  40.7 |  52.9   semitone-shifted   9.2 |  10.3   random step  16.6 |  18.1
   orig  2.2 steps: engine  58.0 |  70.3   semitone-shifted  14.7 |  16.6   random step  25.7 |  27.2
   orig  4.4 steps: engine  61.8 |  73.1   semitone-shifted  17.2 |  19.1   random step  29.5 |  30.9
   self  2.2 steps: engine  56.8 |  71.2   semitone-shifted   9.5 |  10.6   random step  16.5 |  17.7
   hiss  2.2 steps: engine   0.0 |   0.0   semitone-shifted   0.0 |   0.1   random step   0.1 |   0.1
   any of the 3 windows: engine  68.6 |  79.0   semitone-shifted  20.0 |  21.9   random step  34.0 |  35.9
   tones that stand out in the equations' own sound: 56.8 % of all; of these confirmed in the original:  89.4 |  91.2 (any window),  83.4 |  85.9 (2.2 steps); semitone-shifted  24.4 |  24.3

lost orig  window 1.1 steps: clear peaks per step  17.07
lost orig  window 2.2 steps: clear peaks per step  26.57
lost orig  window 4.4 steps: clear peaks per step  29.16
lost self  window 2.2 steps: clear peaks per step   7.30
lost hiss  window 2.2 steps: clear peaks per step   0.16
--- lost: % of tone equations confirmed at >=12 dB within 30 c   (unweighted | loudness-weighted)
   orig  1.1 steps: engine  70.5 |  79.2   semitone-shifted  18.0 |  17.7   random step  51.0 |  56.5
   orig  2.2 steps: engine  68.1 |  81.1   semitone-shifted  16.7 |  18.2   random step  46.6 |  52.3
   orig  4.4 steps: engine  62.9 |  75.9   semitone-shifted  14.7 |  15.9   random step  45.4 |  51.4
   self  2.2 steps: engine  69.6 |  84.3   semitone-shifted  10.2 |  10.9   random step  35.5 |  41.2
   hiss  2.2 steps: engine   0.1 |   0.1   semitone-shifted   0.1 |   0.1   random step   0.1 |   0.1
   any of the 3 windows: engine  78.5 |  87.3   semitone-shifted  22.4 |  22.7   random step  58.8 |  65.2
   tones that stand out in the equations' own sound: 69.6 % of all; of these confirmed in the original:  93.7 |  94.4 (any window),  89.2 |  91.2 (2.2 steps); semitone-shifted  24.8 |  23.8

=== reel: audible tone equations 116, without a clear original peak: 33 (28.4 %; loudness-weighted 26.8 %)
   clear peak 30-50 cents away                          2  (1.7 % of the audible tones)
   nothing there                                        5  (4.3 % of the audible tones)
   only a weak bump (8-12 dB) there                    26  (22.4 % of the audible tones)
   t=   7.96 s  tone   678.6 Hz at  -37.4 dB; original there  -42.4 dB; nearest clear peak   280.1 Hz (+1532 c, -31.0 dB)
   t=  11.65 s  tone   678.6 Hz at  -37.4 dB; original there  -40.9 dB; nearest clear peak 14251.6 Hz (-5271 c, -70.8 dB)
   t=   4.15 s  tone   595.9 Hz at  -51.0 dB; original there  -34.8 dB; nearest clear peak   748.4 Hz ( -395 c, -25.7 dB)
=== mona: audible tone equations 5698, without a clear original peak: 604 (10.6 %; loudness-weighted 8.8 %)
   clear peak 30-50 cents away                        286  (5.0 % of the audible tones)
   clear peak 50-150 cents away (wrong semitone)       29  (0.5 % of the audible tones)
   nothing there                                       31  (0.5 % of the audible tones)
   only a weak bump (8-12 dB) there                   244  (4.3 % of the audible tones)
   the note is in the next/previous step               14  (0.2 % of the audible tones)
   t=  10.07 s  tone   986.6 Hz at  -21.0 dB; original there  -21.5 dB; nearest clear peak   826.7 Hz ( +306 c, -17.7 dB)
   t= 118.11 s  tone   493.3 Hz at  -21.0 dB; original there  -23.2 dB; nearest clear peak   544.9 Hz ( -172 c, -18.9 dB)
   t=  81.81 s  tone  1045.3 Hz at  -24.7 dB; original there  -35.9 dB; nearest clear peak   932.4 Hz ( +198 c, -26.7 dB)
   t= 115.94 s  tone   986.6 Hz at  -24.7 dB; original there  -27.4 dB; nearest clear peak  1065.9 Hz ( -134 c, -26.2 dB)
   t= 103.33 s  tone   783.1 Hz at  -24.0 dB; original there  -25.4 dB; nearest clear peak   832.0 Hz ( -105 c, -22.3 dB)
   t=  65.51 s  tone  2956.5 Hz at  -27.0 dB; original there  -32.8 dB; nearest clear peak  2590.4 Hz ( +229 c, -27.6 dB)
   t=  69.85 s  tone   739.1 Hz at  -24.7 dB; original there  -25.3 dB; nearest clear peak   773.1 Hz (  -78 c, -20.9 dB)
   t=  62.35 s  tone   493.3 Hz at  -23.5 dB; original there  -27.7 dB; nearest clear peak   836.2 Hz ( -914 c, -36.6 dB)
   t=  12.90 s  tone   986.6 Hz at  -27.0 dB; original there  -27.5 dB; nearest clear peak  1034.1 Hz (  -81 c, -21.9 dB)
   t=   6.27 s  tone   348.8 Hz at  -21.7 dB; original there  -27.2 dB; nearest clear peak   277.1 Hz ( +399 c, -18.1 dB)

=== lost: audible tone equations 10394, without a clear original peak: 659 (6.3 %; loudness-weighted 5.6 %)
   clear peak 30-50 cents away                        368  (3.5 % of the audible tones)
   clear peak 50-150 cents away (wrong semitone)       42  (0.4 % of the audible tones)
   nothing there                                       27  (0.3 % of the audible tones)
   only a weak bump (8-12 dB) there                   215  (2.1 % of the audible tones)
   the note is in the next/previous step                7  (0.1 % of the audible tones)
   t=   6.25 s  tone   493.1 Hz at  -33.0 dB; original there  -47.2 dB; nearest clear peak   523.4 Hz ( -103 c, -22.3 dB)
   t= 136.71 s  tone   658.3 Hz at  -35.6 dB; original there  -38.2 dB; nearest clear peak   783.9 Hz ( -302 c, -31.7 dB)
   t= 224.44 s  tone  1477.8 Hz at  -38.5 dB; original there  -43.6 dB; nearest clear peak  1307.8 Hz ( +211 c, -39.6 dB)
   t= 230.44 s  tone  1394.8 Hz at  -38.5 dB; original there  -43.9 dB; nearest clear peak  1564.0 Hz ( -198 c, -42.6 dB)
   t= 232.19 s  tone  1394.8 Hz at  -38.6 dB; original there  -42.0 dB; nearest clear peak  1303.1 Hz ( +118 c, -39.5 dB)
   t= 127.97 s  tone   246.6 Hz at  -29.6 dB; original there  -23.2 dB; nearest clear peak   256.3 Hz (  -67 c, -22.3 dB)
   t= 353.90 s  tone   246.6 Hz at  -30.0 dB; original there  -31.2 dB; nearest clear peak   394.8 Hz ( -815 c, -41.1 dB)
   t= 369.89 s  tone   246.6 Hz at  -30.0 dB; original there  -31.2 dB; nearest clear peak   395.0 Hz ( -816 c, -41.1 dB)
   t= 118.72 s  tone   232.7 Hz at  -30.0 dB; original there  -31.3 dB; nearest clear peak   263.3 Hz ( -214 c, -23.7 dB)
   t= 181.95 s  tone   232.7 Hz at  -30.0 dB; original there  -29.3 dB; nearest clear peak   253.2 Hz ( -146 c, -22.9 dB)
```
