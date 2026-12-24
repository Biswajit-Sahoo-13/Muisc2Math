```text
Where the harsh sound of version 1 came from: the overload stage (knee), and every layer swapped against the original (hy).
R roughness, Rs roughness in step across bands, F share of noise, X added and M missing loudness; M, L, V are MONA LISA, Lost and the reel.

sec  peak before knee  bent %  over 1.0 %  worst cut dB | D=knee(y)-g*y: D/signal dB   nmr dB  hot frames | share of D by band <170, 170-1k, 1-5k, >5k | R  lin->knee   Rs lin->knee    F lin->knee    X lin->knee
M1   1.73              7.83    1.57       -4.8     |   -24.0               -12.5   0.12       |   35%   44%   11%   11%             | 0.414->0.427  0.121->0.134  0.762->0.762  0.062->0.058
M2   1.75              6.58    1.17       -4.8     |   -25.2               -13.4   0.12       |   32%   42%   15%   11%             | 0.383->0.392  0.099->0.108  0.769->0.768  0.064->0.061
M3   1.77              6.95    1.42       -4.9     |   -24.3               -12.8   0.11       |   32%   45%   13%   10%             | 0.442->0.455  0.140->0.153  0.726->0.726  0.067->0.064

sec  peak before knee  bent %  over 1.0 %  worst cut dB | D=knee(y)-g*y: D/signal dB   nmr dB  hot frames | share of D by band <170, 170-1k, 1-5k, >5k | R  lin->knee   Rs lin->knee    F lin->knee    X lin->knee
L1   0.70              0.00    0.00       -0.0     |  -185.6               -120.0   0.00       |    1%    4%   18%   77%             | 0.523->0.523  0.223->0.223  0.604->0.604  0.046->0.046
L2   0.70              0.00    0.00       -0.0     |  -180.8               -120.0   0.00       |    1%    4%   18%   77%             | 0.546->0.546  0.233->0.233  0.714->0.714  0.050->0.050
L3   0.50              0.00    0.00        0.0     |  -200.0               -120.0   0.00       |  nan%  nan%  nan%  nan%             | 0.430->0.430  0.142->0.142  0.586->0.586  0.041->0.041

sec  peak before knee  bent %  over 1.0 %  worst cut dB | D=knee(y)-g*y: D/signal dB   nmr dB  hot frames | share of D by band <170, 170-1k, 1-5k, >5k | R  lin->knee   Rs lin->knee    F lin->knee    X lin->knee
V1   0.77              0.00    0.00       -0.0     |   -99.7               -84.0   0.00       |    2%    8%   35%   55%             | 0.305->0.305  0.048->0.048  0.909->0.909  0.058->0.058
V2   1.04              0.04    0.00       -0.9     |   -56.1               -42.0   0.00       |    4%   20%   55%   22%             | 0.420->0.419  0.100->0.100  0.915->0.915  0.048->0.048

M1
   original                                       R 0.488  Rs 0.204  F 0.595  X 0.000  M 0.000
   shipped                                        R 0.427  Rs 0.134  F 0.762  X 0.058  M 0.107
   shipped, original below 170 Hz                 R 0.422  Rs 0.130  F 0.760  X 0.058  M 0.103
   original, our bass voices below 170 Hz         R 0.490  Rs 0.205  F 0.597  X 0.002  M 0.008
   original, our bands above 170 Hz               R 0.411  Rs 0.120  F 0.760  X 0.062  M 0.098
   shipped without hiss                           R 0.289  Rs 0.142  F 0.110  X 0.011  M 0.541
   shipped without tones                          R 0.498  Rs 0.152  F 0.936  X 0.039  M 0.178
   bass voices against the real low band: error -11.4 dB re the low band, nmr -11.1 dB, hot frames 0.55; by Hz 25:-4 76:-1 127:3 178:-1 230:-15 282:-19 335:-25 389:-28
   low band alone: roughness original 0.346, ours 0.727
M2
   original                                       R 0.448  Rs 0.171  F 0.596  X 0.000  M 0.000
   shipped                                        R 0.392  Rs 0.108  F 0.768  X 0.061  M 0.108
   shipped, original below 170 Hz                 R 0.386  Rs 0.105  F 0.768  X 0.061  M 0.102
   original, our bass voices below 170 Hz         R 0.448  Rs 0.172  F 0.598  X 0.002  M 0.010
   original, our bands above 170 Hz               R 0.381  Rs 0.099  F 0.768  X 0.064  M 0.098
   shipped without hiss                           R 0.318  Rs 0.161  F 0.121  X 0.012  M 0.547
   shipped without tones                          R 0.460  Rs 0.125  F 0.942  X 0.041  M 0.179
   bass voices against the real low band: error -10.1 dB re the low band, nmr -10.5 dB, hot frames 0.65; by Hz 25:-2 76:1 127:3 178:-2 230:-14 282:-18 335:-24 389:-26
   low band alone: roughness original 0.324, ours 0.734

L1
   original                                       R 0.632  Rs 0.348  F 0.538  X 0.000  M 0.000
   shipped                                        R 0.523  Rs 0.223  F 0.604  X 0.046  M 0.106
   shipped, original below 170 Hz                 R 0.519  Rs 0.222  F 0.599  X 0.045  M 0.101
   original, our bass voices below 170 Hz         R 0.635  Rs 0.349  F 0.541  X 0.003  M 0.008
   original, our bands above 170 Hz               R 0.519  Rs 0.222  F 0.599  X 0.045  M 0.101
   shipped without hiss                           R 0.289  Rs 0.160  F 0.079  X 0.015  M 0.468
   shipped without tones                          R 0.661  Rs 0.272  F 0.933  X 0.021  M 0.269
   bass voices against the real low band: error -13.2 dB re the low band, nmr -12.1 dB, hot frames 0.46; by Hz 25:-12 76:-0 127:2 178:-6 230:-14 282:-17 335:-23 389:-24
   low band alone: roughness original 0.239, ours 0.506
L2
   original                                       R 0.665  Rs 0.352  F 0.635  X 0.000  M 0.000
   shipped                                        R 0.546  Rs 0.233  F 0.714  X 0.050  M 0.114
   shipped, original below 170 Hz                 R 0.546  Rs 0.234  F 0.710  X 0.050  M 0.110
   original, our bass voices below 170 Hz         R 0.663  Rs 0.353  F 0.637  X 0.004  M 0.009
   original, our bands above 170 Hz               R 0.546  Rs 0.234  F 0.710  X 0.050  M 0.110
   shipped without hiss                           R 0.272  Rs 0.143  F 0.102  X 0.011  M 0.557
   shipped without tones                          R 0.677  Rs 0.286  F 0.935  X 0.034  M 0.218
   bass voices against the real low band: error -13.0 dB re the low band, nmr -10.1 dB, hot frames 0.41; by Hz 25:-12 76:-2 127:4 178:1 230:-9 282:-11 335:-18 389:-21
   low band alone: roughness original 0.255, ours 0.494

V1
   original                                       R 0.444  Rs 0.246  F 0.858  X 0.000  M 0.000
   shipped                                        R 0.305  Rs 0.048  F 0.909  X 0.058  M 0.076
   shipped, original below 170 Hz                 R 0.305  Rs 0.049  F 0.909  X 0.058  M 0.073
   original, our bass voices below 170 Hz         R 0.443  Rs 0.243  F 0.858  X 0.002  M 0.005
   original, our bands above 170 Hz               R 0.305  Rs 0.049  F 0.909  X 0.058  M 0.073
   shipped without hiss                           R 0.278  Rs 0.147  F 0.144  X 0.002  M 0.716
   shipped without tones                          R 0.306  Rs 0.046  F 0.936  X 0.054  M 0.086
   bass voices against the real low band: error -10.5 dB re the low band, nmr -11.5 dB, hot frames 0.29; by Hz 25:-6 76:1 127:1 178:-3 230:-15 282:-18 335:-26 389:-27
   low band alone: roughness original 0.122, ours 0.395
V2
   original                                       R 0.717  Rs 0.360  F 0.848  X 0.000  M 0.000
   shipped                                        R 0.419  Rs 0.100  F 0.915  X 0.048  M 0.099
   shipped, original below 170 Hz                 R 0.419  Rs 0.102  F 0.915  X 0.049  M 0.087
   original, our bass voices below 170 Hz         R 0.712  Rs 0.346  F 0.848  X 0.002  M 0.014
   original, our bands above 170 Hz               R 0.419  Rs 0.103  F 0.915  X 0.049  M 0.087
   shipped without hiss                           R 0.496  Rs 0.302  F 0.186  X 0.002  M 0.692
   shipped without tones                          R 0.414  Rs 0.091  F 0.946  X 0.044  M 0.112
   bass voices against the real low band: error -9.5 dB re the low band, nmr -12.7 dB, hot frames 0.60; by Hz 25:-4 76:-3 127:1 178:-4 230:-16 282:-18 335:-24 389:-25
   low band alone: roughness original 0.247, ours 0.655
```
