# Per-scene reference clips: investigation

Reference = n normal training videos of the same dataset (3 seeds = 3 different choices). Fit set builds the
memory bank; a held-out calibration set (about 20 %) sets the threshold at its 99th percentile of smoothed
scores. No test label is used for the threshold. Comparator = within-video robust z >= 3.5 on the same
test scores with the same event rules. Values are mean (min - max) over the seeds.

| dataset | reference clips | rule | frame AUC | frame F1 | frame FPR | event F1 @0.5 | false-alarm events |
|---|---|---|---|---|---|---|---|
| ucsd_ped2 | 2 | reference threshold | 0.761 (0.638 - 0.846) | 0.771 (0.508 - 0.904) | 0.459 (0.133 - 0.693) | 0.703 (0.364 - 0.960) | 1.7 (0 - 3) |
| ucsd_ped2 | 2 | within-video z | 0.711 (0.573 - 0.791) | 0.108 (0.063 - 0.157) | 0.050 (0.014 - 0.119) | 0.080 (0.000 - 0.133) | 1.0 (1 - 1) |
| ucsd_ped2 | 4 | reference threshold | 0.790 (0.758 - 0.847) | 0.815 (0.730 - 0.910) | 0.366 (0.235 - 0.575) | 0.660 (0.500 - 0.960) | 2.0 (0 - 3) |
| ucsd_ped2 | 4 | within-video z | 0.690 (0.647 - 0.768) | 0.109 (0.104 - 0.114) | 0.064 (0.019 - 0.113) | 0.131 (0.125 - 0.133) | 1.3 (1 - 2) |
| ucsd_ped2 | 8 | reference threshold | 0.781 (0.752 - 0.803) | 0.688 (0.478 - 0.871) | 0.224 (0.077 - 0.354) | 0.509 (0.273 - 0.645) | 1.7 (1 - 3) |
| ucsd_ped2 | 8 | within-video z | 0.685 (0.634 - 0.752) | 0.111 (0.097 - 0.135) | 0.069 (0.025 - 0.130) | 0.128 (0.118 - 0.133) | 1.3 (1 - 2) |
| ucsd_ped2 | 16 | reference threshold | 0.782 (0.767 - 0.792) | 0.652 (0.394 - 0.784) | 0.233 (0.008 - 0.362) | 0.480 (0.316 - 0.571) | 0.7 (0 - 1) |
| ucsd_ped2 | 16 | within-video z | 0.658 (0.632 - 0.673) | 0.101 (0.096 - 0.104) | 0.060 (0.030 - 0.119) | 0.137 (0.133 - 0.143) | 1.0 (1 - 1) |
| avenue | 2 | reference threshold | 0.737 (0.693 - 0.779) | 0.490 (0.445 - 0.521) | 0.196 (0.032 - 0.508) | 0.232 (0.187 - 0.293) | 21.0 (8 - 36) |
| avenue | 2 | within-video z | 0.752 (0.735 - 0.784) | 0.466 (0.450 - 0.477) | 0.063 (0.041 - 0.082) | 0.204 (0.189 - 0.213) | 22.3 (14 - 35) |
| avenue | 4 | reference threshold | 0.810 (0.796 - 0.827) | 0.518 (0.390 - 0.592) | 0.079 (0.003 - 0.138) | 0.266 (0.194 - 0.319) | 14.7 (1 - 25) |
| avenue | 4 | within-video z | 0.792 (0.781 - 0.798) | 0.498 (0.475 - 0.525) | 0.060 (0.053 - 0.069) | 0.288 (0.266 - 0.300) | 14.3 (13 - 16) |
| avenue | 8 | reference threshold | 0.803 (0.785 - 0.816) | 0.448 (0.355 - 0.498) | 0.116 (0.007 - 0.322) | 0.256 (0.216 - 0.318) | 9.0 (4 - 17) |
| avenue | 8 | within-video z | 0.780 (0.772 - 0.789) | 0.427 (0.395 - 0.483) | 0.030 (0.028 - 0.033) | 0.294 (0.241 - 0.357) | 9.0 (7 - 10) |
| avenue | 16 | reference threshold | 0.800 (0.798 - 0.802) | 0.542 (0.512 - 0.563) | 0.208 (0.146 - 0.324) | 0.278 (0.273 - 0.282) | 27.7 (20 - 32) |
| avenue | 16 | within-video z | 0.791 (0.785 - 0.798) | 0.415 (0.413 - 0.418) | 0.027 (0.026 - 0.028) | 0.267 (0.261 - 0.276) | 9.0 (8 - 10) |

Anomalous share of test frames: ucsd_ped2 0.820, avenue 0.242.
Flag-every-frame event F1 @0.5: ucsd_ped2 0.917, avenue 0.105.
