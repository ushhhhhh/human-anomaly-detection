# Per-scene normal reference clips (investigation, not adopted)

Problem being studied: the app's anomaly rule assumes that most of an uploaded video is normal, because each video is
compared with its own median. Option 1 asks whether normal footage of the scene can replace that assumption.

## What was run

    python experiments/reference_scene/run_reference_scene.py   # -> outputs/reference_scene_2026-12-19/
    python experiments/reference_scene/diagnose_shift.py        # -> .../shift_diagnostic.txt

- Datasets: UCSD Ped2 and CUHK Avenue, with the appearance+motion feature set.
- Reference sizes 2, 4, 8, 16 normal training clips; 3 seeds (different choices of clips).
- Each reference is split as in the research protocol: a fit set builds the memory bank, and a held-out calibration
  set (about 20 %) sets the threshold at the 99th percentile of its smoothed scores. No test label is used for the
  threshold. The same fit-only model scores the test videos.
- Comparator: the app's within-video robust z (z >= 3.5) on the same test scores with the same event rules.
- An earlier run cross-fitted the reference clips. It was superseded because the threshold and the test scores then
  came from memory banks of different sizes. Its output is kept in
  `outputs/reference_scene_2026-12-19_run1_crossfit_superseded/`.

## Results (mean over 3 seeds, 16 reference clips)

| dataset | rule | frame AUC | frame F1 | frame FPR | event F1 @0.5 | false-alarm events |
|---|---|---|---|---|---|---|
| UCSD Ped2 | reference threshold | 0.782 | 0.652 | 0.233 | 0.480 | 0.7 |
| UCSD Ped2 | within-video z | 0.658 | 0.101 | 0.060 | 0.137 | 1.0 |
| Avenue | reference threshold | 0.800 | 0.542 | 0.208 | 0.278 | 27.7 |
| Avenue | within-video z | 0.791 | 0.415 | 0.027 | 0.267 | 9.0 |

Smaller reference sets are noisier: on Ped2 the threshold ranges from 1.36 to 4.77 across seeds. On Avenue the
false-alarm count ranges from 1 to 36 across all sizes and seeds.

Ped2 event F1 has the same caveat as before: 82 % of its test frames are anomalous, and flag-every-frame scores 0.917.

## Why it is not adopted

1. **Ped2: much better, and it fixes the structural failure.** Frame F1 rises from about 0.10 to 0.65, and AUC from
   0.66 to 0.78. The within-video rule cannot work when most frames are anomalous; a reference can.
2. **Avenue: no gain.** Frame F1 and event F1 are about the same as the within-video rule. False-positive frames rise
   from 3 % to 21 %, and false-alarm events from 9 to 28.
3. **The cause is a within-scene shift, measured in `shift_diagnostic.txt`.** At the threshold, 1 % of calibration
   clips are flagged, as designed. Yet 36 % of Ped2 test normal frames and 15 % of Avenue test normal frames are
   flagged. Test normal frames score higher than the calibration clips (median 1.44 against 1.15 on Ped2; 1.03
   against 0.74 on Avenue). Three calibration clips are too few to represent a scene's normal variation.
4. **Instability.** Threshold and results depend strongly on which clips were chosen.

The decision rule in the task was that the alternative must be demonstrably more reliable on both datasets before it
replaces the current logic. It is not, so the current logic stays as the default and as the fallback.

## Proposed next step (not implemented)

- **Reference set size:** require at least 8 normal clips per scene, covering the scene's normal variation (lighting,
  crowd density), and calibrate on at least 4 held-out clips, not 3.
- **Hybrid rule for false alarms:** flag a segment only when the reference threshold and the within-video z-score
  both agree. This targets the Avenue false-alarm problem while keeping the Ped2 gain.
- **Test bed:** ShanghaiTech has 13 scenes. A per-scene reference test there, with leave-one-scene-out for the
  reference clips, is the right way to show the approach generalises, which two datasets with one scene each cannot.
- **Acceptance criteria, set before running:** on each dataset, frame F1 and event F1 must not fall below the
  within-video rule, false-alarm events must not rise by more than an agreed margin, and the threshold must vary by
  less than a stated amount across seeds.
- **Changes to the app** only after that test passes, behind a configuration switch, keeping the current rule as the
  default and fallback.
