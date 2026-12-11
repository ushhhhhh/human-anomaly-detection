# Objective 2 - Analysis (UCSD Ped2, real data)

All numbers come from `consolidated_comparison.csv`, `event_metrics_by_tiou.csv` and
`reference_flag_all_frames.csv` in this folder (run on 2026-12-11 with `configs/config.yaml`).
They are real UCSD Ped2 results, not the synthetic smoke test.

## Setup and fairness

- Same split for all three feature sets, checked by the script: fit on 13 normal training clips,
  threshold from 3 held-out normal training clips (Train006, Train008, Train010), evaluated on all
  12 test clips.
- The same k-NN normality model, Gaussian smoothing (w=15), threshold rule (99th percentile of
  normal-validation scores), event rules and tIoU matching are used for every feature set.
- StandardScaler, PCA and the k-NN memory are fitted on the 13 fit clips only. The thresholds use
  the 3 normal validation clips only. Test labels are used only to compute metrics, plus the
  Cohen's d table, which is descriptive and computed after evaluation.
- The only differences are the feature vectors (64-d appearance, 84-d appearance + motion,
  20-d motion). Because the score scales differ, each feature set gets its own threshold
  from the same rule.
- The appearance-only run reproduces Objective 1's smoothed baseline exactly.

## Results (event metrics at tIoU >= 0.5)

| feature set | frame AUC | frame F1 | frame FPR | event TP/FP/FN | event P | event R | event F1 |
|---|---|---|---|---|---|---|---|
| appearance only (= Objective 1) | 0.776 | 0.402 | 0.000 | 1 / 9 / 11 | 0.100 | 0.083 | 0.091 |
| appearance + motion | **0.797** | 0.737 | 0.133 | 7 / 8 / 5 | 0.467 | 0.583 | 0.519 |
| motion only | 0.751 | **0.803** | 0.434 | 9 / 9 / 3 | **0.500** | **0.750** | **0.600** |
| *reference: flag every frame* | - | 0.901 | 1.000 | 11 / 1 / 1 | 0.917 | 0.917 | 0.917 |

Event F1 by tIoU: appearance 0.545 / 0.364 / 0.091 / 0.091; appearance + motion
0.667 / 0.593 / 0.519 / 0.444; motion only 0.733 / 0.667 / 0.600 / 0.400 (tIoU 0.1 / 0.25 / 0.5 / 0.75).

## Interpretation

**Do motion features improve detection?** Only a little, as far as the threshold-free metric
can show. Frame AUC rises from 0.776 to 0.797 (+0.021) when motion is added to appearance. The ROC
curves cross: appearance + motion is better at FPR above about 0.3, and appearance only is
slightly better below about 0.1. This is one fixed split with 12 test clips and no confidence
interval, so a 0.02 AUC difference should not be called a robust improvement.

**Frame-level or event-level?** The large F1 gains (event F1 0.09 -> 0.52 -> 0.60) are mainly a
**threshold effect, not better ranking**. The 99th-percentile threshold lands at very different
operating points: frame FPR is 0.0% for appearance, 13.3% for appearance + motion and 43.4% for
motion only. Motion-only has the lowest AUC but the highest F1 because it flags far more frames.
On Ped2 that is rewarded, because 82% of test frames are anomalous. Flagging every frame, with no
model at all, scores event F1 0.917 and frame F1 0.901, higher than every configuration. On this
test set, F1 alone cannot show that one feature set is better.

**Which configuration is best?** On the only threshold-free metric, appearance + motion (AUC
0.797). It also gives the more balanced operating point: event F1 0.519 at a 13% frame FPR, and the
best event F1 at the strictest tIoU of 0.75 (0.444). Motion only has the best F1 at tIoU <= 0.5, but
it pays for this with a 43% false-positive rate, and its AUC is the lowest.

**Is motion-only useful on its own?** It is a weaker frame ranker (AUC 0.751), but it is not
useless: it is well above chance, and its global statistics (std, max cell, mean, moving fraction)
separate anomalous frames with Cohen's d of about 0.8-1.2. That fits Ped2's anomalies (bicycles,
carts, skaters), which move faster than pedestrians. As a 20-d hand-crafted descriptor it carries
useful but coarse information.

## Limitations

- **Test-set composition:** all 12 Ped2 test clips contain an anomaly (82% of frames), so F1 and
  event metrics are dominated by how many frames a method flags, and false alarms on normal video
  cannot be measured at all. Frame AUC and frame FPR are the more informative numbers here.
- **Single split, small sample:** one seed and one validation split, 12 test clips and 12
  ground-truth events. One event more or less changes event F1 by about 0.04-0.08. No confidence
  intervals were computed.
- **Threshold calibration on 3 normal clips** (450 frames) makes the 99th percentile noisy, and it
  is the main reason the operating points differ so much between feature sets.
- **Simple features:** ImageNet ResNet-18 global features with k-NN are not tuned for surveillance;
  the AUCs (0.75-0.80) are well below published Ped2 results (above 0.9). Frame differencing has no
  direction information and responds to any change in brightness.
- **No hyperparameter tuning** was done (motion weight 1.0, PCA 64, k=5, w=15); tuning on test
  labels would be leakage, and no separate labelled validation set exists for Ped2.
