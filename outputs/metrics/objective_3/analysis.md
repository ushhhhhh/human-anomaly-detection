# Objective 3 - Analysis: UCSD Ped2 -> CUHK Avenue (real data)

All numbers come from the CSV/JSON files in this folder, from the run on 2026-12-11 with
`configs/config.yaml`. They are real results on the official UCSD Ped2 and CUHK Avenue
releases, not the synthetic smoke test.

## Protocol and integrity

- **Model:** the Ped2 checkpoints from Objective 2 (scaler, PCA and k-NN memory bank fitted on 13
  normal Ped2 training clips) are applied to Avenue unchanged. Nothing is refitted on Avenue. The
  checkpoint MD5 is identical before and after the run (`model_integrity` in
  `experiment_config.json`), and the Ped2 rows reproduce Objective 2 exactly for both feature sets.
- **Feature compatibility:** every frame is resized to 224x224 for ResNet-18 and to 128x128
  grayscale for frame differencing, so Avenue (640x360, colour, 25 fps) and Ped2 (240x360,
  grayscale, 10 fps) give the same 512-d / 20-d features. No architectural change was needed.
- **Thresholds:**
  - *Original* = 99th percentile of smoothed scores on 3 held-out normal Ped2 training clips.
  - *Recalibrated* = the same percentile on 4 Avenue **training** videos (06, 07, 08, 10; 4,850
    frames; normal by protocol), chosen by the fixed seed.
  - Avenue test labels are used only to compute metrics. `threshold_tradeoff.csv` evaluates
    other percentiles on the test set for description only; it was produced after the thresholds
    were fixed and was not used to pick one.
- **What can be measured on Avenue:**
  - 21 test videos, 15,324 frames, 3,712 anomalous (24.2%), 74 anomalous segments.
  - The 11,612 normal test frames make frame FPR and false-positive frame counts measurable.
  - No test video is entirely normal, so video-level false alarms cannot be measured.

## Results on Avenue (event metrics at tIoU >= 0.5)

| feature set | threshold | frame AUC | P | R | F1 | FPR | FP frames | event TP/FP/FN | event F1 |
|---|---|---|---|---|---|---|---|---|---|
| appearance + motion | original 1.578 | 0.845 | 0.242 | 1.000 | 0.390 | 1.000 | 11,612 | 5 / 16 / 69 | 0.105 |
| appearance + motion | recalibrated 49.33 | 0.845 | 0.988 | 0.090 | 0.165 | 0.0003 | 4 | 2 / 14 / 72 | 0.044 |
| appearance only | original 1.197 | 0.659 | 0.242 | 1.000 | 0.390 | 1.000 | 11,612 | 5 / 16 / 69 | 0.105 |
| appearance only | recalibrated 4.717 | 0.659 | 0.849 | 0.041 | 0.078 | 0.0023 | 27 | 1 / 10 / 73 | 0.024 |

On the source scene (Ped2), the same models score frame AUC 0.797 (appearance + motion) and
0.776 (appearance only).

## How well does the Ped2 model generalise?

**Appearance only: clear drop.** Frame AUC falls from 0.776 to 0.659 (-0.117). The ranking still
beats chance, but the ImageNet-feature memory of Ped2's walkway does not describe Avenue's
normality well.

**Appearance + motion: higher AUC on Avenue (0.845 vs 0.797), but this is not evidence of
successful generalisation.** The feature-scale diagnostic (`appearance_motion/feature_block_scale.csv`)
shows why:

- After the Ped2 scaler, the median appearance-block norm is 0.88 for Ped2 normal frames and
  about 4.0 for every Avenue frame, normal or not. All of Avenue is "unfamiliar" in appearance by
  a similar amount, so appearance adds little to the ranking within Avenue.
- Typical raw motion is about the same in both scenes (median mean |frame difference| 0.0016).
  But Ped2's motion features have very small variance, so strong motion in Avenue becomes extreme
  z-scores. The 99th percentile of the motion-block norm is 2.1 on Ped2 normal frames, 51.6 on
  Avenue calibration frames and 80.5 on Avenue test frames.
- The combined score on Avenue therefore behaves mostly like **"how much motion is there,
  relative to Ped2"**. Many Avenue anomalies (running, throwing objects, abrupt movement) involve
  strong motion, so this cue ranks them well, giving the high AUC. It is a property of Avenue's
  anomaly types meeting a crude motion-magnitude signal, not a sign that the learned Ped2
  normality model transfers. It would fail for anomalies with little motion, such as loitering or
  an object being left behind.

## Why the scene change hurts

- **Background, viewpoint and scale:** Ped2 is a high, oblique view of a walkway with small
  pedestrians; Avenue is a lower, closer view with large people and building facades. Global CNN
  features encode the whole frame, so every Avenue frame is far from all Ped2 memory frames
  (appearance norm x4.5).
- **Colour and lighting:** Ped2 is grayscale (read as 3 identical channels); Avenue is colour with
  different illumination. ImageNet features respond strongly to colour statistics.
- **Frame rate and motion statistics:** Avenue runs at 25 fps and Ped2 at 10 fps, so the
  difference between consecutive frames covers a different time step. Combined with different
  person sizes, the Ped2 motion scaler is mis-calibrated for Avenue: typical frames look similar,
  but the tails explode. Avenue test video 02 also contains camera shake (frames 1051-1100,
  according to the dataset page), which frame differencing reads as motion.
- **Different anomaly definitions:** Ped2 anomalies are mainly non-pedestrian vehicles (bikes,
  carts, skaters); Avenue anomalies are unusual actions, wrong directions and thrown objects.

## Does threshold recalibration reduce false alarms?

**Before recalibration the detector is unusable.** The Ped2 threshold is below the score of
essentially every Avenue frame (see `score_distributions.png`), so it flags 100% of frames: all
11,612 normal frames are false positives (FPR 1.000). Its frame precision of 0.242 equals the
anomaly base rate, which is the same as flagging everything. The "0 false-alarm events" in this row
is misleading: each video becomes one long predicted event that overlaps some ground truth, so no
event counts as a pure false alarm. The false-positive frame count is the meaningful number here.

**After recalibration, false alarms almost disappear.** The FPR falls to 0.0003 (4 false-positive
frames) with appearance + motion, and to 0.0023 (27 frames) with appearance only. Frame precision
rises to 0.988 and 0.849.

## Does it cost recall?

**Yes, severely.** Frame recall falls from 1.000 to 0.090 (appearance + motion) and to 0.041
(appearance only). Event recall at tIoU 0.5 falls from 5 of 74 segments to 2 and to 1. Frame F1
drops from 0.390 to 0.165 and 0.078. The 99th-percentile threshold over-corrects: it trades
"everything is an alarm" for "almost nothing is detected".

The reason is the unstable tail of the calibration scores. For appearance + motion, the threshold
is 14.2 at the 97.5th percentile of the 4 calibration videos, 49.3 at the 99th and 97.7 at the
99.5th. The 99th percentile is set by about 48 extreme frames out of 4,850. The Avenue page notes
that "a few outliers are included in training data", and those frames can push the tail up.

The descriptive trade-off table shows how sensitive this is. These rows use test labels and were
not used to choose anything. For appearance + motion, a 90th / 95th / 97.5th percentile
calibration would give test FPR 0.193 / 0.109 / 0.063 at frame recall 0.712 / 0.581 / 0.456.
Recalibration moves the operating point to a sensible region, but the exact percentile matters a
great deal, and picking it from these test rows would be leakage.

## Conclusions

1. The UCSD Ped2 model **does not generalise in a usable way** to Avenue without adaptation. With
   the original threshold it flags every frame.
2. Appearance-only ranking drops clearly (AUC 0.776 -> 0.659). The higher AUC of appearance +
   motion on Avenue (0.845) comes from Ped2-scaled motion magnitude acting as a generic "strong
   motion" detector, not from transferred normality.
3. Recalibrating the threshold on a few normal target videos, with no labels and no retraining,
   **does remove almost all false alarms** (FPR 1.000 -> 0.0003 / 0.0023). At the 99th percentile
   it **gives up most of the recall**. False-alarm reduction and anomaly recall are in direct
   tension here.

## Limitations

- One source -> target pair, one seed, one choice of 4 calibration videos; no confidence
  intervals. The calibration tail, and therefore the threshold, depends on which training videos
  are drawn.
- The calibration videos are "normal by protocol", but the dataset authors state that Avenue
  training data contains a few outliers.
- No Avenue test video is fully normal, so false alarms per normal video cannot be reported.
- Avenue ground truth is fragmented (74 segments, many only 2-6 frames long). With a minimum event
  length of 5 frames and tIoU >= 0.5, event metrics are strict and small, and one segment changes
  event recall by 0.014.
- Frame-level ROC-AUC is pooled over all test frames (not averaged per video). Published Avenue
  numbers are not directly comparable unless they use the same convention.
- Recalibration only shifts the threshold. It cannot repair the ranking (AUC); that would need
  target-normal adaptation of the scaler/PCA/memory, which this objective deliberately excludes.
