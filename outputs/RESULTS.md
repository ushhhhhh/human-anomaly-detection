# Experimental results

Generated from `configs\config.yaml`. Every number below was produced by the code in this repository; objectives whose datasets are missing are marked PENDING.

<!-- status: completed at 2026-12-11T16:55:50 -->

## Objective 1 - Event-level evaluation (ucsd_ped2, appearance features)

- Test videos with frame labels: 12 (2010 frames, 1648 anomalous)
- Ground-truth events: 12
- Threshold: 99.0th percentile of normal-validation scores (3 held-out normal training videos); min event length 5, merge gap 10
- Matching: one-to-one greedy, TP if tIoU >= 0.5

### Frame-level vs event-level

| variant | frame_auc | frame_precision | frame_recall | frame_f1 | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 | false_alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw scores | 0.753 | 0.983 | 0.213 | 0.350 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 | 0 |
| smoothed (gaussian, w=15) | 0.776 | 1.000 | 0.251 | 0.402 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 | 0 |

### Event metrics by tIoU threshold

| variant | tiou_threshold | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|
| raw scores | 0.100 | 6 | 3 | 6 | 0.667 | 0.500 | 0.571 |
| raw scores | 0.250 | 5 | 4 | 7 | 0.556 | 0.417 | 0.476 |
| raw scores | 0.500 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 |
| raw scores | 0.750 | 1 | 8 | 11 | 0.111 | 0.083 | 0.095 |
| smoothed (gaussian, w=15) | 0.100 | 6 | 4 | 6 | 0.600 | 0.500 | 0.545 |
| smoothed (gaussian, w=15) | 0.250 | 4 | 6 | 8 | 0.400 | 0.333 | 0.364 |
| smoothed (gaussian, w=15) | 0.500 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |
| smoothed (gaussian, w=15) | 0.750 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |

Figures: [event_f1_by_tiou.png](graphs/objective_1/event_f1_by_tiou.png), [event_timelines.png](graphs/objective_1/event_timelines.png), [event_timelines_raw.png](graphs/objective_1/event_timelines_raw.png), [frame_vs_event_metrics.png](graphs/objective_1/frame_vs_event_metrics.png), [raw_vs_smoothed.png](graphs/objective_1/raw_vs_smoothed.png), [roc_frame_level.png](graphs/objective_1/roc_frame_level.png), [scores_Test001.png](graphs/objective_1/scores_Test001.png), [scores_Test002.png](graphs/objective_1/scores_Test002.png), [scores_Test003.png](graphs/objective_1/scores_Test003.png), [scores_Test004.png](graphs/objective_1/scores_Test004.png), [threshold_sensitivity.png](graphs/objective_1/threshold_sensitivity.png)

<!-- status: completed at 2026-12-11T17:03:39 -->

## Objective 2 - Motion feature addition (ucsd_ped2)

- Appearance: ResNet-18 (ImageNet) 512-d -> StandardScaler -> PCA(64)
- Motion: frame differencing on 128x128 blurred grayscale, 4x4 grid energy + 4 global statistics = 20-d, standardised on normal training frames
- Fusion: concatenation, each block scaled to unit training variance, motion weight 1.0; same k-NN scorer, smoothing and threshold protocol

- Split (identical for all three feature sets: True): fit on 13 normal training clips ['Train001', 'Train002', 'Train003', 'Train004', 'Train005', 'Train007', 'Train009', 'Train011', 'Train012', 'Train013', 'Train014', 'Train015', 'Train016']; threshold from 3 held-out normal training clips ['Train006', 'Train008', 'Train010']; evaluated on 12 test clips
- Threshold: 99.0th percentile of smoothed normal-validation scores (gaussian, w=15), calibrated separately per feature set because score scales differ; no test labels are used
- Events: min length 5, merge gap 10; one-to-one greedy matching, TP if tIoU >= 0.5

### Comparison (event metrics at tIoU >= 0.5)

| feature_set | feature_dim | threshold | frame_auc | frame_precision | frame_recall | frame_f1 | frame_fpr | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| appearance only | 64 | 1.197 | 0.776 | 1.000 | 0.251 | 0.402 | 0.000 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |
| appearance + motion | 84 | 1.578 | 0.797 | 0.954 | 0.601 | 0.737 | 0.133 | 7 | 8 | 5 | 0.467 | 0.583 | 0.519 |
| motion only (ablation) | 20 | 0.779 | 0.751 | 0.885 | 0.735 | 0.803 | 0.434 | 9 | 9 | 3 | 0.500 | 0.750 | 0.600 |

### Event F1 by tIoU threshold

| feature_set | event_f1_tiou_0.1 | event_f1_tiou_0.25 | event_f1_tiou_0.5 | event_f1_tiou_0.75 |
|---|---|---|---|---|
| appearance only | 0.545 | 0.364 | 0.091 | 0.091 |
| appearance + motion | 0.667 | 0.593 | 0.519 | 0.444 |
| motion only (ablation) | 0.733 | 0.667 | 0.600 | 0.400 |

### Against the Objective 1 baseline

The appearance-only run reproduces the Objective 1 smoothed baseline exactly (same checkpoint, threshold and evaluation).

| run | frame_auc | frame_f1 | event_f1 | delta_frame_auc_vs_obj1 | delta_frame_f1_vs_obj1 | delta_event_f1_vs_obj1 |
|---|---|---|---|---|---|---|
| Objective 1 baseline (smoothed (gaussian, w=15)) | 0.776 | 0.402 | 0.091 | 0.000 | 0.000 | 0.000 |
| Objective 2: appearance only | 0.776 | 0.402 | 0.091 | 0.000 | -0.000 | 0.000 |
| Objective 2: appearance + motion | 0.797 | 0.737 | 0.519 | 0.021 | 0.336 | 0.428 |
| Objective 2: motion only (ablation) | 0.751 | 0.803 | 0.600 | -0.025 | 0.401 | 0.509 |

### Reference: flag every frame as anomalous (no model)

82.0% of the labelled test frames are anomalous, so precision/recall/F1 reward detectors that flag many frames. Frame AUC is the only threshold-free metric here; read F1 gains together with frame_fpr.

| tiou_threshold | frame_f1 | frame_fpr | event_tp | event_fp | event_fn | event_f1 |
|---|---|---|---|---|---|---|
| 0.100 | 0.901 | 1.000 | 12 | 0 | 0 | 1.000 |
| 0.250 | 0.901 | 1.000 | 12 | 0 | 0 | 1.000 |
| 0.500 | 0.901 | 1.000 | 11 | 1 | 1 | 0.917 |
| 0.750 | 0.901 | 1.000 | 9 | 3 | 3 | 0.750 |

### Most discriminative motion dimensions (Cohen's d, test frames)

Descriptive only: computed with test labels AFTER evaluation and not used for any model, feature or threshold choice.

| feature | mean_normal | mean_abnormal | cohens_d |
|---|---|---|---|
| std | 0.006 | 0.008 | 1.183 |
| max_cell | 0.009 | 0.011 | 1.046 |
| mean | 0.002 | 0.003 | 0.874 |
| moving_fraction | 0.000 | 0.001 | 0.844 |
| cell_2_3 | 0.006 | 0.008 | 0.839 |
| cell_1_1 | 0.001 | 0.001 | -0.703 |

Detailed analysis: [metrics/objective_2/analysis.md](metrics/objective_2/analysis.md)

Figures: [appearance_vs_motion_metrics.png](graphs/objective_2/appearance_vs_motion_metrics.png), [event_f1_by_tiou.png](graphs/objective_2/event_f1_by_tiou.png), [motion_energy_Test001.png](graphs/objective_2/motion_energy_Test001.png), [motion_feature_examples.png](graphs/objective_2/motion_feature_examples.png), [roc_feature_sets.png](graphs/objective_2/roc_feature_sets.png), [scores_compare_Test001.png](graphs/objective_2/scores_compare_Test001.png), [scores_compare_Test002.png](graphs/objective_2/scores_compare_Test002.png), [scores_compare_Test003.png](graphs/objective_2/scores_compare_Test003.png)

<!-- status: completed at 2026-12-11T18:47:18 -->

## Objective 3 - Cross-scene generalisation (ucsd_ped2 -> avenue)

- Model trained on **ucsd_ped2** normal training videos only and applied to **avenue** without retraining: the ucsd_ped2 scaler, PCA and k-NN memory bank are reused unchanged (checkpoint hashes identical before and after the run).
- Feature sets: appearance + motion, appearance only (primary: appearance + motion).
- Original threshold: 99.0th percentile of ucsd_ped2 normal-validation scores. Recalibrated threshold (false-alarm reduction): same percentile of scores on 4 avenue *training* videos (06, 07, 08, 10), normal by protocol. avenue test labels are not used to choose any threshold.
- Events: min length 5, merge gap 10; one-to-one greedy matching, TP if tIoU >= 0.5.
- Source-scene rows reproduce Objective 2: appearance + motion: matches Objective 2, appearance only: matches Objective 2.

### appearance + motion

| setting | threshold_from | threshold | frame_auc | frame_precision | frame_recall | frame_f1 | frame_fpr | false_positive_frames | false_alarms | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original scene | ucsd_ped2 normal val | 1.578 | 0.797 | 0.954 | 0.601 | 0.737 | 0.133 | 48 | 2 | 7 | 8 | 5 | 0.467 | 0.583 | 0.519 |
| unseen scene - before | ucsd_ped2 normal val | 1.578 | 0.845 | 0.242 | 1.000 | 0.390 | 1.000 | 11612 | 0 | 5 | 16 | 69 | 0.238 | 0.068 | 0.105 |
| unseen scene - after threshold tuning | avenue normal train videos | 49.332 | 0.845 | 0.988 | 0.090 | 0.165 | 0.000 | 4 | 0 | 2 | 14 | 72 | 0.125 | 0.027 | 0.044 |

**Original vs recalibrated threshold on avenue**

| threshold_variant | threshold | frame_precision | frame_recall | frame_f1 | frame_fpr | false_positive_frames | false_alarms | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original (source threshold) | 1.578 | 0.242 | 1.000 | 0.390 | 1.000 | 11612 | 0 | 5 | 16 | 69 | 0.238 | 0.068 | 0.105 |
| recalibrated (target normal train videos) | 49.332 | 0.988 | 0.090 | 0.165 | 0.000 | 4 | 0 | 2 | 14 | 72 | 0.125 | 0.027 | 0.044 |
| change (recalibrated - original) | 47.755 | 0.746 | -0.910 | -0.225 | -1.000 | -11608 | 0 | -3 | -2 | 3 | -0.113 | -0.041 | -0.061 |

**Interpretation (generated from the measured numbers)**

* Normal **avenue** frames receive a median anomaly score of 4.753 versus 1.118 for normal **ucsd_ped2** validation frames (x4.25). The k-NN score measures distance to the *source* memory bank, so an unfamiliar background, viewpoint, person scale and lighting raise the score of every target frame, including normal ones.
* **Original ucsd_ped2 threshold on avenue:** 100.0% of normal avenue test frames are flagged (frame FPR 1.000, 11612 false-positive frames; on ucsd_ped2 itself the FPR was 0.133). The count of 0 false-alarm *events* is misleading here: almost every frame is above the threshold, so each video becomes one long predicted event that overlaps some ground truth and is never counted as a pure false alarm. The frame FPR and the number of false-positive frames are the meaningful measures.
* **Ranking (frame AUC, threshold-free):** 0.797 on ucsd_ped2 vs 0.845 on avenue (+0.048). The avenue AUC is not lower than on ucsd_ped2, but this alone does **not** show cross-scene generalisation: after the ucsd_ped2 scaler, the 99th-percentile motion-feature norm is 80.5 on avenue test frames vs 2.1 on ucsd_ped2 normal frames (x39), so motion values far outside the ucsd_ped2 training range dominate the score. The ranking then mostly reflects how much motion a frame contains, which happens to suit avenue's anomalies; it is not evidence that the ucsd_ped2 normality model transfers.
* **Recalibrated threshold (normal avenue training videos, no labels):** frame FPR 1.0000 -> 0.0003 (11612 -> 4 false-positive frames), frame precision 0.242 -> 0.988, frame recall 1.00 -> 0.09, event recall 0.068 -> 0.027, frame F1 0.390 -> 0.165. False alarms are almost removed, but at the cost of a **severe recall loss**: 91.0% of anomalous frames are now missed. Reducing false alarms and detecting anomalies are in direct conflict at this operating point.
* **Overall:** reliable cross-scene generalisation is **not** demonstrated. The original threshold flags nearly every frame, and the recalibrated threshold misses most anomalies. The ucsd_ped2 model is not usable on avenue without adaptation.

**Threshold trade-off by calibration percentile** (descriptive: computed with avenue test labels AFTER the thresholds were fixed; not used for any choice)

| calibrated_on | percentile | threshold | frame_fpr | frame_recall | frame_precision | frame_f1 | false_alarms | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|
| ucsd_ped2 val (before) | 90.000 | 1.344 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 90.000 | 6.984 | 0.193 | 0.712 | 0.541 | 0.615 | 45 | 0.338 | 0.272 |
| ucsd_ped2 val (before) | 95.000 | 1.426 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 95.000 | 9.543 | 0.109 | 0.581 | 0.630 | 0.604 | 28 | 0.324 | 0.318 |
| ucsd_ped2 val (before) | 97.500 | 1.491 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 97.500 | 14.200 | 0.063 | 0.456 | 0.700 | 0.553 | 18 | 0.365 | 0.406 |
| ucsd_ped2 val (before) | 99.000 | 1.578 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.000 | 49.332 | 0.000 | 0.090 | 0.988 | 0.165 | 0 | 0.027 | 0.044 |
| ucsd_ped2 val (before) | 99.500 | 1.604 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.500 | 97.713 | 0.000 | 0.031 | 0.983 | 0.061 | 0 | 0.000 | 0.000 |
| ucsd_ped2 val (before) | 99.900 | 1.617 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.900 | 135.863 | 0.000 | 0.024 | 1.000 | 0.047 | 0 | 0.000 | 0.000 |

### appearance only

| setting | threshold_from | threshold | frame_auc | frame_precision | frame_recall | frame_f1 | frame_fpr | false_positive_frames | false_alarms | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original scene | ucsd_ped2 normal val | 1.197 | 0.776 | 1.000 | 0.251 | 0.402 | 0.000 | 0 | 0 | 1 | 9 | 11 | 0.100 | 0.083 | 0.091 |
| unseen scene - before | ucsd_ped2 normal val | 1.197 | 0.659 | 0.242 | 1.000 | 0.390 | 1.000 | 11612 | 0 | 5 | 16 | 69 | 0.238 | 0.068 | 0.105 |
| unseen scene - after threshold tuning | avenue normal train videos | 4.717 | 0.659 | 0.849 | 0.041 | 0.078 | 0.002 | 27 | 1 | 1 | 10 | 73 | 0.091 | 0.014 | 0.024 |

**Original vs recalibrated threshold on avenue**

| threshold_variant | threshold | frame_precision | frame_recall | frame_f1 | frame_fpr | false_positive_frames | false_alarms | event_tp | event_fp | event_fn | event_precision | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original (source threshold) | 1.197 | 0.242 | 1.000 | 0.390 | 1.000 | 11612 | 0 | 5 | 16 | 69 | 0.238 | 0.068 | 0.105 |
| recalibrated (target normal train videos) | 4.717 | 0.849 | 0.041 | 0.078 | 0.002 | 27 | 1 | 1 | 10 | 73 | 0.091 | 0.014 | 0.024 |
| change (recalibrated - original) | 3.520 | 0.607 | -0.959 | -0.312 | -0.998 | -11585 | 1 | -4 | -6 | 4 | -0.147 | -0.054 | -0.082 |

**Interpretation (generated from the measured numbers)**

* Normal **avenue** frames receive a median anomaly score of 3.528 versus 0.867 for normal **ucsd_ped2** validation frames (x4.07). The k-NN score measures distance to the *source* memory bank, so an unfamiliar background, viewpoint, person scale and lighting raise the score of every target frame, including normal ones.
* **Original ucsd_ped2 threshold on avenue:** 100.0% of normal avenue test frames are flagged (frame FPR 1.000, 11612 false-positive frames; on ucsd_ped2 itself the FPR was 0.000). The count of 0 false-alarm *events* is misleading here: almost every frame is above the threshold, so each video becomes one long predicted event that overlaps some ground truth and is never counted as a pure false alarm. The frame FPR and the number of false-positive frames are the meaningful measures.
* **Ranking (frame AUC, threshold-free):** 0.776 on ucsd_ped2 vs 0.659 on avenue (-0.117). Ranking ability drops: the ucsd_ped2 features and memory bank do not describe avenue's normality well. Threshold tuning cannot recover this; it would need adaptation on avenue normal data.
* **Recalibrated threshold (normal avenue training videos, no labels):** frame FPR 1.0000 -> 0.0023 (11612 -> 27 false-positive frames), frame precision 0.242 -> 0.849, frame recall 1.00 -> 0.04, event recall 0.068 -> 0.014, frame F1 0.390 -> 0.078. False alarms are almost removed, but at the cost of a **severe recall loss**: 95.9% of anomalous frames are now missed. Reducing false alarms and detecting anomalies are in direct conflict at this operating point.
* **Overall:** reliable cross-scene generalisation is **not** demonstrated. The original threshold flags nearly every frame, and the recalibrated threshold misses most anomalies. The ucsd_ped2 model is not usable on avenue without adaptation.

**Threshold trade-off by calibration percentile** (descriptive: computed with avenue test labels AFTER the thresholds were fixed; not used for any choice)

| calibrated_on | percentile | threshold | frame_fpr | frame_recall | frame_precision | frame_f1 | false_alarms | event_recall | event_f1 |
|---|---|---|---|---|---|---|---|---|---|
| ucsd_ped2 val (before) | 90.000 | 1.034 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 90.000 | 4.002 | 0.079 | 0.235 | 0.488 | 0.317 | 26 | 0.122 | 0.135 |
| ucsd_ped2 val (before) | 95.000 | 1.065 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 95.000 | 4.183 | 0.037 | 0.164 | 0.589 | 0.256 | 14 | 0.027 | 0.035 |
| ucsd_ped2 val (before) | 97.500 | 1.123 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 97.500 | 4.456 | 0.010 | 0.084 | 0.727 | 0.151 | 5 | 0.027 | 0.044 |
| ucsd_ped2 val (before) | 99.000 | 1.197 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.000 | 4.717 | 0.002 | 0.041 | 0.849 | 0.078 | 1 | 0.014 | 0.024 |
| ucsd_ped2 val (before) | 99.500 | 1.212 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.500 | 4.826 | 0.002 | 0.033 | 0.853 | 0.063 | 1 | 0.014 | 0.024 |
| ucsd_ped2 val (before) | 99.900 | 1.220 | 1.000 | 1.000 | 0.242 | 0.390 | 0 | 0.068 | 0.105 |
| avenue normal val (after) | 99.900 | 4.999 | 0.001 | 0.023 | 0.905 | 0.045 | 1 | 0.014 | 0.024 |

Detailed analysis: [metrics/objective_3/analysis.md](metrics/objective_3/analysis.md)

Figures: [appearance/cross_scene_metrics.png](graphs/objective_3/appearance/cross_scene_metrics.png), [appearance/false_alarm_comparison.png](graphs/objective_3/appearance/false_alarm_comparison.png), [appearance/roc_original_vs_unseen.png](graphs/objective_3/appearance/roc_original_vs_unseen.png), [appearance/score_distributions.png](graphs/objective_3/appearance/score_distributions.png), [appearance/threshold_tuning_tradeoff.png](graphs/objective_3/appearance/threshold_tuning_tradeoff.png), [appearance_motion/cross_scene_metrics.png](graphs/objective_3/appearance_motion/cross_scene_metrics.png), [appearance_motion/false_alarm_comparison.png](graphs/objective_3/appearance_motion/false_alarm_comparison.png), [appearance_motion/roc_original_vs_unseen.png](graphs/objective_3/appearance_motion/roc_original_vs_unseen.png), [appearance_motion/score_distributions.png](graphs/objective_3/appearance_motion/score_distributions.png), [appearance_motion/threshold_tuning_tradeoff.png](graphs/objective_3/appearance_motion/threshold_tuning_tradeoff.png), [cross_scene_feature_sets.png](graphs/objective_3/cross_scene_feature_sets.png)
