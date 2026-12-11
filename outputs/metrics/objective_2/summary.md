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
