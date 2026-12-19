# Evaluation protocol

This describes how the research results in `outputs/` are produced and how to read them. The code is in
`src/evaluation/` and `src/data/`; the objectives are in `experiments/objective_*/`.

## Data and splits

- **UCSD Ped2:** 16 training videos (normal only) and 12 test videos. The test set has 2010 frames, of which 1648 are
  anomalous (82.0 %). The frame ranges in `UCSDped2.m` agree with the per-frame pixel masks (`TestXXX_gt/*.bmp`) on
  every frame of every test video (`tests/test_ucsd_ped2_ground_truth.py`).
- **Validation:** whole normal training videos are held out (`model.val_fraction` = 0.2 of the training videos).
  Frames of one video never appear in both fit and validation sets.
- **Test:** the test videos and their labels are used only to report results.
- **Pixel-level evaluation:** not applicable. The model produces one score per frame and has no spatial map, so the
  pixel masks cannot be matched to model output.

## Threshold selection

- Scores are smoothed (Gaussian, window 15 frames).
- The threshold is the 99th percentile of the smoothed **normal validation** scores (`postprocessing.threshold_percentile`).
  No test label is used to choose it.
- Sensitivity sweeps over thresholds read the test labels. They are descriptive only and are labelled as such in
  `outputs/RESULTS.md`. They never set a threshold.

## Metrics

Frame level (all test frames pooled):

- **frame AUC**: headline AUC, on the smoothed scores passed to `evaluate_scores`.
- **frame AUC, per-video normalised**: each video is min-max normalised with its own statistics before pooling. This is
  a literature-style comparison figure. It uses test-video statistics, so it cannot be computed for a new video at
  deployment.
- precision, recall, F1, false-positive rate and accuracy at the threshold.

Event level: a predicted event is a true positive when its temporal IoU with a ground-truth event is at least the
threshold (reported at 0.1, 0.25, 0.5 and 0.75; 0.5 is the headline). Also reported: false alarms (predicted events with
no overlap), event precision, recall and F1.

## Constant-predictor baselines

Every evaluation also reports two predictors that use no model:

- **flag every frame** and **flag no frame**, on the same frames.

On Ped2 the flag-every-frame predictor scores frame F1 0.901 and event F1 0.917 at tIoU 0.5. This is because 82 % of
test frames are anomalous and each video has one long ground-truth event. Trained models score lower on both, so the
event and frame F1 figures on Ped2 must be read against this row. AUC is not affected by this and is the better
headline for Ped2.

## Reproducing the numbers

    python experiments/protocol_check/run_protocol_check.py

This loads the saved Ped2 checkpoints (read only), applies the rule above and writes a new folder
`outputs/protocol_check_<date>/` with `protocol_check.md` and `protocol_check.json`. It does not train and does not
write to any existing output. Its numbers match `outputs/RESULTS.md` for the three Ped2 feature sets.

## Known limits

- Ped2 is mostly anomalous, so event and frame F1 favour long predictions (see above).
- The application's within-video anomaly rule (`app/anomaly.py`) assumes most of a video is normal. Its Ped2 results
  are weak for this reason (`experiments/app_anomaly/results/README.md`).
- The application's default event rules were compared on the same labelled Avenue videos used for the comparison, so
  those Avenue figures are not a clean held-out result (see the caveat in that README).
- Label files and video frame counts must agree to within `LABEL_FRAME_TOLERANCE` (2 frames). Larger differences raise
  an error instead of being padded or trimmed (`src/data/dataset_loader.py`).
