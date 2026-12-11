# Experiment 3 - Cross-scene generalisation and false-alarm reduction

`python main.py objective3` (`objective_3.source` -> `objective_3.target`, default `ucsd_ped2` -> `avenue`)

1. Train on the source scene only and calibrate the threshold on source normal validation videos.
2. Evaluate on the source test set (original scene).
3. Evaluate on the target test set with no retraining ("before").
4. Re-calibrate the threshold on `target_val_videos` NORMAL videos from the target's
   training split ("after"). Target test videos and labels are never used for tuning.
5. Report FPR, false alarms, P/R/F1, AUC and the threshold trade-off curve, plus the
   explanation of the generalisation gap based on the measured numbers.

Results: `outputs/metrics/objective_3/` and `outputs/graphs/objective_3/`.
Code: `src/evaluation/cross_scene.py`.
