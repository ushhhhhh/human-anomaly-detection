# Experiment 1 - Frame-level vs event-level evaluation

`python main.py objective1` (dataset: `objective_1.dataset`, default `ucsd_ped2`)

Compares, on the same baseline scores:
* raw vs temporally smoothed scores (each with its own threshold from normal validation videos)
* frame-level AUC / P / R / F1 vs event-level P / R / F1 at tIoU >= `event_evaluation.tiou_threshold`
* event metrics at several tIoU thresholds

Results: `outputs/metrics/objective_1/` (CSV + summary.md) and `outputs/graphs/objective_1/`.
Code: `src/evaluation/event_detection.py`, `src/evaluation/event_metrics.py`, `src/models/anomaly_scorer.py`.
