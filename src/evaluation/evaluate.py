"""One evaluation routine shared by all three objectives, so that every number
in every table is computed the same way.

Given raw per-frame scores of test videos, a smoothing choice and a threshold
(already calibrated on normal validation data), it returns
  frame-level : AUC, precision, recall, F1, FPR, false-positive frames
  event-level : TP, FP, FN, false alarms (no GT overlap), precision, recall, F1 at tIoU
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.data.annotations import labels_to_intervals
from src.evaluation.event_detection import detect_events
from src.evaluation.event_metrics import evaluate_events
from src.evaluation.frame_metrics import frame_auc, frame_metrics_at_threshold
from src.models.anomaly_scorer import VideoScores, process


@dataclass
class EvalResult:
    metrics: dict
    event_rows: list[dict]
    processed: dict[str, np.ndarray] = field(default_factory=dict)   # video -> scores used
    pred_events: dict[str, list] = field(default_factory=dict)
    gt_events: dict[str, list] = field(default_factory=dict)


def evaluate_scores(results: list[VideoScores], cfg: dict, threshold: float,
                    smoothing: str | None = None, tiou_threshold: float | None = None) -> EvalResult:
    post = cfg["postprocessing"]
    tiou_thr = cfg["event_evaluation"]["tiou_threshold"] if tiou_threshold is None else tiou_threshold
    labelled = [r for r in results if r.labels is not None]
    if not labelled:
        raise ValueError("No test videos with frame-level labels - frame/event metrics are undefined "
                         "(video-level labels only).")
    processed = {r.video_id: process(r.raw, post, smoothing) for r in labelled}
    scores = [processed[r.video_id] for r in labelled]
    labels = [r.labels for r in labelled]

    fm = frame_metrics_at_threshold(scores, labels, threshold)
    pred_events = {r.video_id: detect_events(processed[r.video_id], threshold,
                                             post["min_event_length"], post["merge_gap"])
                   for r in labelled}
    gt_events = {r.video_id: labels_to_intervals(r.labels) for r in labelled}
    em, rows = evaluate_events([(v, pred_events[v], gt_events[v]) for v in pred_events], tiou_thr)

    metrics = {
        "smoothing": smoothing if smoothing is not None else post["smoothing"],
        "threshold": threshold,
        "n_videos": len(labelled), "n_frames": int(sum(len(l) for l in labels)),
        "n_anomalous_frames": int(sum(int(l.sum()) for l in labels)),
        "frame_auc": frame_auc(scores, labels),
        "frame_precision": fm["precision"], "frame_recall": fm["recall"], "frame_f1": fm["f1"],
        "frame_fpr": fm["fpr"], "false_positive_frames": fm["fp"],
        **em,   # includes false_alarms = predicted events with no GT overlap
    }
    return EvalResult(metrics, rows, processed, pred_events, gt_events)
