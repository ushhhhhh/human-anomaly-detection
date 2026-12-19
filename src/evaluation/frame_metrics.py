"""Frame-level evaluation (the conventional protocol for these datasets).

Functions here take the score arrays they are given. evaluate.evaluate_scores passes
the SMOOTHED scores (postprocessing.smoothing), so its frame AUC is on smoothed scores.

Two AUC figures are provided:
  * frame_auc: all test frames of all videos pooled, on the scores as given ("micro" AUC).
    This is the headline figure used throughout outputs/.
  * frame_auc_per_video_normalised: each video's scores min-max normalised with that video's own
    min and max before pooling. This is a figure seen in the literature. It uses test-video
    statistics, so it cannot be computed for a new video at deployment; read it as a comparison only.

Threshold-dependent metrics treat every frame independently. trivial_baselines gives the scores of
the two constant predictors; on a set where most frames are anomalous, flag-all scores well, so model
results must be read against these rows.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def pooled(scores: list[np.ndarray], labels: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(s, l) for s, l in zip(scores, labels) if l is not None]
    if not pairs:
        return np.array([]), np.array([])
    return (np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]).astype(int))


def frame_auc(scores: list[np.ndarray], labels: list[np.ndarray | None]) -> float:
    s, y = pooled(scores, labels)
    if len(np.unique(y)) < 2:
        return float("nan")   # AUC undefined if all frames are one class
    return float(roc_auc_score(y, s))


def frame_roc(scores, labels):
    s, y = pooled(scores, labels)
    if len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr


def _safe(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def frame_auc_per_video_normalised(scores: list[np.ndarray], labels: list[np.ndarray | None]) -> float:
    """Pooled AUC after min-max normalising each video's scores with that video's own min and max.
    A constant video maps to zeros. See the module docstring for why this is a comparison figure only."""
    norm, kept = [], []
    for s, l in zip(scores, labels):
        if l is None:
            continue
        s = np.asarray(s, dtype=np.float64)
        lo, hi = float(s.min()), float(s.max())
        norm.append((s - lo) / (hi - lo) if hi > lo else np.zeros_like(s))
        kept.append(l)
    return frame_auc(norm, kept)


def binary_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    p, r = _safe(tp, tp + fp), _safe(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "f1": _safe(2 * p * r, p + r), "fpr": _safe(fp, fp + tn),
            "accuracy": _safe(tp + tn, tp + tn + fp + fn)}


def frame_metrics_at_threshold(scores: list[np.ndarray], labels: list[np.ndarray | None],
                               threshold: float) -> dict:
    s, y = pooled(scores, labels)
    return binary_metrics(s >= threshold, y)


def trivial_baselines(labels: list[np.ndarray | None]) -> dict:
    """Frame metrics of the two constant predictors on the same labelled frames.
    flag_all: every frame anomalous. flag_none: no frame anomalous. Neither uses any score."""
    parts = [np.asarray(l).astype(int) for l in labels if l is not None]
    if not parts:
        return {}
    y = np.concatenate(parts)
    return {"anomalous_share": float(y.mean()),
            "flag_all": binary_metrics(np.ones(y.size, bool), y),
            "flag_none": binary_metrics(np.zeros(y.size, bool), y)}
