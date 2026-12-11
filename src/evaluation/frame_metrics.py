"""Frame-level evaluation (the conventional protocol for these datasets).

AUC is computed on all test frames of all videos pooled together ("micro"
AUC) on the raw scores, without per-video min-max normalisation (that common
trick uses the statistics of each test video and is not available online).
Threshold-dependent metrics treat every frame independently.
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


def binary_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    p, r = _safe(tp, tp + fp), _safe(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
            "f1": _safe(2 * p * r, p + r), "fpr": _safe(fp, fp + tn)}


def frame_metrics_at_threshold(scores: list[np.ndarray], labels: list[np.ndarray | None],
                               threshold: float) -> dict:
    s, y = pooled(scores, labels)
    return binary_metrics(s >= threshold, y)
