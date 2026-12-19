"""Pure-Python helpers for the firearm experiment: boxes, matching and metrics.

No network, no torch. Used by the Colab pipeline and by tests/test_firearm_metrics.py.
Boxes are (xmin, ymin, xmax, ymax) in pixels unless stated otherwise.
"""
from __future__ import annotations

import csv
from collections import Counter


def normalised_to_pixels(box: tuple[float, float, float, float], width: int, height: int):
    """Open Images boxes are (xmin, xmax, ymin, ymax) in [0, 1]. Return (x0, y0, x1, y1) in pixels."""
    xmin, xmax, ymin, ymax = box
    return (xmin * width, ymin * height, xmax * width, ymax * height)


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter)


def match(predictions, truths, iou_thr: float = 0.5) -> dict:
    """Greedy one-to-one matching, highest score first.

    predictions: list of (score, box). truths: list of box.
    Returns tp, fp (unmatched predictions), fn (unmatched truths).
    """
    unmatched = list(range(len(truths)))
    tp = fp = 0
    for score, box in sorted(predictions, key=lambda p: -p[0]):
        best, best_j = 0.0, None
        for j in unmatched:
            v = iou(box, truths[j])
            if v > best:
                best, best_j = v, j
        if best_j is not None and best >= iou_thr:
            tp += 1
            unmatched.remove(best_j)
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(unmatched)}


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if tp + fp + fn else None)
    return {"precision": precision, "recall": recall, "f1": f1}


def sweep(image_results: list[tuple[list[tuple[float, tuple]], list[tuple]]], thresholds) -> list[dict]:
    """image_results: per image (predictions, truths). Returns box-level P/R/F1 for each score threshold."""
    rows = []
    for t in thresholds:
        tot = Counter()
        for preds, truths in image_results:
            kept = [(s, b) for s, b in preds if s >= t]
            tot.update(match(kept, truths))
        rows.append({"threshold": round(float(t), 3), **tot, **prf(tot["tp"], tot["fp"], tot["fn"])})
    return rows


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
