"""Objective 1 - event-level metrics with Temporal Intersection over Union.

tIoU(P, G) = |P ∩ G| / |P ∪ G|  measured in frames (inclusive intervals).

Matching procedure (per video, one-to-one, greedy):
  1. compute tIoU for every (predicted, ground-truth) event pair
  2. sort pairs by tIoU, highest first
  3. accept a pair if tIoU >= tiou_threshold and neither event is used yet
  TP = accepted pairs
  FP = predicted events left unmatched
  FN = ground-truth events left unmatched (missed anomalies)
False alarms are the stricter subset of FP: predicted events that do not
overlap ANY ground-truth event at all (an alert while nothing abnormal
happens). An FP that overlaps a GT event but with tIoU < threshold is a
poorly localised detection, not a false alarm.
Counts are summed over all test videos; then
  Precision = TP / (TP + FP), Recall = TP / (TP + FN), F1 = 2PR / (P + R).
Normal test videos have no GT events, so every detection in them is an FP.
"""
from __future__ import annotations

Interval = tuple[int, int]


def tiou(a: Interval, b: Interval) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union


def match_events(pred: list[Interval], gt: list[Interval], tiou_threshold: float):
    """Returns (matches [(pred_idx, gt_idx, tiou)], unmatched_pred_idx, unmatched_gt_idx)."""
    pairs = sorted(((tiou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                   reverse=True)
    used_p, used_g, matches = set(), set(), []
    for t, i, j in pairs:
        if t < tiou_threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); matches.append((i, j, t))
    return (matches, [i for i in range(len(pred)) if i not in used_p],
            [j for j in range(len(gt)) if j not in used_g])


def evaluate_events(per_video: list[tuple[str, list[Interval], list[Interval]]],
                    tiou_threshold: float = 0.5) -> tuple[dict, list[dict]]:
    """per_video: [(video_id, predicted_events, gt_events)].
    Returns (aggregate metrics, per-event detail rows)."""
    tp = fp = fn = false_alarms = 0
    rows, matched_tious = [], []
    for vid, pred, gt in per_video:
        matches, up, ug = match_events(pred, gt, tiou_threshold)
        tp += len(matches); fp += len(up); fn += len(ug)
        best = {i: max((tiou(pred[i], g) for g in gt), default=0.0) for i in range(len(pred))}
        for i, j, t in matches:
            matched_tious.append(t)
            rows.append({"video": vid, "type": "TP", "pred_start": pred[i][0], "pred_end": pred[i][1],
                         "gt_start": gt[j][0], "gt_end": gt[j][1], "tiou": round(t, 4)})
        false_alarms += sum(1 for i in up if best[i] == 0.0)
        for i in up:
            rows.append({"video": vid, "type": "FP", "pred_start": pred[i][0], "pred_end": pred[i][1],
                         "gt_start": None, "gt_end": None, "tiou": round(best[i], 4)})
        for j in ug:
            rows.append({"video": vid, "type": "FN", "pred_start": None, "pred_end": None,
                         "gt_start": gt[j][0], "gt_end": gt[j][1],
                         "tiou": round(max((tiou(p, gt[j]) for p in pred), default=0.0), 4)})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    agg = {"tiou_threshold": tiou_threshold, "event_tp": tp, "event_fp": fp, "event_fn": fn,
           "event_precision": p, "event_recall": r, "event_f1": f1,
           "n_pred_events": tp + fp, "n_gt_events": tp + fn,
           "false_alarms": false_alarms,
           "mean_matched_tiou": sum(matched_tious) / len(matched_tious) if matched_tious else 0.0}
    return agg, rows
