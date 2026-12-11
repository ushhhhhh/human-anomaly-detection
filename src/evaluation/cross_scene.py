"""Objective 3 - cross-scene generalisation and false-alarm reduction.

Setting
  * the model (memory bank, scaler, PCA) is trained on the SOURCE scene only
  * it is applied unchanged to the TARGET scene (no retraining)
  * "before": threshold calibrated on SOURCE normal-validation videos
  * "after" (false-alarm reduction, option A): the threshold is re-calibrated
    on a few NORMAL videos of the TARGET scene taken from its TRAINING split.
    The model is not retrained and target TEST videos/labels are never used.

Why does this help? A k-NN distance is an absolute number. In a new scene the
background, viewpoint, scale of people and lighting differ, so even perfectly
normal target frames are far from every source memory frame -> their scores
are shifted upwards and a source threshold flags most of them (false alarms).
Re-calibrating the threshold corrects this offset. It cannot fix a loss of
*ranking* ability (AUC), which would need the model to learn the new scene.
"""
from __future__ import annotations

import numpy as np

from src.data.dataset_loader import VideoRecord, get_adapter, split_train_val
from src.models.anomaly_scorer import VideoScores, process


def target_normal_validation(cfg: dict, target: str, n_videos: int) -> list[VideoRecord]:
    """A few NORMAL videos from the target's TRAINING split (never its test split)."""
    train = get_adapter(target, cfg).train_videos()
    if len(train) < 2:
        return train
    _, val = split_train_val(train, 0.0, cfg["project"]["seed"], n_val=n_videos)
    return val


def score_shift_stats(cfg: dict, source_val: list[np.ndarray], target_val: list[VideoScores],
                      target_test: list[VideoScores], thr_source: float) -> dict:
    post = cfg["postprocessing"]
    s_val = np.concatenate([process(s, post) for s in source_val])
    t_val = np.concatenate([process(r.raw, post) for r in target_val])
    lab = [r for r in target_test if r.labels is not None]
    t_norm = np.concatenate([process(r.raw, post)[r.labels == 0] for r in lab])
    t_abn = np.concatenate([process(r.raw, post)[r.labels == 1] for r in lab])
    return {
        "source_normal_val_median": float(np.median(s_val)),
        "target_normal_val_median": float(np.median(t_val)),
        "target_test_normal_median": float(np.median(t_norm)),
        "target_test_abnormal_median": float(np.median(t_abn)) if len(t_abn) else float("nan"),
        "score_shift_ratio": float(np.median(t_val) / np.median(s_val)),
        "target_normal_frames_above_source_threshold": float((t_norm >= thr_source).mean()),
        "_dists": {"source_val": s_val, "target_val": t_val, "target_test_normal": t_norm,
                   "target_test_abnormal": t_abn},
    }


def explain_gap(stats: dict, src_metrics: dict, before: dict, after: dict, source: str, target: str) -> str:
    """Plain-language explanation built from the measured numbers."""
    lines = [
        f"* Normal **{target}** frames receive a median anomaly score of "
        f"{stats['target_normal_val_median']:.3f} versus {stats['source_normal_val_median']:.3f} for normal "
        f"**{source}** validation frames (x{stats['score_shift_ratio']:.2f}). The k-NN score measures distance "
        f"to the *source* memory bank, so an unfamiliar background, viewpoint, person scale and lighting "
        f"raise the score of every target frame, including normal ones.",
        f"* With the source threshold, {100 * stats['target_normal_frames_above_source_threshold']:.1f}% of "
        f"normal target test frames are flagged -> frame FPR {before['frame_fpr']:.3f} and "
        f"{before['false_alarms']} false-alarm events (source scene: FPR {src_metrics['frame_fpr']:.3f}, "
        f"{src_metrics['false_alarms']} false alarms).",
        f"* Frame AUC is threshold-free: {src_metrics['frame_auc']:.3f} on the source scene vs "
        f"{before['frame_auc']:.3f} on the target scene. "
        + ("The ranking ability largely survives, so most of the damage is a calibration (offset) problem "
           "that threshold tuning can address."
           if before["frame_auc"] >= src_metrics["frame_auc"] - 0.1 else
           "The ranking ability itself drops, so the source features/memory bank do not describe the new "
           "scene's normality well; threshold tuning reduces false alarms but cannot recover this part of "
           "the gap (that would need retraining or adaptation on target normal data)."),
        f"* After re-calibrating the threshold on normal target training videos: FPR "
        f"{before['frame_fpr']:.3f} -> {after['frame_fpr']:.3f}, false alarms {before['false_alarms']} -> "
        f"{after['false_alarms']}, frame recall {before['frame_recall']:.3f} -> {after['frame_recall']:.3f}, "
        f"event recall {before['event_recall']:.3f} -> {after['event_recall']:.3f}. "
        + ("Fewer false alarms cost some missed anomalies (trade-off)."
           if after["frame_recall"] < before["frame_recall"] else "Recall was not reduced."),
    ]
    return "\n".join(lines)
