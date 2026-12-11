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
Re-calibrating the threshold moves the decision point to the new score range,
which reduces false alarms; whether the new operating point still detects
anomalies depends on how well the scores RANK frames in the new scene, which
threshold tuning cannot change. A high target AUC is not by itself evidence of
generalisation: features far outside the source training range can dominate
the distance (see feature_block_scale.csv).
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


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def explain_gap(stats: dict, src_metrics: dict, before: dict, after: dict, source: str, target: str,
                block_scale: dict | None = None) -> str:
    """Plain-language explanation built ONLY from the measured numbers.

    block_scale (optional): medians / 99th percentiles of the appearance and
    motion block norms for source normal-validation frames and target test
    frames, after the source scaler/PCA. Used to flag features that fall far
    outside the source training range."""
    lines = [
        f"* Normal **{target}** frames receive a median anomaly score of "
        f"{stats['target_normal_val_median']:.3f} versus {stats['source_normal_val_median']:.3f} for normal "
        f"**{source}** validation frames (x{stats['score_shift_ratio']:.2f}). The k-NN score measures distance "
        f"to the *source* memory bank, so an unfamiliar background, viewpoint, person scale and lighting "
        f"raise the score of every target frame, including normal ones."]

    # ---- original (source) threshold -----------------------------------------------
    flagged = stats["target_normal_frames_above_source_threshold"]
    line = (f"* **Original {source} threshold on {target}:** {_pct(flagged)} of normal {target} test frames "
            f"are flagged (frame FPR {before['frame_fpr']:.3f}, {before['false_positive_frames']} false-positive "
            f"frames; on {source} itself the FPR was {src_metrics['frame_fpr']:.3f}).")
    if before["frame_fpr"] >= 0.5 and before["false_alarms"] <= 1:
        line += (f" The count of {before['false_alarms']} false-alarm *events* is misleading here: almost every "
                 f"frame is above the threshold, so each video becomes one long predicted event that overlaps "
                 f"some ground truth and is never counted as a pure false alarm. The frame FPR and the number "
                 f"of false-positive frames are the meaningful measures.")
    else:
        line += f" False-alarm events (no overlap with any ground truth): {before['false_alarms']}."
    lines.append(line)

    # ---- ranking (AUC) ---------------------------------------------------------------
    d_auc = before["frame_auc"] - src_metrics["frame_auc"]
    line = (f"* **Ranking (frame AUC, threshold-free):** {src_metrics['frame_auc']:.3f} on {source} vs "
            f"{before['frame_auc']:.3f} on {target} ({d_auc:+.3f}). ")
    out_of_range = None
    if block_scale and block_scale.get("source_motion_p99") and block_scale.get("target_motion_p99"):
        out_of_range = block_scale["target_motion_p99"] / block_scale["source_motion_p99"]
    if d_auc <= -0.05:
        line += (f"Ranking ability drops: the {source} features and memory bank do not describe {target}'s "
                 f"normality well. Threshold tuning cannot recover this; it would need adaptation on "
                 f"{target} normal data.")
    else:
        line += (f"The {target} AUC is not lower than on {source}, but this alone does **not** show "
                 f"cross-scene generalisation")
        if out_of_range and out_of_range >= 5:
            line += (f": after the {source} scaler, the 99th-percentile motion-feature norm is "
                     f"{block_scale['target_motion_p99']:.1f} on {target} test frames vs "
                     f"{block_scale['source_motion_p99']:.1f} on {source} normal frames (x{out_of_range:.0f}), "
                     f"so motion values far outside the {source} training range dominate the score. The ranking "
                     f"then mostly reflects how much motion a frame contains, which happens to suit {target}'s "
                     f"anomalies; it is not evidence that the {source} normality model transfers.")
        else:
            line += "; it must be read together with the operating points below."
    lines.append(line)

    # ---- recalibrated threshold ------------------------------------------------------
    r0, r1 = before["frame_recall"], after["frame_recall"]
    line = (f"* **Recalibrated threshold (normal {target} training videos, no labels):** frame FPR "
            f"{before['frame_fpr']:.4f} -> {after['frame_fpr']:.4f} ({before['false_positive_frames']} -> "
            f"{after['false_positive_frames']} false-positive frames), frame precision "
            f"{before['frame_precision']:.3f} -> {after['frame_precision']:.3f}, frame recall "
            f"{r0:.2f} -> {r1:.2f}, event recall {before['event_recall']:.3f} -> {after['event_recall']:.3f}, "
            f"frame F1 {before['frame_f1']:.3f} -> {after['frame_f1']:.3f}. ")
    if r0 > 0 and r1 < 0.5 * r0:
        line += (f"False alarms are almost removed, but at the cost of a **severe recall loss**: "
                 f"{_pct(1 - r1)} of anomalous frames are now missed. Reducing false alarms and detecting "
                 f"anomalies are in direct conflict at this operating point.")
    elif r1 < r0:
        line += f"Fewer false alarms cost some recall ({_pct(r0 - r1)} of anomalous frames fewer detected)."
    else:
        line += "Recall was not reduced."
    lines.append(line)

    # ---- overall verdict (facts only) -----------------------------------------------
    usable_before = before["frame_fpr"] < 0.5
    usable_after = after["frame_recall"] >= 0.5 * max(r0, 1e-9) and after["frame_fpr"] < 0.5
    if not (usable_before and usable_after):
        lines.append(
            f"* **Overall:** reliable cross-scene generalisation is **not** demonstrated. The original threshold "
            + ("flags nearly every frame" if not usable_before else "works")
            + ", and the recalibrated threshold "
            + ("misses most anomalies" if not usable_after else "keeps most of the recall")
            + f". The {source} model is not usable on {target} without adaptation.")
    return "\n".join(lines)
