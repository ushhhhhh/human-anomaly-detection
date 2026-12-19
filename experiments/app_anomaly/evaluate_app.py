"""Evaluate the APPLICATION's anomaly logic on the labelled research test sets.

Read-only with respect to the research: it loads the existing UCSD Ped2
checkpoint and cached features, and the existing Avenue per-frame scores
written by Objective 3. Nothing under outputs/ or src/ is changed, and no model
is retrained. Results go to experiments/app_anomaly/results/.

Two protocols are compared on the SAME labelled test frames:
  research  : absolute threshold = 99th percentile of normal Ped2 validation
              scores (the research protocol, Objectives 1-3).
  app       : what app/anomaly.py + the app's event rules do to a video:
              sampling at the app's anomaly rate, Gaussian smoothing over
              1.5 s, within-video robust z-score, threshold z, minimum event
              length and merge gap in seconds.

Honesty notes (also written into the results):
  * No labelled VALIDATION set with anomalies exists here. Ped2's validation
    clips and Avenue's training clips are normal only, so they can measure
    false alarms but not detection. Any variant that is compared against the
    test labels is therefore exploratory; a chosen setting is not a clean
    held-out result.
  * Ped2 test is 82% anomalous frames, while the app assumes most of a video
    is normal. The app protocol is expected to look worse there, by design.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.annotations import labels_to_intervals  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.evaluation.event_detection import detect_events, events_to_mask  # noqa: E402
from src.evaluation.event_metrics import evaluate_events  # noqa: E402
from src.evaluation.frame_metrics import binary_metrics, frame_auc  # noqa: E402
from src.models.anomaly_scorer import score_videos, smooth_scores  # noqa: E402
from src.models.baseline import NormalityModel  # noqa: E402
from src.utils import load_config, resolve_path  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
CHECKPOINT = "outputs/checkpoints/ucsd_ped2_appearance_motion.pkl"
AVENUE_SCORES = ROOT / "outputs/predictions/objective_3/appearance_motion/target_before/frame_scores.csv"
APP_RATE = 5.0           # app anomaly_fps
APP_SMOOTH_S = 1.5       # app smoothing_s
APP_MIN_EVENT_S = 1.0    # app min_event_s
APP_MERGE_S = 1.0        # app merge_gap_s


def _ped2_scores(cfg):
    """Research scores for Ped2 test (appearance + motion), recomputed from the cache."""
    model, extra = NormalityModel.load(resolve_path(CHECKPOINT))
    tests = get_adapter("ucsd_ped2", cfg).test_videos()
    vs = score_videos(model, tests, cfg)
    val = [smooth_scores(np.asarray(s, dtype=np.float64), "gaussian", int(cfg["postprocessing"]["smoothing_window"]))
           for s in extra["val_scores"]]
    thr = float(np.percentile(np.concatenate(val), float(cfg["postprocessing"]["threshold_percentile"])))
    fps = 10.0
    return [(v.video_id, v.raw, v.labels, fps) for v in vs], thr


def _avenue_scores():
    """Research scores for Avenue test (appearance + motion), written by Objective 3."""
    import pandas as pd
    df = pd.read_csv(AVENUE_SCORES)
    out = []
    for vid, g in df.groupby("video", sort=False):
        g = g.sort_values("frame")
        out.append((f"avenue_{vid}", g["raw_score"].to_numpy(np.float64), g["label"].to_numpy(int), 25.0))
    # threshold = research "original" threshold for appearance + motion (Ped2 val p99, Objective 2/3)
    return out, 1.578


def _research_predict(raw, thr, cfg):
    """Research protocol: smooth at the native frame rate, absolute threshold, then the
    research event rules (min length and merge gap in frames). Returns (smoothed, frame pred, events)."""
    pp = cfg["postprocessing"]
    sm = smooth_scores(raw, pp["smoothing"], int(pp["smoothing_window"]))
    ev = detect_events(sm, thr, int(pp["min_event_length"]), int(pp["merge_gap"]))
    return sm, events_to_mask(ev, len(raw)).astype(int), ev


# Smallest scale/median ratio seen on the 10 NORMAL reference videos (7 Avenue training clips,
# 3 held-out Ped2 validation clips). Chosen from normal data only; no test labels used.
SCALE_FLOOR_NORMAL_MIN = 0.054


def _app_predict(raw, fps, z_thr, min_event_s, smooth_s=APP_SMOOTH_S, rate=APP_RATE, baseline="median",
                 scale_floor=None):
    """The application's logic on one video. Returns per-frame z (held between samples),
    per-frame binary prediction and frame intervals of the predicted events."""
    stride = max(1, int(round(fps / rate)))
    n = len(raw)
    idx = np.arange(0, n, stride)
    fs = rate if stride == 1 else fps / stride
    raw_s = raw[idx]
    win = max(1, int(round(smooth_s * fs)))
    sm = smooth_scores(raw_s, "gaussian", win)
    if baseline == "median":
        med = float(np.median(sm))
        mad = float(np.median(np.abs(sm - med))) * 1.4826
    else:  # calmer-half baseline (diagnostic only)
        lower = sm[sm <= np.median(sm)]
        med = float(np.median(lower))
        mad = float(np.median(np.abs(lower - med))) * 1.4826
    mad = mad if mad > 1e-9 else float(np.std(sm)) or 1e-9
    if scale_floor is not None:   # diagnostic/variant: never let the scale fall below a fraction of the median
        mad = max(mad, scale_floor * abs(med)) if med else mad
    z_s = (sm - med) / mad
    min_len = max(1, int(round(min_event_s * fs)))
    gap = max(1, int(round(APP_MERGE_S * fs)))
    ev_s = detect_events(z_s, z_thr, min_len, gap)
    # map sampled events back to frame intervals (each sample covers `stride` frames)
    frame_events = [(int(idx[s]), int(min(n - 1, idx[e] + stride - 1))) for s, e in ev_s]
    pred = events_to_mask(frame_events, n).astype(int)
    z_frames = np.repeat(z_s, stride)[:n] if stride > 1 else z_s[:n]
    if len(z_frames) < n:
        z_frames = np.pad(z_frames, (0, n - len(z_frames)), mode="edge")
    return z_frames, pred, frame_events


def _evaluate(name, videos, predictor, tious=(0.1, 0.25, 0.5)):
    """predictor(raw, fps) -> (score_for_auc, frame_pred, frame_events)."""
    scores, labels, preds, per_video = [], [], [], []
    for vid, raw, lab, fps in videos:
        s, p, ev = predictor(raw, fps)
        gt = labels_to_intervals(np.asarray(lab).astype(np.int8))
        scores.append(s); labels.append(np.asarray(lab).astype(int)); preds.append(p)
        per_video.append((vid, ev, gt))
    y = np.concatenate(labels); pr = np.concatenate(preds)
    fm = binary_metrics(pr, y)
    row = {"variant": name, "frame_auc": round(frame_auc(scores, labels), 3),
           "frame_precision": round(fm["precision"], 3), "frame_recall": round(fm["recall"], 3),
           "frame_f1": round(fm["f1"], 3), "frame_fpr": round(fm["fpr"], 3),
           "predicted_events": sum(len(e) for _, e, _ in per_video)}
    for t in tious:
        agg, _ = evaluate_events(per_video, t)
        row[f"event_f1_tiou{t}"] = round(agg["event_f1"], 3)
        row[f"event_precision_tiou{t}"] = round(agg["event_precision"], 3)
        row[f"event_recall_tiou{t}"] = round(agg["event_recall"], 3)
        row[f"false_alarm_events_tiou{t}"] = agg["false_alarms"]
    return row


def run():
    cfg = load_config("configs/config.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    ped2, ped2_thr = _ped2_scores(cfg)
    aven, aven_thr = _avenue_scores()
    report["ped2_research_threshold"] = round(ped2_thr, 3)
    rows = []
    for dname, videos, thr in [("UCSD Ped2 test (appearance+motion)", ped2, ped2_thr),
                               ("Avenue test (appearance+motion, Ped2 model)", aven, aven_thr)]:
        anomalous = np.concatenate([l for _, _, l, _ in videos]).mean()
        report[dname] = {"videos": len(videos), "frames": int(sum(len(r) for _, r, _, _ in videos)),
                         "anomalous_frame_share": round(float(anomalous), 3)}
        research = lambda raw, fps, thr=thr: (lambda sm, p, ev: (sm, p, ev))(*_research_predict(raw, thr, cfg))
        r = _evaluate("research: absolute p99 threshold", videos, research)
        r["dataset"] = dname; rows.append(r)
        for z in (3.0, 3.5, 4.5):
            for mn in (1.0, 2.0):
                name = f"app: within-video z>={z}, min event {mn}s"
                pred = lambda raw, fps, z=z, mn=mn: _app_predict(raw, fps, z, mn)
                r = _evaluate(name, videos, pred); r["dataset"] = dname; rows.append(r)
        pred = lambda raw, fps: _app_predict(raw, fps, 3.5, 1.0, scale_floor=SCALE_FLOOR_NORMAL_MIN)
        r = _evaluate("variant: app z>=3.5, scale floor from normal refs", videos, pred); r["dataset"] = dname; rows.append(r)
        for z in (3.0, 4.5):
            pred = lambda raw, fps, z=z: _app_predict(raw, fps, z, 1.0, scale_floor=SCALE_FLOOR_NORMAL_MIN)
            r = _evaluate(f"variant: app z>={z}, scale floor, min 1s", videos, pred); r["dataset"] = dname; rows.append(r)
        # diagnostic: calmer-half baseline (NOT adopted; see module docstring)
        pred = lambda raw, fps: _app_predict(raw, fps, 3.5, 1.0, baseline="lower")
        r = _evaluate("diagnostic: calmer-half baseline, z>=3.5", videos, pred); r["dataset"] = dname; rows.append(r)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "dataset", k != "variant", k))
    with open(OUT / "app_protocol_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    import json
    (OUT / "app_protocol_summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for r in rows:
        print(r["dataset"], "|", r["variant"], "| AUC", r["frame_auc"], "F1", r["frame_f1"],
              "FPR", r["frame_fpr"], "| event F1@0.5", r["event_f1_tiou0.5"],
              "P", r["event_precision_tiou0.5"], "R", r["event_recall_tiou0.5"],
              "FA", r["false_alarm_events_tiou0.5"])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    run()
