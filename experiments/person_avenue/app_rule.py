"""The APPLICATION's anomaly rule, reproduced for comparison (read-only with respect to app/).

Follows app/pipeline.py and app/anomaly.py:
  * frames sampled every round(fps / anomaly_fps) frames;
  * motion for a sampled frame i is frame differencing against frame i - round(fps * motion_offset_s);
  * the ResNet-18 + motion model is the UCSD Ped2 checkpoint (appearance + motion);
  * scores are calibrated WITHIN the clip (robust z-score; Gaussian smoothing; min event and merge gap).

app/ is not imported here, because the Colab bundle excludes it. `app_calibrate` is a copy of
app.anomaly.AnomalyScorer.calibrate; tests/test_person_avenue.py checks that both give identical z-scores.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.data.dataset_loader import VideoRecord
from src.data.preprocessing import FramePreprocessor, iter_frames
from src.evaluation.event_detection import detect_events, events_to_mask
from src.models.anomaly_scorer import smooth_scores
from src.features.motion import MotionExtractor
from src.utils import resolve_path


def app_stride(fps: float, anomaly_fps: float) -> int:
    return max(1, int(round(fps / float(anomaly_fps))))


def app_motion_offset(fps: float, motion_offset_s: float) -> int:
    return max(1, int(round(fps * float(motion_offset_s))))


def sampled_app_raw(source: Path, model, cfg: dict, embed=None) -> dict:
    """Raw Ped2-model scores on the application's sampling grid. Returns {"idx", "raw", "fps", "n_frames"}."""
    acfg = cfg["person_avenue"]["app_rule"]
    cap = cv2.VideoCapture(str(source))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    cap.release()
    stride = app_stride(fps, acfg["anomaly_fps"])
    offset = app_motion_offset(fps, acfg["motion_offset_s"])
    pre = FramePreprocessor.from_config(cfg)
    mot = MotionExtractor.from_config(cfg)
    if embed is None:
        from src.features.appearance import get_appearance_extractor
        embed = get_appearance_extractor(cfg)

    buf: list[np.ndarray] = []
    idx, chws, mots, apps = [], [], [], []
    n = 0
    for i, frame in iter_frames(source):
        n = i + 1
        buf.append(frame)
        if len(buf) > offset + 1:
            buf.pop(0)
        if i % stride == 0:
            prev = buf[0] if len(buf) > offset else None
            cur = mot.prepare(frame)
            m = mot(mot.prepare(prev), cur) if prev is not None else np.zeros(mot.dim, np.float32)
            idx.append(i)
            chws.append(pre(frame))
            mots.append(m)
            if len(chws) >= 32:
                apps.append(np.asarray(embed(np.stack(chws)), np.float32))
                chws = []
    if chws:
        apps.append(np.asarray(embed(np.stack(chws)), np.float32))
    if not idx:
        raise IOError(f"No frames sampled from {source}")
    feats = {"appearance": np.concatenate(apps), "motion": np.stack(mots).astype(np.float32)}
    raw = model.score(feats).astype(np.float64)
    return {"idx": np.asarray(idx, np.int64), "raw": raw, "fps": fps, "n_frames": n}


def app_calibrate(times: np.ndarray, raw: np.ndarray, fps_sampled: float, acfg: dict) -> dict:
    """Copy of app.anomaly.AnomalyScorer.calibrate. Returns z per sample and events as sample index pairs."""
    win = max(1, int(round(acfg["smoothing_s"] * fps_sampled)))
    sm = smooth_scores(raw, "gaussian", win)
    med = float(np.median(sm))
    mad = float(np.median(np.abs(sm - med))) * 1.4826
    mad = mad if mad > 1e-9 else float(np.std(sm)) or 1e-9
    z = (sm - med) / mad
    min_len = max(1, int(round(acfg["min_event_s"] * fps_sampled)))
    gap = max(1, int(round(acfg["merge_gap_s"] * fps_sampled)))
    segs = detect_events(z, float(acfg["z_threshold"]), min_len, gap)
    return {"z": z, "smoothed": sm, "median": med, "mad": mad, "events": segs,
            "times": np.asarray(times, float)}


def app_frame_outputs(sampled: dict, cal: dict, n_frames: int, stride: int) -> tuple[np.ndarray, list]:
    """Per-frame z (each sample holds for `stride` frames) and frame-level event intervals."""
    idx = sampled["idx"]
    z_frames = np.repeat(cal["z"], stride)[:n_frames]
    if len(z_frames) < n_frames:
        z_frames = np.pad(z_frames, (0, n_frames - len(z_frames)), mode="edge")
    events = [(int(idx[s]), int(min(n_frames - 1, idx[e] + stride - 1))) for s, e in cal["events"]]
    return z_frames, events


def app_cache_file(record: VideoRecord, cfg: dict) -> Path:
    payload = {"src": str(record.source), "key": record.key, "app": cfg["person_avenue"]["app_rule"],
               "ckpt": str(cfg["person_avenue"]["reference_checkpoints"]["appearance_motion"]),
               "pre": cfg["preprocessing"], "mot": cfg["motion"], "v": 1}
    digest = hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return (resolve_path(cfg["project"]["cache_dir"]) / "person_avenue" /
            f"app_{record.split}_{record.video_id}_{digest}.npz")


def cached_app_raw(record: VideoRecord, cfg: dict, model) -> dict:
    cache = app_cache_file(record, cfg)
    if cache.exists():
        with np.load(cache) as z:
            return {"idx": z["idx"], "raw": z["raw"], "fps": float(z["fps"]), "n_frames": int(z["n_frames"])}
    out = sampled_app_raw(record.source, model, cfg)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, idx=out["idx"], raw=out["raw"], fps=np.float64(out["fps"]),
                        n_frames=np.int64(out["n_frames"]))
    return out
