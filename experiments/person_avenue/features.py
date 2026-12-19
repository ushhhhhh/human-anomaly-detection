"""Feature extraction for the Avenue per-person experiment.

Whole-frame features are the research features, produced by src/features/extract.py (and cached there).
Per-person features are new. One record is kept for every MEASURABLE tracked person, on every
`sample_every_frames`-th frame:
  appearance : research ResNet-18 (ImageNet) on the person crop, 512-d
  motion     : research frame-differencing descriptor (20-d) inside the same box, between frame i-1 and i
Neither needs labels, so this module never reads any annotation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.data.dataset_loader import VideoRecord
from src.data.preprocessing import FramePreprocessor, iter_frames
from src.features.extract import extract_video_features
from src.features.motion import MotionExtractor
from src.utils import resolve_path

from .persons import PersonDetector, Tracker, crop_box, is_measurable

CACHE_VERSION = 1


def whole_features(record: VideoRecord, cfg: dict) -> dict:
    """Research features for every frame (cached by src/features/extract.py)."""
    return extract_video_features(record, cfg)


def _digest(payload: dict) -> str:
    return hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:10]


def person_cache_file(record: VideoRecord, cfg: dict) -> Path:
    exp = cfg["person_avenue"]
    payload = {"src": str(record.source), "key": record.key, "exp": exp, "pre": cfg["preprocessing"],
               "mot": cfg["motion"], "app": {k: cfg["appearance"][k] for k in ("backbone", "pretrained")},
               "v": CACHE_VERSION}
    return (resolve_path(cfg["project"]["cache_dir"]) / "person_avenue" /
            f"{record.split}_{record.video_id}_{_digest(payload)}.npz")


def extract_person_records(source: Path, cfg: dict, detector=None, embed=None) -> dict:
    """Decode the clip once. Detect and track people on every `sample_every_frames`-th frame, and keep
    one feature row per measurable person.

    `detector` and `embed` can be injected (tests use fakes). `embed` maps (N, 3, H, W) to (N, dim).
    """
    exp = cfg["person_avenue"]
    every = int(exp["sample_every_frames"])
    dcfg, tcfg = exp["detector"], exp["tracker"]
    min_h, margin = float(exp["min_box_height_px"]), float(exp["box_margin"])
    detector = detector or PersonDetector(dcfg["min_size"], dcfg["person_score"])
    tracker = Tracker(tcfg["max_gap_s"], tcfg["max_speed"], tcfg["slack"])
    pre = FramePreprocessor.from_config(cfg)
    mot = MotionExtractor.from_config(cfg)
    if embed is None:
        from src.features.appearance import get_appearance_extractor
        embed = get_appearance_extractor(cfg)

    cap = cv2.VideoCapture(str(source))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    cap.release()

    sample_frames, rows_f, rows_t, rows_b, rows_s = [], [], [], [], []
    apps, mots = [], []
    prev, n, H, W = None, 0, 0, 0
    for i, frame in iter_frames(source):
        n = i + 1
        H, W = frame.shape[:2]
        if i % every == 0:
            dets = detector(frame)
            ids = tracker.update(i / fps, dets)
            sample_frames.append(i)
            keep = [(d, tid) for d, tid in zip(dets, ids)
                    if is_measurable(d, dcfg["person_score"], min_h)]
            if keep:
                crops, motions = [], []
                for d, _ in keep:
                    X1, Y1, X2, Y2 = crop_box(d.box, (H, W), margin)
                    cur = frame[Y1:Y2, X1:X2]
                    crops.append(pre(cur))
                    if prev is not None:
                        motions.append(mot(mot.prepare(prev[Y1:Y2, X1:X2]), mot.prepare(cur)))
                    else:
                        motions.append(np.zeros(mot.dim, np.float32))
                apps.append(np.asarray(embed(np.stack(crops)), dtype=np.float32))
                mots.append(np.stack(motions).astype(np.float32))
                for d, tid in keep:
                    rows_f.append(i)
                    rows_t.append(tid)
                    rows_b.append(d.box)
                    rows_s.append(d.score)
        prev = frame
    if n == 0:
        raise IOError(f"No frames decoded from {source}")

    dim = int(getattr(embed, "dim", 512))
    app = np.concatenate(apps) if apps else np.zeros((0, dim), np.float32)
    mo = np.concatenate(mots) if mots else np.zeros((0, mot.dim), np.float32)
    frames = np.asarray(rows_f, np.int64)
    return {
        "sample_frames": np.asarray(sample_frames, np.int64), "n_frames": np.int64(n),
        "height": np.int64(H), "width": np.int64(W), "fps": np.float64(fps),
        "frame": frames, "frame_indices": frames,
        "track": np.asarray(rows_t, np.int64),
        "box": np.asarray(rows_b, np.float32).reshape(-1, 4),
        "det_score": np.asarray(rows_s, np.float32),
        "appearance": app.astype(np.float32), "motion": mo.astype(np.float32),
    }


def person_features(record: VideoRecord, cfg: dict, use_cache: bool = True) -> dict:
    """Cached per-person records for one clip. Returned values: arrays, with scalars as Python numbers."""
    cache = person_cache_file(record, cfg)
    if use_cache and cache.exists():
        with np.load(cache) as z:
            out = {k: z[k] for k in z.files}
    else:
        out = extract_person_records(record.source, cfg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **out)
    for k in ("n_frames", "height", "width"):
        out[k] = int(out[k])
    out["fps"] = float(out["fps"])
    return out
