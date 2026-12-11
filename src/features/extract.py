"""Per-video feature extraction with on-disk caching.

One pass over a video produces, for every sampled frame (every
`frame_stride`-th frame):
  appearance : (N, 512) CNN features
  motion     : (N, grid^2+4) frame-difference descriptor (Objective 2)
  frame_indices : (N,) original frame numbers
and n_frames, the number of decoded frames. Results are cached in
<cache_dir>/<dataset>/<split>/ keyed by a hash of every setting that affects
them, so changing the config never silently reuses stale features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.dataset_loader import VideoRecord
from src.data.preprocessing import FramePreprocessor, iter_frames
from src.features.appearance import get_appearance_extractor
from src.features.motion import MotionExtractor
from src.utils import logger, resolve_path


def _cache_key(record: VideoRecord, cfg: dict) -> str:
    ds = cfg["datasets"][record.dataset]
    payload = {
        "src": str(record.source), "stride": ds.get("frame_stride", 1),
        "max_frames": ds.get("max_frames_per_video"),
        "pre": cfg["preprocessing"], "app": {k: cfg["appearance"][k] for k in ("backbone", "pretrained")},
        "mot": cfg["motion"], "v": 1,
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def extract_video_features(record: VideoRecord, cfg: dict, use_cache: bool = True) -> dict:
    ds = cfg["datasets"][record.dataset]
    stride = max(1, int(ds.get("frame_stride") or 1))
    max_frames = ds.get("max_frames_per_video")
    cache_file = (resolve_path(cfg["project"]["cache_dir"]) / record.dataset / record.split /
                  f"{record.video_id}_{_cache_key(record, cfg)}.npz")
    if use_cache and cache_file.exists():
        with np.load(cache_file) as z:
            return {k: z[k] for k in z.files} | {"n_frames": int(z["n_frames"])}

    pre = FramePreprocessor.from_config(cfg)
    mot = MotionExtractor.from_config(cfg)
    cnn = get_appearance_extractor(cfg)

    app_feats, mot_feats, idxs, batch = [], [], [], []
    prev_gray, n_frames = None, 0
    for i, frame in iter_frames(record.source, max_frames):
        n_frames = i + 1
        gray = mot.prepare(frame)
        if i % stride == 0:
            # first frame has no predecessor -> filled in below from frame 1
            mot_feats.append(mot(prev_gray, gray) if prev_gray is not None else None)
            idxs.append(i)
            batch.append(pre(frame))
            if len(batch) >= cnn.batch_size:
                app_feats.append(cnn(np.stack(batch))); batch = []
        prev_gray = gray
    if n_frames == 0:
        raise IOError(f"No frames decoded from {record.source}")
    if batch:
        app_feats.append(cnn(np.stack(batch)))
    if mot_feats[0] is None:
        mot_feats[0] = mot_feats[1] if len(mot_feats) > 1 and mot_feats[1] is not None \
            else np.zeros(mot.dim, np.float32)

    out = {"appearance": np.concatenate(app_feats).astype(np.float32),
           "motion": np.stack(mot_feats).astype(np.float32),
           "frame_indices": np.asarray(idxs, np.int64), "n_frames": n_frames}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, **out)
    logger.info("  features %-28s frames=%5d sampled=%5d", record.key, n_frames, len(idxs))
    return out


def expand_to_all_frames(values: np.ndarray, frame_indices: np.ndarray, n_frames: int) -> np.ndarray:
    """Per-sampled-frame values -> one value per original frame (each frame takes
    the value of the most recent sampled frame). Identity when stride == 1."""
    pos = np.searchsorted(frame_indices, np.arange(n_frames), side="right") - 1
    return np.asarray(values)[np.clip(pos, 0, len(values) - 1)]
