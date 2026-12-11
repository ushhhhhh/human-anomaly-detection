"""Turning model outputs into per-frame anomaly scores, temporal smoothing and
threshold calibration (shared by all three objectives)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from src.data.dataset_loader import VideoRecord
from src.features.extract import expand_to_all_frames, extract_video_features
from src.models.baseline import NormalityModel


@dataclass
class VideoScores:
    record: VideoRecord
    raw: np.ndarray                 # one raw anomaly score per ORIGINAL frame
    labels: np.ndarray | None       # 0/1 per frame, or None (video-level only)

    @property
    def video_id(self) -> str:
        return self.record.video_id

    @property
    def n_frames(self) -> int:
        return len(self.raw)


def score_videos(model: NormalityModel, records: list[VideoRecord], cfg: dict) -> list[VideoScores]:
    out = []
    for rec in records:
        feats = extract_video_features(rec, cfg)
        s = expand_to_all_frames(model.score(feats), feats["frame_indices"], feats["n_frames"])
        out.append(VideoScores(rec, s.astype(np.float64), rec.labels(feats["n_frames"])))
    return out


def smooth_scores(scores: np.ndarray, method: str = "gaussian", window: int = 15) -> np.ndarray:
    """Objective 1, step 1: temporal smoothing.

    Abnormal events last many frames, while single-frame spikes are mostly
    noise (lighting flicker, compression artefacts). Smoothing within each
    video suppresses the spikes and fills short dips inside an event.
      moving_average : mean over `window` frames
      gaussian       : Gaussian kernel, sigma = window / 6 (window = +/-3 sigma)
    """
    scores = np.asarray(scores, dtype=np.float64)
    if method in (None, "none") or window is None or window <= 1 or len(scores) < 2:
        return scores.copy()
    if method == "moving_average":
        return uniform_filter1d(scores, size=int(window), mode="nearest")
    if method == "gaussian":
        return gaussian_filter1d(scores, sigma=max(window / 6.0, 0.5), mode="nearest")
    raise ValueError(f"Unknown smoothing method '{method}'")


def process(scores: np.ndarray, post: dict, smoothing: str | None = None) -> np.ndarray:
    method = post["smoothing"] if smoothing is None else smoothing
    return smooth_scores(scores, method, post["smoothing_window"])


def calibrate_threshold(val_scores: list[np.ndarray], post: dict, smoothing: str | None = None,
                        percentile: float | None = None) -> float:
    """Objective 1/3: choose the decision threshold WITHOUT test labels.

    val_scores are raw scores of NORMAL validation videos (held out from
    the memory bank). They get the same smoothing as test scores; the threshold
    is the given percentile of the pooled values, i.e. the score that only
    (100 - p)% of normal validation frames exceed (an expected frame FPR)."""
    if post.get("threshold_mode") == "fixed" and percentile is None:
        if post.get("fixed_threshold") is None:
            raise ValueError("threshold_mode is 'fixed' but fixed_threshold is not set")
        return float(post["fixed_threshold"])
    if not val_scores:
        raise ValueError("No validation scores for threshold calibration")
    p = post["threshold_percentile"] if percentile is None else percentile
    pooled = np.concatenate([process(s, post, smoothing) for s in val_scores])
    return float(np.percentile(pooled, p))
