"""Exploratory motion-pattern analysis (unsupervised, descriptive).

Separate from the general anomaly detector, the fight-classifier work and Objectives 1-3.
It looks for motion patterns that stand out from the rest of the same clip. It does NOT
classify fights, aggression, shouting or facial expressions, and it never returns a label
such as "fight" or "violence".

Possible outcomes per clip:
  POTENTIAL ANOMALY DETECTED - REVIEW REQUIRED  (flagged windows that stand out and are not camera motion)
  INSUFFICIENT EVIDENCE                          (camera moved, clip too short, or too little visible motion)
  ORDINARY MOTION                                (no window stood out)

Measured per 1-second window (from optical flow at about 5 samples per second):
  mean_motion, sudden_change (largest frame-to-frame change in motion), regions (moving blobs),
  camera_shift (median flow, a proxy for camera movement), plus a clip-level repeat score.
Not measured: facial expressions, shouting or other audio, physical contact.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SAMPLE_FPS = 5.0          # flow is computed between frames sampled at this rate
WIDTH = 320               # frames are scaled to this width before flow
WINDOW_S = 1.0
MOVE_PX = 0.8             # per sampled frame; below this a pixel counts as still
MIN_BLOB_SHARE = 0.002    # blob must cover at least this share of the frame to count as a region
Z_THRESHOLD = 3.5         # robust z for a window to stand out
CAMERA_LIMIT_PX = 0.6     # median flow per sampled frame above this = camera motion in that window
CAMERA_SHARE_MAX = 0.3    # if more windows than this look like camera motion -> insufficient evidence
MIN_WINDOWS = 4           # fewer windows than this -> insufficient evidence
MERGE_GAP_S = 1.0
FEATURES = ["mean_motion", "sudden_change", "regions"]
OUTCOME_FLAG = "POTENTIAL ANOMALY DETECTED – REVIEW REQUIRED"
OUTCOME_INSUFFICIENT = "INSUFFICIENT EVIDENCE"
OUTCOME_ORDINARY = "ORDINARY MOTION"


def _sample_frames(path: Path, sample_fps: float = SAMPLE_FPS, width: int = WIDTH):
    """Yield (time_s, gray_small) at about sample_fps. Frames are read once, sequentially."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        cap.release()
        raise ValueError("unknown frame rate")
    step = max(1, int(round(fps / sample_fps)))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h = int(round(frame.shape[0] * width / frame.shape[1]))
            small = cv2.cvtColor(cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            yield i / fps, small
        i += 1
    cap.release()


def frame_motion(prev_gray: np.ndarray, gray: np.ndarray) -> dict:
    """Motion descriptors between two consecutive sampled frames."""
    import cv2

    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.linalg.norm(flow, axis=2)
    moving = (mag > MOVE_PX).astype(np.uint8)
    moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(moving, connectivity=8)
    min_area = MIN_BLOB_SHARE * moving.size
    regions = int(sum(1 for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area))
    med = np.median(flow.reshape(-1, 2), axis=0)
    return {"mean_motion": float(mag.mean()), "regions": regions,
            "camera_shift": float(np.linalg.norm(med))}


def clip_motion_series(path: Path) -> list[dict]:
    """Per sampled frame pair: time, mean_motion, regions, camera_shift."""
    series, prev, prev_t = [], None, None
    for t, gray in _sample_frames(path):
        if prev is not None:
            d = frame_motion(prev, gray)
            d["time_s"] = round(prev_t, 3)
            series.append(d)
        prev, prev_t = gray, t
    return series


def aggregate_windows(series: list[dict], window_s: float = WINDOW_S) -> list[dict]:
    """1-second windows: mean motion, sudden change inside the window, regions, camera shift."""
    if not series:
        return []
    buckets = {}
    for s in series:
        buckets.setdefault(int(s["time_s"] // window_s), []).append(s)
    out, prev_mean = [], None
    for k in sorted(buckets):
        items = buckets[k]
        m = np.array([x["mean_motion"] for x in items])
        jumps = np.abs(np.diff(m)) if len(m) > 1 else np.array([0.0])
        if prev_mean is not None:
            jumps = np.append(jumps, abs(m[0] - prev_mean))
        out.append({"t_start_s": round(k * window_s, 2), "t_end_s": round((k + 1) * window_s, 2),
                    "mean_motion": float(m.mean()), "sudden_change": float(jumps.max()),
                    "regions": float(np.mean([x["regions"] for x in items])),
                    "camera_shift": float(np.mean([x["camera_shift"] for x in items]))})
        prev_mean = m[-1]
    return out


def repeat_score(windows: list[dict], series: list[dict]) -> dict:
    """Autocorrelation of motion energy at lags of 0.3-2 s. Descriptive only; not used for flags."""
    if len(series) < 8:
        return {"value": None, "note": "clip too short for a repeat estimate"}
    x = np.array([s["mean_motion"] for s in series])
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 1e-9:
        return {"value": None, "note": "no motion to measure a repeat"}
    lo, hi = int(0.3 * SAMPLE_FPS), int(2.0 * SAMPLE_FPS)
    best = max(float(np.dot(x[:-lag], x[lag:]) / denom) for lag in range(max(1, lo), min(hi, len(x) - 1) + 1))
    return {"value": round(best, 3), "note": "peak autocorrelation of motion energy, 0.3-2 s lags"}


def _robust_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med))
    # scale floor: near-static clips must not turn tiny changes into huge z-values
    scale = max(mad, 0.2 * abs(med), 0.02)
    return (values - med) / scale


def analyse_windows(windows: list[dict]) -> dict:
    """Decide the clip-level outcome and list flagged windows with their measured reasons."""
    n = len(windows)
    if n < MIN_WINDOWS:
        return {"outcome": OUTCOME_INSUFFICIENT, "reason": f"only {n} window(s); need at least {MIN_WINDOWS}",
                "flagged": [], "windows": windows}
    cam = np.array([w["camera_shift"] > CAMERA_LIMIT_PX for w in windows])
    if cam.mean() > CAMERA_SHARE_MAX:
        return {"outcome": OUTCOME_INSUFFICIENT,
                "reason": f"camera motion in {cam.mean():.0%} of windows; motion patterns cannot be separated from camera movement",
                "flagged": [], "windows": windows}
    mean_m = np.array([w["mean_motion"] for w in windows])
    if mean_m.max() < 0.05:
        return {"outcome": OUTCOME_INSUFFICIENT, "reason": "very little visible motion in this clip",
                "flagged": [], "windows": windows}
    z = {f: _robust_z(np.array([w[f] for w in windows])) for f in FEATURES}
    flagged = []
    for i, w in enumerate(windows):
        if cam[i]:
            continue
        stand_out = [f for f in FEATURES if z[f][i] >= Z_THRESHOLD]
        if stand_out:
            reason = "; ".join(f"{f} z={z[f][i]:.1f} (value {w[f]:.2f})" for f in stand_out)
            flagged.append({"t_start_s": w["t_start_s"], "t_end_s": w["t_end_s"], "reason": reason,
                            "features": stand_out})
    events = _merge(flagged)
    outcome = OUTCOME_FLAG if events else OUTCOME_ORDINARY
    return {"outcome": outcome, "reason": "" if events else "no window stood out from the rest of this clip",
            "flagged": events, "windows": windows}


def _merge(flagged: list[dict]) -> list[dict]:
    if not flagged:
        return []
    merged = [dict(flagged[0], features=list(flagged[0]["features"]))]
    for f in flagged[1:]:
        last = merged[-1]
        if f["t_start_s"] - last["t_end_s"] <= MERGE_GAP_S:
            last["t_end_s"] = f["t_end_s"]
            last["reason"] += " | " + f["reason"]
            last["features"] = sorted(set(last["features"]) | set(f["features"]))
        else:
            merged.append(dict(f, features=list(f["features"])))
    return merged


def analyse_clip(path: Path) -> dict:
    series = clip_motion_series(Path(path))
    windows = aggregate_windows(series)
    result = analyse_windows(windows)
    result["repeat"] = repeat_score(windows, series)
    result["clip"] = str(Path(path).name)
    result["not_measured"] = ["facial expressions", "shouting or other audio", "physical contact"]
    return result


def write_result(out: Path, result: dict) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
