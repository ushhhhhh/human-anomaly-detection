"""Moving-camera WARNING (application layer only).

Why: the research anomaly model (Objectives 1-3) was trained on fixed-camera
footage and its motion feature is plain frame differencing. When the camera
itself pans, zooms or shakes, every pixel changes and the anomaly score mostly
measures the camera, not the people (the boxing-video diagnostic: score vs
camera shift correlation 0.82). Users must be told when that is the case.

How: on every detector sample the frame is aligned with the frame 0.1 s
earlier using ORB features found on the BACKGROUND only (detected people are
masked out, so a person moving cannot look like camera motion). A RANSAC
similarity transform (shift + rotation + zoom) gives how far the image corners
moved, expressed in frame diagonals per second so the value does not depend on
resolution or frame rate. A sample is "camera moving" above
`sample_shift_rate`; the video gets the warning when at least `min_moving_share`
of the samples that could be measured are moving.

What it is NOT: camera movement is a property of the recording, not of the
scene. It is never treated as suspicious, never changes the anomaly
thresholds, events or decision, and never creates an alert.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,
    "work_max_side": 480,         # frames are aligned at this size (longest side, px)
    "orb_features": 800,
    "min_matches": 15,            # fewer background matches = sample not measurable
    "people_margin": 0.05,        # enlarge person boxes by this share before masking them
    "sample_shift_rate": 0.02,    # frame diagonals per second; above = camera moving in this sample
    "min_moving_share": 0.30,     # share of measured samples that must be moving for the warning
    "min_samples": 6,             # fewer measured samples = cannot assess
}

MESSAGE = ("The camera moves during much of this video. The anomaly model was trained on fixed-camera "
           "footage and measures motion by frame differencing, so camera movement changes its scores: "
           "unusual segments, or their absence, may be unreliable for this video. Camera movement itself "
           "is not suspicious and does not create alerts.")


def settings(cfg: dict | None) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg or {})
    return s


def _gray(bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    img = bgr if scale == 1.0 else cv2.resize(bgr, (round(w * scale), round(h * scale)),
                                               interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), scale


def background_mask(shape, boxes, scale: float, margin: float) -> np.ndarray:
    """uint8 mask: 255 = background (usable for features), 0 = a detected person."""
    H, W = shape
    m = np.full((H, W), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
        a = (int(max(0, x1 * scale - margin * bw)), int(max(0, y1 * scale - margin * bh)),
             int(min(W, np.ceil(x2 * scale + margin * bw))), int(min(H, np.ceil(y2 * scale + margin * bh))))
        m[a[1]:a[3], a[0]:a[2]] = 0
    return m


def camera_shift(prev_bgr: np.ndarray, cur_bgr: np.ndarray, person_boxes, dt: float, s: dict,
                 orb=None) -> dict:
    """Camera movement between two frames, from background features only.
    Returns shift_rate (frame diagonals per second) or None when not measurable."""
    g0, scale = _gray(prev_bgr, s["work_max_side"])
    g1, _ = _gray(cur_bgr, s["work_max_side"])
    mask = background_mask(g0.shape, person_boxes, scale, s["people_margin"])
    orb = orb or cv2.ORB_create(int(s["orb_features"]))
    k0, d0 = orb.detectAndCompute(g0, mask)
    k1, d1 = orb.detectAndCompute(g1, mask)
    out = {"shift_rate": None, "matches": 0}
    if d0 is None or d1 is None or len(k0) < s["min_matches"] or len(k1) < s["min_matches"] or dt <= 0:
        return out
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    out["matches"] = len(ms)
    if len(ms) < s["min_matches"]:
        return out
    p0 = np.float32([k0[m.queryIdx].pt for m in ms])
    p1 = np.float32([k1[m.trainIdx].pt for m in ms])
    A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None or inl is None or int(inl.sum()) < s["min_matches"]:
        return out
    H, W = g0.shape
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    moved = corners @ A[:, :2].T + A[:, 2]
    disp = float(np.mean(np.linalg.norm(moved - corners, axis=1)))
    out.update(shift_rate=round(disp / float(np.hypot(W, H)) / dt, 5), inliers=int(inl.sum()))
    return out


class CameraMotionMonitor:
    """Collects one camera-shift measurement per detector sample."""

    def __init__(self, cfg: dict | None = None):
        self.s = settings(cfg)
        self.samples: list[dict] = []
        self._orb = cv2.ORB_create(int(self.s["orb_features"]))

    def add(self, t: float, prev_bgr, cur_bgr, person_boxes, dt: float) -> None:
        if not self.s["enabled"] or prev_bgr is None:
            return
        m = camera_shift(prev_bgr, cur_bgr, person_boxes, dt, self.s, self._orb)
        self.samples.append({"t": round(float(t), 3), **m})

    def summarize(self) -> dict:
        return summarize(self.samples, self.s)


def summarize(samples: list[dict], s: dict) -> dict:
    base = {"warning": False, "message": "", "method": "background-feature alignment between frames 0.1 s "
            "apart (people masked out); shift in frame diagonals per second",
            "sample_shift_rate": s["sample_shift_rate"], "min_moving_share": s["min_moving_share"]}
    if not s["enabled"]:
        return {**base, "status": "disabled"}
    rates = [x["shift_rate"] for x in samples if x.get("shift_rate") is not None]
    n_all = len(samples)
    if len(rates) < int(s["min_samples"]) or len(rates) < 0.5 * max(1, n_all):
        return {**base, "status": "unknown", "samples": n_all, "measured": len(rates),
                "message": "Camera movement could not be assessed (too few background features)."}
    r = np.asarray(rates)
    moving = r >= float(s["sample_shift_rate"])
    share = float(moving.mean())
    res = {**base, "samples": n_all, "measured": len(rates), "moving_share": round(share, 3),
           "median_shift_rate": round(float(np.median(r)), 4), "p90_shift_rate": round(float(np.percentile(r, 90)), 4),
           "moving_intervals": _intervals([x["t"] for x in samples if x.get("shift_rate") is not None], moving)}
    if share >= float(s["min_moving_share"]):
        return {**res, "status": "moving", "warning": True, "message": MESSAGE,
                "summary": f"Camera moving in {share:.0%} of the measured samples."}
    return {**res, "status": "fixed", "summary": f"Camera mostly fixed (moving in {share:.0%} of the measured samples)."}


def _intervals(times: list[float], moving: np.ndarray, gap: float = 1.0) -> list[list[float]]:
    out: list[list[float]] = []
    for t, m in zip(times, moving):
        if not m:
            continue
        if out and t - out[-1][1] <= gap + 1e-6:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [[round(a, 2), round(b, 2)] for a, b in out]
