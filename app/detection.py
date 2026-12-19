"""People and object detection (COCO) + a light-weight tracker.

Detector: torchvision Faster R-CNN with a MobileNetV3-Large FPN backbone,
pretrained on COCO (80 classes, box mAP 32.8 on COCO val2017). It runs on CPU
(about 1 s per frame at a 480 px short side on an i5-8265U). COCO has
NO firearm class, so firearms cannot be detected by this model.

Tracker: greedy matching of detections between sampled frames by centre
distance normalised by box height; the allowed jump grows with the time
between samples (max_speed body-heights per second). It is enough to count distinct people and
to estimate how fast each person moves (in body-heights per second, which is
roughly independent of camera distance). It is not a re-identification model:
people who leave and re-enter, or are occluded for long, get a new id.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 3),
                "box": [round(float(v), 1) for v in self.box]}


class ObjectDetector:
    _lock = threading.Lock()
    _model = None

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.min_size = int(cfg.get("min_size", 480))

    def _load(self):
        with ObjectDetector._lock:
            if ObjectDetector._model is None:
                import torch
                from torchvision.models.detection import (
                    FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn)
                w = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
                m = fasterrcnn_mobilenet_v3_large_fpn(weights=w, min_size=self.min_size,
                                                      max_size=int(self.min_size * 1.67),
                                                      box_score_thresh=0.3)
                ObjectDetector._model = (m.eval(), w.meta["categories"], torch)
        return ObjectDetector._model

    def __call__(self, bgr: np.ndarray) -> list[Detection]:
        model, cats, torch = self._load()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        with torch.inference_mode():
            out = model([x])[0]
        dets = []
        p_thr, o_thr = float(self.cfg["person_score"]), float(self.cfg["object_score"])
        for box, lab, sc in zip(out["boxes"].numpy(), out["labels"].numpy(), out["scores"].numpy()):
            name = cats[int(lab)]
            if sc >= (p_thr if name == "person" else o_thr):
                dets.append(Detection(name, float(sc), tuple(float(v) for v in box)))
        return dets

    @staticmethod
    def info(cfg: dict) -> dict:
        return {"name": "Faster R-CNN MobileNetV3-Large FPN (torchvision)",
                "trained_on": "COCO 2017 (80 object classes)", "metric": "box mAP 32.8 on COCO val2017",
                "licence": "torchvision BSD-3-Clause; COCO annotations CC BY 4.0",
                "input": f"short side {cfg.get('min_size', 480)} px", "device": "CPU",
                "limitations": "no firearm class; small or heavily occluded people may be missed"}


# ----------------------------------------------------------------------
@dataclass
class Track:
    track_id: int
    points: list = field(default_factory=list)    # (t_seconds, cx, cy, height, score)

    @property
    def last(self):
        return self.points[-1]


class SimpleTracker:
    """Greedy nearest-centre tracker for people sampled at a fixed rate."""

    def __init__(self, max_gap_s: float = 1.5, max_speed: float = 4.0, slack: float = 0.5):
        # a detection can continue a track if the centre moved at most
        # max_speed body-heights per second (+ slack heights for box jitter)
        self.max_gap_s, self.max_speed, self.slack = float(max_gap_s), float(max_speed), float(slack)
        self.tracks: list[Track] = []          # every track ever created (used by the people counts)
        self._by_id: dict[int, Track] = {}     # O(1) lookup instead of scanning self.tracks
        self._active: list[Track] = []         # tracks that can still be continued, in creation order
        self._last_t: float | None = None
        self._next = 1

    def update(self, t: float, people: list[Detection]) -> list[int]:
        """Assign a track id to each person detection at time t. Times must not decrease."""
        if self._last_t is not None and t < self._last_t:
            raise ValueError(f"tracker times must not decrease ({t} after {self._last_t})")
        self._last_t = t
        # Time only moves forward, so a track that is too old now can never be matched again.
        # Dropping it keeps each update proportional to the people in view, not to all tracks so far.
        self._active = [tr for tr in self._active if t - tr.last[0] <= self.max_gap_s]
        active = self._active
        pairs = []
        for i, d in enumerate(people):
            cx, cy = d.center
            for tr in active:
                _, px, py, ph, _ = tr.last
                dist = np.hypot(cx - px, cy - py) / max(ph, d.height)
                size_ratio = max(ph, d.height) / max(1.0, min(ph, d.height))
                if dist <= self.max_speed * (t - tr.last[0]) + self.slack and size_ratio <= 1.8:
                    pairs.append((dist, i, tr))
        ids: list[int | None] = [None] * len(people)
        used = set()
        for dist, i, tr in sorted(pairs, key=lambda p: p[0]):
            if ids[i] is None and tr.track_id not in used:
                ids[i] = tr.track_id
                used.add(tr.track_id)
        for i, d in enumerate(people):
            if ids[i] is None:
                tr = Track(self._next)
                self._next += 1
                self.tracks.append(tr)
                self._by_id[tr.track_id] = tr
                self._active.append(tr)
                ids[i] = tr.track_id
            self._by_id[ids[i]].points.append((t, *d.center, d.height, d.score))
        return [int(i) for i in ids]

    def confirmed(self, min_points: int = 2) -> list[Track]:
        return [tr for tr in self.tracks if len(tr.points) >= min_points]


def fast_movement_episodes(tracks: list[Track], fast_speed: float, fast_min_s: float,
                           min_box_height: float, min_score: float = 0.75,
                           max_height_change: float = 1.3) -> list[dict]:
    """Periods where a tracked person moves faster than `fast_speed`
    body-heights per second for at least `fast_min_s` seconds.
    Only confident detections are used, and steps where the box height jumps
    (a sign that the tracker linked two different detections) are skipped."""
    episodes = []
    for tr in tracks:
        pts = [p for p in tr.points if p[3] >= min_box_height and p[4] >= min_score]
        if len(pts) < 3:
            continue
        speeds = []
        for (t0, x0, y0, h0, _), (t1, x1, y1, h1, _) in zip(pts, pts[1:]):
            dt = t1 - t0
            if dt <= 0 or max(h0, h1) / min(h0, h1) > max_height_change:
                continue
            speeds.append((t0, t1, np.hypot(x1 - x0, y1 - y0) / ((h0 + h1) / 2) / dt))
        start = None
        peak = 0.0
        for k, (t0, t1, v) in enumerate(speeds + [(None, None, -1.0)]):
            if v >= fast_speed:
                start = t0 if start is None else start
                peak = max(peak, v)
                end = t1
            elif start is not None:
                if end - start >= fast_min_s:
                    episodes.append({"track_id": tr.track_id, "start_s": round(start, 2),
                                     "end_s": round(end, 2), "peak_speed": round(peak, 2)})
                start, peak = None, 0.0
    return sorted(episodes, key=lambda e: e["start_s"])


def draw_detections(bgr: np.ndarray, dets: list[Detection], track_ids: list[int] | None = None,
                    concern: set[str] | None = None) -> np.ndarray:
    """Boxes: people in blue, objects in grey, objects of concern in amber."""
    img = bgr.copy()
    concern = concern or set()
    ti = iter(track_ids or [])
    th = max(1, round(img.shape[0] / 360))
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        if d.label == "person":
            color, text = (250, 150, 60), f"person {d.score:.2f}"
            tid = next(ti, None)
            if tid is not None:
                text = f"#{tid} {d.score:.2f}"
        elif d.label in concern:
            color, text = (40, 170, 245), f"{d.label} {d.score:.2f}"
        else:
            color, text = (190, 190, 190), f"{d.label} {d.score:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th + 1)
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * th, 1)
        cv2.rectangle(img, (x1, max(0, y1 - tht - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * th, (15, 15, 15), 1,
                    cv2.LINE_AA)
    return img
