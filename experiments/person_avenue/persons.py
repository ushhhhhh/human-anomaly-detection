"""Person detection, tracking and crop geometry for the Avenue per-person experiment.

The detector and tracker are COPIES of app/detection.py (same model, same settings, same
algorithm), not imports. The Colab code bundle (colab/build_code_bundle.py) excludes app/, so
the experiment must not import it. tests/test_person_avenue.py checks that the tracker copy gives
exactly the same track ids as app.detection.SimpleTracker on the same detections.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class Det:
    score: float
    box: tuple  # x1, y1, x2, y2 in pixels

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


def is_measurable(det: Det, person_score: float, min_height_px: float) -> bool:
    """A person is measurable when the detector is confident and the box is tall enough
    (the same minimum box height the application uses for speed estimates)."""
    return det.score >= person_score and (det.box[3] - det.box[1]) >= min_height_px


def crop_box(box, frame_hw, margin: float) -> tuple[int, int, int, int]:
    """Integer crop (X1, Y1, X2, Y2) around a box, enlarged by `margin` of the box size on each side,
    clipped to the frame. Always at least 1 pixel wide and high."""
    h, w = frame_hw
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - margin * bw, x2 + margin * bw
    y1, y2 = y1 - margin * bh, y2 + margin * bh
    X1 = int(min(max(0, math.floor(x1)), w - 1))
    Y1 = int(min(max(0, math.floor(y1)), h - 1))
    X2 = int(min(max(X1 + 1, math.ceil(x2)), w))
    Y2 = int(min(max(Y1 + 1, math.ceil(y2)), h))
    return X1, Y1, X2, Y2


class PersonDetector:
    """Copy of app.detection.ObjectDetector, reduced to people.

    torchvision Faster R-CNN, MobileNetV3-Large FPN, COCO_V1 weights (BSD-3 code; COCO annotations
    CC BY 4.0). Weights are read from the torch hub cache and are NOT downloaded by this module:
    the first call downloads them if they are missing, so download approval is needed before a run.
    The model is cached at class level, so every instance uses the settings of the first one.
    """
    _lock = threading.Lock()
    _model = None

    def __init__(self, min_size: int = 480, person_score: float = 0.6):
        self.min_size = int(min_size)
        self.person_score = float(person_score)

    def _load(self):
        with PersonDetector._lock:
            if PersonDetector._model is None:
                import torch
                from torchvision.models.detection import (
                    FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn)
                w = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
                m = fasterrcnn_mobilenet_v3_large_fpn(weights=w, min_size=self.min_size,
                                                      max_size=int(self.min_size * 1.67),
                                                      box_score_thresh=0.3)
                PersonDetector._model = (m.eval(), w.meta["categories"], torch)
        return PersonDetector._model

    def __call__(self, bgr: np.ndarray) -> list[Det]:
        import cv2
        model, cats, torch = self._load()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        with torch.inference_mode():
            out = model([x])[0]
        dets = []
        for box, lab, sc in zip(out["boxes"].numpy(), out["labels"].numpy(), out["scores"].numpy()):
            if cats[int(lab)] == "person" and float(sc) >= self.person_score:
                dets.append(Det(float(sc), tuple(float(v) for v in box)))
        return dets


class Tracker:
    """Copy of app.detection.SimpleTracker: greedy nearest-centre matching of people between samples.

    A detection may continue a track when its centre moved at most `max_speed` body-heights per
    second (plus `slack` body-heights) since the track's last point, and its box height is within a
    factor of 1.8. Tracks not seen for `max_gap_s` are retired. Not re-identification: people who
    leave and come back get a new id.
    """

    def __init__(self, max_gap_s: float = 1.5, max_speed: float = 4.0, slack: float = 0.5):
        self.max_gap_s, self.max_speed, self.slack = float(max_gap_s), float(max_speed), float(slack)
        self.tracks: list[dict] = []     # each: {"id": int, "last": (t, cx, cy, height, score)}
        self._next = 1

    def update(self, t: float, people: list[Det]) -> list[int]:
        active = [tr for tr in self.tracks if t - tr["last"][0] <= self.max_gap_s]
        pairs = []
        for i, d in enumerate(people):
            cx, cy = d.center
            for tr in active:
                _, px, py, ph, _ = tr["last"]
                dist = np.hypot(cx - px, cy - py) / max(ph, d.height)
                size_ratio = max(ph, d.height) / max(1.0, min(ph, d.height))
                if dist <= self.max_speed * (t - tr["last"][0]) + self.slack and size_ratio <= 1.8:
                    pairs.append((dist, i, tr))
        ids: list[int | None] = [None] * len(people)
        used = set()
        for dist, i, tr in sorted(pairs, key=lambda p: p[0]):
            if ids[i] is None and tr["id"] not in used:
                ids[i] = tr["id"]
                used.add(tr["id"])
        for i, d in enumerate(people):
            if ids[i] is None:
                tr = {"id": self._next, "last": None}
                self._next += 1
                self.tracks.append(tr)
                ids[i] = tr["id"]
            tr = next(tr for tr in self.tracks if tr["id"] == ids[i])
            tr["last"] = (t, *d.center, d.height, d.score)
        return [int(i) for i in ids]
