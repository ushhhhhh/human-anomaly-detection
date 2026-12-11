"""SYNTHETIC smoke-test data generator.

Produces tiny procedurally drawn "surveillance" clips so the whole pipeline
(loading -> features -> model -> all three objectives) can be executed and
debugged on a laptop BEFORE the real datasets are downloaded.

This is NOT a dataset and its numbers are NOT experimental results. Outputs
from it go to outputs_synthetic/ (see configs/synthetic.yaml).

Scene content
  normal   : small pedestrians walking slowly along a walkway
  anomaly 1: "runner"  - a pedestrian with normal appearance moving ~5x faster
             (motion-only anomaly - appearance features can barely see it)
  anomaly 2: "vehicle" - a large bright cart moving through the scene
             (appearance anomaly)
Two scenes with different background, lighting, noise and object scale are
generated so that cross-scene generalisation can be exercised.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

W, H = 160, 120

SCENES = {
    "scene_a": dict(bg=150, tint=(1.0, 1.0, 1.0), stripe=12, noise=3.0, scale=1.0, seed_offset=0),
    "scene_b": dict(bg=95, tint=(1.15, 1.0, 0.8), stripe=7, noise=6.0, scale=1.5, seed_offset=1000),
}


def _background(s: dict, rng: np.random.Generator) -> np.ndarray:
    img = np.full((H, W, 3), s["bg"], np.float32)
    img[:: s["stripe"], :, :] -= 25                       # paving lines
    for _ in range(3):                                    # static scene objects
        x, y = rng.integers(0, W - 20), rng.integers(0, H - 15)
        img[y:y + 10, x:x + 18, :] -= 40
    img *= np.array(s["tint"], np.float32)[None, None, :]
    return img


class _Mover:
    def __init__(self, rng, s, speed, kind="person"):
        self.kind = kind
        sc = s["scale"]
        self.w, self.h = (int(6 * sc), int(14 * sc)) if kind == "person" else (int(30 * sc), int(16 * sc))
        self.x = float(rng.uniform(0, W - self.w))
        self.y = float(rng.uniform(10, H - self.h - 5))
        ang = rng.choice([0.0, np.pi, np.pi / 2, -np.pi / 2]) + rng.normal(0, 0.2)
        self.vx, self.vy = speed * np.cos(ang), speed * np.sin(ang)

    def step(self):
        self.x += self.vx
        self.y += self.vy
        if not 0 <= self.x <= W - self.w:
            self.vx *= -1
            self.x = float(np.clip(self.x, 0, W - self.w))
        if not 5 <= self.y <= H - self.h - 2:
            self.vy *= -1
            self.y = float(np.clip(self.y, 5, H - self.h - 2))

    def draw(self, img):
        x, y = int(self.x), int(self.y)
        if self.kind == "person":
            cv2.rectangle(img, (x, y + self.w // 2), (x + self.w, y + self.h), (40, 40, 40), -1)
            cv2.circle(img, (x + self.w // 2, y + self.w // 3), max(2, self.w // 2), (60, 50, 45), -1)
        else:
            cv2.rectangle(img, (x, y), (x + self.w, y + self.h), (40, 40, 230), -1)
            cv2.rectangle(img, (x + 3, y + 3), (x + self.w - 3, y + 6), (240, 240, 240), -1)


def _render_clip(s, rng, n_frames, anomalies):
    """anomalies: list of (start, end, kind). Returns frames and 0/1 labels."""
    bg = _background(s, rng)
    people = [_Mover(rng, s, rng.uniform(0.6, 1.4)) for _ in range(rng.integers(2, 5))]
    labels = np.zeros(n_frames, np.int8)
    active: dict[int, _Mover] = {}
    frames = []
    for t in range(n_frames):
        img = bg.copy()
        for i, (a, b, kind) in enumerate(anomalies):
            if t == a:
                active[i] = (_Mover(rng, s, rng.uniform(4.5, 6.0), "person") if kind == "runner"
                             else _Mover(rng, s, rng.uniform(2.0, 3.0), "vehicle"))
            if a <= t <= b:
                labels[t] = 1
            elif i in active and t > b:
                del active[i]
        for m in people + list(active.values()):
            m.step()
            m.draw(img)
        img += rng.normal(0, s["noise"], img.shape)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return frames, labels


def _write(frames, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(folder / f"{i:04d}.png"), f)


def generate(out_root: Path, seed: int = 42, n_train: int = 6, n_test: int = 6,
             train_len: int = 150, test_len: int = 180) -> list[Path]:
    out_root = Path(out_root)
    made = []
    for name, s in SCENES.items():
        rng = np.random.default_rng(seed + s["seed_offset"])
        root = out_root / name
        for v in range(n_train):
            frames, _ = _render_clip(s, rng, train_len, [])
            _write(frames, root / "train" / f"{v + 1:02d}")
        (root / "test_labels").mkdir(parents=True, exist_ok=True)
        for v in range(n_test):
            if v == 0:
                plan = []                                          # fully normal clip
            else:
                kind = "runner" if v % 2 else "vehicle"
                a = int(rng.integers(25, 70)); b = a + int(rng.integers(30, 50))
                plan = [(a, b, kind)]
                if v >= n_test - 2:                                # two events in a clip
                    c = b + int(rng.integers(25, 40)); plan.append((c, min(c + 30, test_len - 5),
                                                                    "vehicle" if kind == "runner" else "runner"))
            frames, labels = _render_clip(s, rng, test_len, plan)
            _write(frames, root / "test" / f"{v + 1:02d}")
            np.save(root / "test_labels" / f"{v + 1:02d}.npy", labels)
        (root / "SYNTHETIC_DATA_NOT_A_REAL_DATASET.txt").write_text(
            "Procedurally generated smoke-test clips (src/data/synthetic.py). "
            "Do not report results on this data as experimental results.\n", encoding="utf-8")
        made.append(root)
    return made
