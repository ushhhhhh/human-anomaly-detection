"""Objective 2 - lightweight motion feature: FRAME DIFFERENCING.

Why frame differencing and not optical flow?  It needs no extra model or
library, costs one subtraction per pixel, and is robust for static
surveillance cameras (all five datasets use fixed cameras). Optical flow would
add direction information but is ~50x slower on a CPU.

For every frame t:
  1. grayscale, resize to `resize` x `resize`, Gaussian blur (suppresses
     sensor noise), scale to [0, 1]
  2. D_t = |I_t - I_{t-1}|                         (motion magnitude map)
  3. descriptor (grid_size^2 + 4 values):
       - mean of D_t in each cell of a grid_size x grid_size grid
         (WHERE motion happens and HOW STRONG it is)
       - global mean, global std of D_t
       - fraction of "moving" pixels (D_t > pixel_threshold)
       - max cell energy
Normalisation: raw values are already on a fixed [0, 1] scale; the normality
model then standardises each dimension with statistics of NORMAL training
frames only (src/models/baseline.py), so motion and appearance are comparable.
"""
from __future__ import annotations

import numpy as np

from src.data.preprocessing import to_motion_gray


def frame_difference(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """Absolute temporal difference of two pre-processed grayscale frames."""
    if prev_gray.shape != cur_gray.shape:
        raise ValueError(f"Frame shapes differ: {prev_gray.shape} vs {cur_gray.shape}")
    return np.abs(cur_gray - prev_gray)


def motion_descriptor(diff: np.ndarray, grid_size: int = 4, pixel_threshold: float = 0.08) -> np.ndarray:
    h, w = diff.shape
    g = int(grid_size)
    ys = np.linspace(0, h, g + 1).astype(int)
    xs = np.linspace(0, w, g + 1).astype(int)
    cells = np.array([diff[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
                      for i in range(g) for j in range(g)], dtype=np.float32)
    glob = np.array([diff.mean(), diff.std(), (diff > pixel_threshold).mean(), cells.max()],
                    dtype=np.float32)
    return np.concatenate([cells, glob])


def motion_feature_names(grid_size: int = 4) -> list[str]:
    return ([f"cell_{i}_{j}" for i in range(grid_size) for j in range(grid_size)]
            + ["mean", "std", "moving_fraction", "max_cell"])


class MotionExtractor:
    """Stateless helper configured from cfg['motion']."""

    def __init__(self, resize: int = 128, blur_kernel: int = 5, grid_size: int = 4,
                 pixel_threshold: float = 0.08):
        self.resize, self.blur = int(resize), int(blur_kernel)
        self.grid, self.thr = int(grid_size), float(pixel_threshold)
        self.dim = self.grid * self.grid + 4

    @classmethod
    def from_config(cls, cfg: dict) -> "MotionExtractor":
        m = cfg["motion"]
        return cls(m["resize"], m["blur_kernel"], m["grid_size"], m["pixel_threshold"])

    def prepare(self, bgr: np.ndarray) -> np.ndarray:
        return to_motion_gray(bgr, self.resize, self.blur)

    def __call__(self, prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
        return motion_descriptor(frame_difference(prev_gray, cur_gray), self.grid, self.thr)
