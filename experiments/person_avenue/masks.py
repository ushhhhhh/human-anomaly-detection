"""Avenue pixel-mask annotations for the per-person experiment.

Format, verified on datasets/Avenue/ground_truth_demo/testing_label_mask/1_label.mat:
  `volLabel` is a 1 x N object array; each cell is one frame's mask, uint8, shape (360, 640),
  i.e. (height, width) of the 640x360 video. A frame is anomalous when its mask has any pixel set
  (the same rule as src/data/annotations.parse_avenue_mat).

A mask says WHERE an anomaly is inside a frame. It does not say which person it belongs to,
so the coverage numbers below measure anomaly-region overlap only, never tracking accuracy.

Memory: loadmat reads a whole clip's masks (about 330 MB of uint8 for the longest clip). Only the
derived values (frame flags and per-box coverage) are kept.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def load_mask_stack(path: Path) -> np.ndarray:
    """Return the clip's masks as a bool array of shape (N_frames, H, W)."""
    from scipy.io import loadmat
    data = loadmat(str(path))  # MATLAB v7 files, as in src/data/annotations.py
    if "volLabel" not in data:
        raise KeyError(f"'volLabel' not found in {path}; keys={[k for k in data if not k.startswith('__')]}")
    vol = data["volLabel"]
    if vol.dtype == object:
        cells = list(vol.ravel())
    else:                                   # numeric (H, W, N) volume
        cells = [vol[..., i] for i in range(vol.shape[-1])]
    if not cells:
        raise ValueError(f"{path} contains no masks")
    first = np.asarray(cells[0])
    if first.ndim != 2:
        raise ValueError(f"{path}: each mask must be 2-D, got {first.shape}")
    out = np.zeros((len(cells), first.shape[0], first.shape[1]), dtype=bool)
    for i, c in enumerate(cells):
        m = np.asarray(c)
        if m.shape != first.shape:
            raise ValueError(f"{path}: mask {i} has shape {m.shape}, expected {first.shape}")
        out[i] = m > 0
    return out


def frame_flags(stack: np.ndarray) -> np.ndarray:
    """0/1 per frame: 1 when the frame's mask has any pixel set."""
    return stack.reshape(stack.shape[0], -1).any(axis=1).astype(np.int8)


def box_pixel_range(box, shape_hw) -> tuple[int, int, int, int]:
    """Pixel range [y1:y2, x1:x2] covered by a float box. Floor the start, ceil the end, clip to the frame."""
    h, w = shape_hw
    x1, y1, x2, y2 = box
    X1 = int(min(max(0, math.floor(x1)), w))
    Y1 = int(min(max(0, math.floor(y1)), h))
    X2 = int(min(max(0, math.ceil(x2)), w))
    Y2 = int(min(max(0, math.ceil(y2)), h))
    return X1, Y1, X2, Y2


def box_coverage(mask: np.ndarray, box) -> float:
    """Share of the mask's anomaly pixels that lie inside the box. NaN when the mask is empty."""
    total = int(mask.sum())
    if total == 0:
        return float("nan")
    X1, Y1, X2, Y2 = box_pixel_range(box, mask.shape)
    if X2 <= X1 or Y2 <= Y1:
        return 0.0
    return float(mask[Y1:Y2, X1:X2].sum()) / total


def coverage_for_rows(stack: np.ndarray, frames: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Coverage for each person row (its frame index and box). NaN where the frame has no anomaly."""
    out = np.full(len(frames), np.nan)
    for k, (f, b) in enumerate(zip(frames, boxes)):
        out[k] = box_coverage(stack[int(f)], b)
    return out
