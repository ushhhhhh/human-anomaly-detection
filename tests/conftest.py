import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    """Base config with offline-safe settings (random CNN weights, small images)
    and every output redirected into the pytest temp folder."""
    c = load_config(ROOT / "configs" / "config.yaml")
    c["project"]["output_dir"] = str(tmp_path / "out")
    c["project"]["cache_dir"] = str(tmp_path / "out" / "cache")
    c["project"]["device"] = "cpu"
    c["appearance"]["pretrained"] = False
    c["preprocessing"]["image_size"] = 64
    c["model"]["pca_components"] = 8
    return c


def write_frames(folder: Path, frames, ext=".png"):
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(folder / f"{i:03d}{ext}"), f)


def write_video(path: Path, frames, fps=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def moving_square_clip(n=20, size=48, speed=1, start=5, seed=0):
    """Gray background with a dark square moving right `speed` px per frame."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n):
        img = np.full((size, size, 3), 128, np.uint8)
        x = (start + speed * t) % (size - 8)
        img[20:28, x:x + 8] = 30
        img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        out.append(img)
    return out
