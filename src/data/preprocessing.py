"""Frame reading and pre-processing.

A video is either a folder of images (UCSD .tif, ShanghaiTech test .jpg) or a
video file (Avenue .avi, ShanghaiTech train .avi, UCF-Crime .mp4). Both are read
through `iter_frames`, which always yields (frame_index, BGR uint8 image), so
frame numbers are preserved regardless of the storage format.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov", ".mpg", ".mpeg", ".wmv"}


def natural_key(path: Path):
    """Sort 'frame2.jpg' before 'frame10.jpg'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def list_image_files(folder: Path) -> list[Path]:
    return sorted((p for p in Path(folder).iterdir()
                   if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
                  key=natural_key)


def iter_frames(source: Path, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, BGR uint8 frame) for every frame of a video file or an
    image folder. Grayscale inputs (UCSD) are expanded to 3 channels."""
    source = Path(source)
    if source.is_dir():
        files = list_image_files(source)
        if not files:
            raise FileNotFoundError(f"No image frames found in {source}")
        for i, f in enumerate(files):
            if max_frames is not None and i >= max_frames:
                break
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"Cannot read frame {f}")
            yield i, img
        return
    if not source.exists():
        raise FileNotFoundError(f"Video not found: {source}")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open video {source} (missing codec?)")
    try:
        i = 0
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            yield i, frame
            i += 1
    finally:
        cap.release()


class FramePreprocessor:
    """Resize -> RGB -> [0,1] -> ImageNet normalisation, for the CNN."""

    def __init__(self, image_size: int = 224, mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225)):
        self.size = int(image_size)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)

    @classmethod
    def from_config(cls, cfg: dict) -> "FramePreprocessor":
        p = cfg["preprocessing"]
        return cls(p["image_size"], p["normalize_mean"], p["normalize_std"])

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Returns a float32 CHW array ready for a torchvision model."""
        img = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return np.ascontiguousarray(img.transpose(2, 0, 1))


def to_motion_gray(bgr: np.ndarray, size: int, blur_kernel: int) -> np.ndarray:
    """Grayscale, resized, blurred, scaled to [0,1] - input to frame differencing."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    if blur_kernel and blur_kernel > 1:
        k = int(blur_kernel) | 1  # must be odd
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray.astype(np.float32) / 255.0
