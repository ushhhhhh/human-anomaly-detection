"""Ground-truth annotation parsing.

The five datasets do NOT share an annotation format:

| Dataset       | Test annotation                                   | Granularity        |
|---------------|---------------------------------------------------|--------------------|
| UCSD Ped1/2   | `UCSDpedX.m`: `TestVideoFile{end+1}.gtFrame=[a:b]` | frame-level ranges |
|               | (+ optional TestXXX_gt/ pixel masks)               | (1-based)          |
| Avenue        | `testing_label_mask/N_label.mat` (`volLabel`)      | pixel masks/frame  |
| ShanghaiTech  | `test_frame_mask/<vid>.npy`                        | frame-level 0/1    |
| UCF-Crime     | train: `Anomaly_Train.txt`                         | VIDEO-level only   |
|               | test: `Temporal_Anomaly_Annotation_...txt`         | up to 2 intervals  |

Everything is converted to one internal representation: a list of
0-based, inclusive (start, end) frame intervals, or a 0/1 numpy array with
one entry per frame. Training videos of every dataset are treated as normal
(one-class learning); UCF-Crime's anomalous training videos only carry a
video-level label and are therefore NOT used to train or evaluate frame
scores (see dataset_loader.UCFCrimeAdapter).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

Interval = tuple[int, int]  # (start, end) 0-based, inclusive


# ----------------------------------------------------------------------
# Generic conversions
# ----------------------------------------------------------------------
def labels_to_intervals(labels: np.ndarray) -> list[Interval]:
    """[0,1,1,0,1] -> [(1,2),(4,4)]  (0-based inclusive)."""
    labels = np.asarray(labels).astype(bool).astype(np.int8)
    if labels.size == 0:
        return []
    padded = np.concatenate([[0], labels, [0]])
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def intervals_to_labels(intervals: list[Interval], n_frames: int) -> np.ndarray:
    labels = np.zeros(n_frames, dtype=np.int8)
    for s, e in intervals:
        s, e = max(int(s), 0), min(int(e), n_frames - 1)
        if e >= s:
            labels[s:e + 1] = 1
    return labels


def fit_length(labels: np.ndarray, n_frames: int) -> np.ndarray:
    """Pad (with 0) or truncate a label array so it matches the decoded
    number of frames. Small mismatches happen with some video codecs."""
    labels = np.asarray(labels).astype(np.int8).ravel()
    if len(labels) >= n_frames:
        return labels[:n_frames]
    return np.concatenate([labels, np.zeros(n_frames - len(labels), dtype=np.int8)])


# ----------------------------------------------------------------------
# UCSD Ped1 / Ped2
# ----------------------------------------------------------------------
# Ped1's file spells the field `gtFrame`, the official Ped2 file `gt_frame`.
_UCSD_LINE = re.compile(r"TestVideoFile\{end\+1\}\.gt_?frame\s*=\s*\[([^\]]*)\]", re.IGNORECASE)


def parse_ucsd_m_file(path: Path) -> list[list[Interval]]:
    """Parse UCSDped1.m / UCSDped2.m.

    Each line `TestVideoFile{end+1}.gtFrame = [61:180, 200:210];` (or
    `.gt_frame = ...` as in the official UCSDped2.m) describes one
    test video (in order Test001, Test002, ...). MATLAB ranges are 1-based and
    inclusive; we return 0-based inclusive intervals."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    videos: list[list[Interval]] = []
    for match in _UCSD_LINE.finditer(text):
        intervals: list[Interval] = []
        for part in match.group(1).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                a, b = part.split(":")[0], part.split(":")[-1]
                intervals.append((int(a) - 1, int(b) - 1))
            else:
                intervals.append((int(part) - 1, int(part) - 1))
        videos.append(intervals)
    if not videos:
        raise ValueError(f"No 'TestVideoFile{{end+1}}.gtFrame' entries (or .gt_frame) found in {path}")
    return videos


def ucsd_labels_from_masks(gt_dir: Path) -> np.ndarray:
    """Fallback for UCSD: a frame is anomalous if its pixel mask (TestXXX_gt/
    *.bmp) contains any foreground pixel."""
    import cv2
    files = sorted(p for p in Path(gt_dir).iterdir()
                   if p.suffix.lower() in {".bmp", ".png", ".tif", ".tiff"}
                   and not p.name.startswith("."))
    if not files:
        raise ValueError(f"No mask images in {gt_dir}")
    out = []
    for f in files:
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise IOError(f"Cannot read mask {f}")
        out.append(int((m > 0).any()))
    return np.array(out, dtype=np.int8)


# ----------------------------------------------------------------------
# CUHK Avenue
# ----------------------------------------------------------------------
def parse_avenue_mat(path: Path) -> np.ndarray:
    """Avenue ground truth: `<n>_label.mat` holds `volLabel`, a 1 x N cell
    array of per-frame pixel masks. Frame label = mask has any pixel set."""
    from scipy.io import loadmat
    try:
        data = loadmat(str(path))
    except NotImplementedError as exc:  # MATLAB v7.3 (HDF5) files
        raise ValueError(f"{path} is a MATLAB v7.3 file; convert it to v7 or "
                         f"provide frame_labels/<video>.npy instead") from exc
    if "volLabel" not in data:
        raise KeyError(f"'volLabel' not found in {path}; keys={list(data)}")
    vol = data["volLabel"]
    masks = vol.ravel() if vol.dtype == object else [vol[..., i] for i in range(vol.shape[-1])]
    return np.array([int(np.asarray(m).any()) for m in masks], dtype=np.int8)


# ----------------------------------------------------------------------
# ShanghaiTech
# ----------------------------------------------------------------------
def parse_shanghaitech_mask(path: Path) -> np.ndarray:
    """`test_frame_mask/<scene>_<clip>.npy` - one 0/1 entry per frame."""
    return np.load(str(path)).astype(np.int8).ravel()


# ----------------------------------------------------------------------
# UCF-Crime
# ----------------------------------------------------------------------
def parse_ucf_temporal_annotations(path: Path) -> dict[str, dict]:
    """Parse `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`.

    Line format: `Arson011_x264.mp4  Arson  150  420  680  1267`
    i.e. up to two anomalous segments (start1 end1 start2 end2); -1 = none.
    Normal test videos have class 'Normal' and all -1.
    Returns {video_name: {"class": str, "intervals": [(s, e), ...]}}.
    The official frame numbers are used as 0-based inclusive indices."""
    out: dict[str, dict] = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8",
                                                        errors="ignore").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 6:
            raise ValueError(f"{path}:{line_no}: expected 6 columns, got {len(parts)}")
        name, cls = parts[0], parts[1]
        nums = [int(x) for x in parts[2:6]]
        intervals = [(nums[i], nums[i + 1]) for i in (0, 2)
                     if nums[i] >= 0 and nums[i + 1] >= nums[i]]
        out[name] = {"class": cls, "intervals": intervals}
    return out


def parse_ucf_split_list(path: Path) -> list[str]:
    """`Anomaly_Train.txt` / `Anomaly_Test.txt`: one relative video path per
    line, e.g. `Abuse/Abuse001_x264.mp4` or
    `Training_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4`.
    These provide VIDEO-level labels only (normal if the path says Normal)."""
    return [l.strip().replace("\\", "/") for l in
            Path(path).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]


def ucf_is_normal(relative_path: str) -> bool:
    return "normal" in relative_path.lower()
