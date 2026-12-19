"""Dataset adapters.

Each adapter knows ONE dataset's directory layout and annotation format and
turns it into a list of `VideoRecord`s with a common interface:

    adapter = get_adapter("ucsd_ped2", cfg)
    adapter.is_available()       -> bool
    adapter.train_videos()       -> list[VideoRecord]   (all normal)
    adapter.test_videos()        -> list[VideoRecord]   (with ground truth)

Every adapter searches inside the configured `root`, so an extra folder level
from the downloaded archive does not matter. Nothing is ever downloaded or
fabricated: if files are missing, `is_available()` is False and
`missing_message()` says exactly what is needed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.data import annotations as ann
from src.data.preprocessing import IMAGE_EXTS, VIDEO_EXTS, list_image_files, natural_key
from src.utils import DatasetUnavailable, resolve_path

# Largest difference, in frames, between a video's ground truth and its decoded frames that is still
# treated as a codec artefact (padded or trimmed). Anything larger raises in VideoRecord.labels.
LABEL_FRAME_TOLERANCE = 2


@dataclass
class VideoRecord:
    """One video plus whatever ground truth exists for it."""
    dataset: str
    split: str                     # "train" | "test"
    video_id: str
    source: Path                   # image folder or video file
    scene: str = "0"
    annotation_type: str = "none"  # "frame" | "interval" | "video" | "none"
    frame_labels: np.ndarray | None = None
    gt_intervals: list | None = None
    video_label: int | None = 0    # 0 normal, 1 anomalous, None unknown
    meta: dict = field(default_factory=dict)

    @property
    def has_frame_labels(self) -> bool:
        return self.annotation_type in ("frame", "interval")

    def labels(self, n_frames: int) -> np.ndarray | None:
        """0/1 label per decoded frame, or None if only video-level labels exist.

        A small difference (up to LABEL_FRAME_TOLERANCE frames, typical of some codecs) is padded or
        trimmed. A larger difference means the labels and the video do not belong together, so it is
        an error rather than a silent truncation."""
        if self.annotation_type == "frame":
            lab = np.asarray(self.frame_labels).ravel()
            if abs(len(lab) - n_frames) > LABEL_FRAME_TOLERANCE:
                raise ValueError(f"{self.key}: {len(lab)} ground-truth labels but {n_frames} decoded frames")
            return ann.fit_length(lab, n_frames)
        if self.annotation_type == "interval":
            last = max((int(e) for _, e in (self.gt_intervals or [])), default=-1)
            if last >= n_frames + LABEL_FRAME_TOLERANCE:
                raise ValueError(f"{self.key}: ground truth ends at frame {last} but the video has {n_frames} frames")
            return ann.intervals_to_labels(self.gt_intervals or [], n_frames)
        if self.split == "train":           # training data is normal by protocol
            return np.zeros(n_frames, dtype=np.int8)
        return None

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.split}/{self.video_id}"


def _find_dir(root: Path, name: str, max_depth: int = 4) -> Path | None:
    """Breadth-first search for a sub-directory called `name` (case-insensitive)."""
    if not root.exists():
        return None
    frontier = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if d.name.lower() == name.lower():
                return d
            try:
                nxt.extend(sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")))
            except PermissionError:
                continue
        frontier = nxt
    return None


def _find_file(root: Path, pattern: str) -> Path | None:
    if not root.exists():
        return None
    hits = sorted(root.rglob(pattern))
    return hits[0] if hits else None


def _videos_in(folder: Path) -> list[Path]:
    """Video files or frame folders inside `folder`, naturally sorted."""
    items = [p for p in folder.iterdir() if not p.name.startswith(".") and
             ((p.is_file() and p.suffix.lower() in VIDEO_EXTS) or
              (p.is_dir() and any(c.suffix.lower() in IMAGE_EXTS for c in p.iterdir())))]
    return sorted(items, key=natural_key)


class DatasetAdapter:
    name = "base"
    display_name = "Base"
    annotation_summary = ""
    instructions = ""

    def __init__(self, key: str, ds_cfg: dict, seed: int = 42):
        self.key = key
        self.cfg = ds_cfg
        self.root = resolve_path(ds_cfg["root"])
        self.seed = seed
        self.max_videos = ds_cfg.get("max_videos")

    # -- to implement --------------------------------------------------
    def is_available(self) -> bool:
        raise NotImplementedError

    def _train(self) -> list[VideoRecord]:
        raise NotImplementedError

    def _test(self) -> list[VideoRecord]:
        raise NotImplementedError

    # -- public ----------------------------------------------------------
    def require(self) -> None:
        if not self.is_available():
            raise DatasetUnavailable(self.missing_message())

    def train_videos(self) -> list[VideoRecord]:
        self.require()
        return self._limit(self._train())

    def test_videos(self) -> list[VideoRecord]:
        self.require()
        return self._limit(self._test())

    def _limit(self, videos: list[VideoRecord]) -> list[VideoRecord]:
        if not self.max_videos or len(videos) <= self.max_videos:
            return videos
        return videos[: int(self.max_videos)]

    def missing_message(self) -> str:
        # project-relative, so status files written to the repo do not contain local paths
        root = self.cfg["root"]
        return (f"Dataset '{self.display_name}' ({self.key}) not found under {root}.\n"
                f"{self.instructions}")


# ======================================================================
class UCSDAdapter(DatasetAdapter):
    annotation_summary = ("Frame-level: UCSDpedX.m lists 1-based anomalous frame ranges per "
                          "test clip (pixel masks TestXXX_gt/ used as fallback).")
    instructions = (
        "Download UCSD_Anomaly_Dataset.tar.gz from\n"
        "  http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm\n"
        "and extract it so that the folder '{sub}' (containing Train/ and Test/)\n"
        "is somewhere inside the dataset root.")

    def __init__(self, key, ds_cfg, seed=42, ped: int = 2):
        super().__init__(key, ds_cfg, seed)
        self.sub = f"UCSDped{ped}"
        self.display_name = f"UCSD Ped{ped}"
        self.instructions = self.instructions.format(sub=self.sub)

    def _base(self) -> Path | None:
        return _find_dir(self.root, self.sub)

    def is_available(self) -> bool:
        b = self._base()
        return bool(b and (b / "Train").is_dir() and (b / "Test").is_dir())

    def _clips(self, split_dir: Path, prefix: str) -> list[Path]:
        return sorted((p for p in split_dir.iterdir() if p.is_dir()
                       and p.name.startswith(prefix) and p.name[len(prefix):].isdigit()),
                      key=natural_key)

    def _train(self):
        b = self._base()
        return [VideoRecord(self.key, "train", p.name, p, annotation_type="none", video_label=0)
                for p in self._clips(b / "Train", "Train")]

    def _test(self):
        b = self._base()
        test_dir = b / "Test"
        m_file = next(iter(sorted(test_dir.glob("UCSDped*.m"))), None) or _find_file(b, "UCSDped*.m")
        ranges = ann.parse_ucsd_m_file(m_file) if m_file else None
        records = []
        for p in self._clips(test_dir, "Test"):
            idx = int(p.name[4:]) - 1
            if ranges is not None and idx < len(ranges):
                rec = VideoRecord(self.key, "test", p.name, p, annotation_type="interval",
                                  gt_intervals=ranges[idx], video_label=int(bool(ranges[idx])))
            elif (test_dir / f"{p.name}_gt").is_dir():
                lab = ann.ucsd_labels_from_masks(test_dir / f"{p.name}_gt")
                rec = VideoRecord(self.key, "test", p.name, p, annotation_type="frame",
                                  frame_labels=lab, video_label=int(lab.any()))
            else:
                raise FileNotFoundError(f"No ground truth for {p} (no {self.sub}.m and no _gt folder)")
            records.append(rec)
        return records


# ======================================================================
class AvenueAdapter(DatasetAdapter):
    display_name = "CUHK Avenue"
    annotation_summary = ("Pixel masks per frame in testing_label_mask/<n>_label.mat (volLabel); "
                          "a frame is anomalous if its mask is non-empty.")
    instructions = (
        "Download 'Avenue Dataset.zip' and 'ground_truth_demo.zip' from\n"
        "  http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html\n"
        "and extract both inside the dataset root so that training_videos/,\n"
        "testing_videos/ and testing_label_mask/ exist somewhere inside it.\n"
        "(Alternatively put frame-level labels in <root>/frame_labels/<id>.npy.)")

    def is_available(self) -> bool:
        return bool(_find_dir(self.root, "training_videos") and _find_dir(self.root, "testing_videos")
                    and (_find_dir(self.root, "testing_label_mask") or (self.root / "frame_labels").is_dir()))

    def _train(self):
        d = _find_dir(self.root, "training_videos")
        return [VideoRecord(self.key, "train", p.stem, p, video_label=0) for p in _videos_in(d)]

    def _test(self):
        d = _find_dir(self.root, "testing_videos")
        mask_dir = _find_dir(self.root, "testing_label_mask")
        records = []
        for p in _videos_in(d):
            override = self.root / "frame_labels" / f"{p.stem}.npy"
            if override.exists():
                lab = np.load(override).astype(np.int8)
            elif mask_dir and (mask_dir / f"{int(p.stem)}_label.mat").exists():
                lab = ann.parse_avenue_mat(mask_dir / f"{int(p.stem)}_label.mat")
            else:
                raise FileNotFoundError(f"No Avenue label for test video {p.name}")
            records.append(VideoRecord(self.key, "test", p.stem, p, annotation_type="frame",
                                       frame_labels=lab, video_label=int(lab.any())))
        return records


# ======================================================================
class ShanghaiTechAdapter(DatasetAdapter):
    display_name = "ShanghaiTech Campus"
    annotation_summary = ("Frame-level 0/1 arrays in testing/test_frame_mask/<scene>_<clip>.npy; "
                          "13 camera scenes (prefix of the video id).")
    instructions = (
        "Download shanghaitech.tar.gz from\n"
        "  https://svip-lab.github.io/dataset/campus_dataset.html\n"
        "and extract it inside the dataset root so that training/videos/ (or\n"
        "training/frames/), testing/frames/ and testing/test_frame_mask/ exist.")

    def __init__(self, key, ds_cfg, seed=42):
        super().__init__(key, ds_cfg, seed)
        self.scenes = [str(s).zfill(2) for s in ds_cfg.get("scenes") or []]

    def _dirs(self):
        tr, te = _find_dir(self.root, "training"), _find_dir(self.root, "testing")
        return tr, te

    def is_available(self) -> bool:
        tr, te = self._dirs()
        return bool(tr and te and (te / "frames").is_dir() and (te / "test_frame_mask").is_dir()
                    and ((tr / "videos").is_dir() or (tr / "frames").is_dir()))

    def _keep(self, vid: str) -> bool:
        return not self.scenes or vid.split("_")[0] in self.scenes

    def _train(self):
        tr, _ = self._dirs()
        d = tr / "frames" if (tr / "frames").is_dir() else tr / "videos"
        return [VideoRecord(self.key, "train", p.stem, p, scene=p.stem.split("_")[0], video_label=0)
                for p in _videos_in(d) if self._keep(p.stem)]

    def _test(self):
        _, te = self._dirs()
        records = []
        for p in _videos_in(te / "frames"):
            if not self._keep(p.stem):
                continue
            mask = te / "test_frame_mask" / f"{p.stem}.npy"
            if not mask.exists():
                raise FileNotFoundError(f"Missing ShanghaiTech label {mask}")
            lab = ann.parse_shanghaitech_mask(mask)
            records.append(VideoRecord(self.key, "test", p.stem, p, scene=p.stem.split("_")[0],
                                       annotation_type="frame", frame_labels=lab,
                                       video_label=int(lab.any())))
        return records


# ======================================================================
class UCFCrimeAdapter(DatasetAdapter):
    display_name = "UCF-Crime"
    annotation_summary = (
        "TRAIN: video-level labels only (Anomaly_Train.txt) - cannot give frame metrics; only the "
        "normal training videos are used (one-class). TEST: temporal annotation file gives up to two "
        "anomalous frame intervals per video -> frame-level AUC and event metrics are valid on test.")
    instructions = (
        "Request/download UCF-Crime from\n"
        "  https://www.crcv.ucf.edu/projects/real-world/\n"
        "Extract the videos (category folders, Training_Normal_Videos_Anomaly/,\n"
        "Testing_Normal_Videos_Anomaly/) and the split/annotation text files\n"
        "(Anomaly_Train.txt, Temporal_Anomaly_Annotation_for_Testing_Videos.txt)\n"
        "anywhere inside the dataset root. The full set is ~100 GB; the config\n"
        "uses max_videos and frame_stride to keep a laptop run manageable.")

    def _annotation_file(self):
        return _find_file(self.root, "Temporal_Anomaly_Annotation*.txt")

    def is_available(self) -> bool:
        return bool(self._annotation_file()) and bool(self._index())

    def _index(self) -> dict[str, Path]:
        if not hasattr(self, "_idx"):
            self._idx = {}
            if self.root.exists():
                for p in self.root.rglob("*"):
                    if p.suffix.lower() in VIDEO_EXTS:
                        self._idx.setdefault(p.name, p)
        return self._idx

    def _train(self):
        idx = self._index()
        split_file = _find_file(self.root, "Anomaly_Train.txt")
        if split_file:
            names = [Path(r).name for r in ann.parse_ucf_split_list(split_file) if ann.ucf_is_normal(r)]
        else:
            names = sorted(n for n, p in idx.items() if "training_normal" in str(p).lower())
        records = [VideoRecord(self.key, "train", Path(n).stem, idx[n], annotation_type="video",
                               video_label=0) for n in names if n in idx]
        if not records:
            raise DatasetUnavailable("UCF-Crime: no normal training videos found "
                                     "(Training_Normal_Videos_Anomaly/).")
        random.Random(self.seed).shuffle(records)
        return records

    def _test(self):
        idx = self._index()
        gt = ann.parse_ucf_temporal_annotations(self._annotation_file())
        records = []
        for name, info in sorted(gt.items()):
            if name not in idx:
                continue
            records.append(VideoRecord(self.key, "test", Path(name).stem, idx[name],
                                       scene=info["class"], annotation_type="interval",
                                       gt_intervals=info["intervals"],
                                       video_label=int(bool(info["intervals"]))))
        if not records:
            raise DatasetUnavailable("UCF-Crime: none of the annotated test videos were found on disk.")
        return records

    def _limit(self, videos):
        """Deterministic subset that keeps a balance of normal/anomalous test videos."""
        if not self.max_videos or len(videos) <= self.max_videos:
            return videos
        rng = random.Random(self.seed)
        pos = [v for v in videos if v.video_label]
        neg = [v for v in videos if not v.video_label]
        rng.shuffle(pos), rng.shuffle(neg)
        n = int(self.max_videos)
        take_pos = min(len(pos), (n + 1) // 2) if neg else min(len(pos), n)
        chosen = pos[:take_pos] + neg[: n - take_pos]
        return sorted(chosen, key=lambda v: v.video_id)


# ======================================================================
class FolderAdapter(DatasetAdapter):
    """Generic layout: root/train/<vid>, root/test/<vid>, root/test_labels/<vid>.npy.
    <vid> is either a folder of frames or a video file."""
    display_name = "Folder dataset"
    annotation_summary = "Frame-level 0/1 arrays in test_labels/<video>.npy."
    instructions = "Expected root/train/, root/test/ and root/test_labels/<video>.npy."

    def __init__(self, key, ds_cfg, seed=42):
        super().__init__(key, ds_cfg, seed)
        self.display_name = ds_cfg.get("display_name", key)

    def is_available(self) -> bool:
        return all((self.root / d).is_dir() for d in ("train", "test", "test_labels"))

    def _train(self):
        return [VideoRecord(self.key, "train", p.stem, p, scene=self.key, video_label=0)
                for p in _videos_in(self.root / "train")]

    def _test(self):
        out = []
        for p in _videos_in(self.root / "test"):
            lab_file = self.root / "test_labels" / f"{p.stem}.npy"
            if not lab_file.exists():
                raise FileNotFoundError(f"Missing labels {lab_file}")
            lab = np.load(lab_file).astype(np.int8)
            out.append(VideoRecord(self.key, "test", p.stem, p, scene=self.key, annotation_type="frame",
                                   frame_labels=lab, video_label=int(lab.any())))
        return out


# ======================================================================
DATASET_FOLDERS = {"ucsd_ped1": "UCSD_Ped1", "ucsd_ped2": "UCSD_Ped2", "avenue": "Avenue",
                   "shanghaitech": "ShanghaiTech", "ucf_crime": "UCF_Crime"}


def get_adapter(key: str, cfg: dict) -> DatasetAdapter:
    if key not in cfg["datasets"]:
        raise KeyError(f"Unknown dataset '{key}'. Known: {sorted(cfg['datasets'])}")
    ds_cfg = cfg["datasets"][key]
    seed = cfg["project"]["seed"]
    kind = ds_cfg.get("type", key)
    if kind == "ucsd_ped1":
        return UCSDAdapter(key, ds_cfg, seed, ped=1)
    if kind == "ucsd_ped2":
        return UCSDAdapter(key, ds_cfg, seed, ped=2)
    if kind == "avenue":
        return AvenueAdapter(key, ds_cfg, seed)
    if kind == "shanghaitech":
        return ShanghaiTechAdapter(key, ds_cfg, seed)
    if kind == "ucf_crime":
        return UCFCrimeAdapter(key, ds_cfg, seed)
    if kind == "folder":
        return FolderAdapter(key, ds_cfg, seed)
    raise ValueError(f"Dataset '{key}': unknown type '{kind}'")


def split_train_val(videos: list[VideoRecord], val_fraction: float, seed: int,
                    n_val: int | None = None) -> tuple[list[VideoRecord], list[VideoRecord]]:
    """Hold out whole NORMAL training videos for validation (never frames of the
    same video - that would leak near-identical frames into validation)."""
    if len(videos) < 2:
        raise ValueError("Need at least 2 training videos to create a validation split")
    order = list(range(len(videos)))
    random.Random(seed).shuffle(order)
    k = n_val if n_val is not None else max(1, int(round(len(videos) * val_fraction)))
    k = min(max(k, 1), len(videos) - 1)
    val_idx = set(order[:k])
    fit = [v for i, v in enumerate(videos) if i not in val_idx]
    val = [v for i, v in enumerate(videos) if i in val_idx]
    return fit, val


def dataset_status(cfg: dict) -> list[dict]:
    rows = []
    for key in cfg["datasets"]:
        try:
            a = get_adapter(key, cfg)
            ok = a.is_available()
            rows.append({"dataset": key, "name": a.display_name, "root": str(a.root),
                         "available": ok, "annotation": a.annotation_summary})
        except Exception as exc:  # noqa: BLE001 - report, never crash the status command
            rows.append({"dataset": key, "name": key, "root": "?", "available": False,
                         "annotation": f"error: {exc}"})
    return rows


def setup_dataset_dirs(cfg: dict) -> list[Path]:
    """Create datasets/<NAME>/ folders with a README explaining what goes there."""
    created = []
    for key, folder in DATASET_FOLDERS.items():
        if key not in cfg["datasets"]:
            continue
        a = get_adapter(key, cfg)
        a.root.mkdir(parents=True, exist_ok=True)
        readme = a.root / "README.md"
        if not readme.exists():
            readme.write_text(
                f"# {a.display_name}\n\nPlace the extracted dataset in this folder.\n\n"
                f"## How to obtain it\n\n```\n{a.instructions}\n```\n\n"
                f"## Annotation format\n\n{a.annotation_summary}\n\n"
                f"Check with: `python main.py check-datasets`\n", encoding="utf-8")
        created.append(a.root)
    return created
