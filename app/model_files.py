"""Model files used by the dashboard: where each one comes from and whether it is intact.

    python -m app.model_files

For each file it reports: present or missing, and whether its SHA-256 matches the expected value.
This script only reads local files. It never downloads anything and does not import torch.

Expected values are SHA-256 hashes (or prefixes). The torchvision weights carry the first 8 hex
digits of their SHA-256 in the file name (for example resnet18-f37072fd.pth), which is what
torchvision checks when it downloads them. The two project files carry the full hash recorded
when they were checked on the laptop.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from src.utils import PROJECT_ROOT

MODELS = [
    {
        "name": "Faster R-CNN MobileNetV3-Large FPN (COCO): people and objects",
        "file": "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "location": "torch hub cache",
        "source": "torchvision pretrained weights (COCO_V1). torchvision downloads them from "
                  "download.pytorch.org the first time the detector is built.",
        "licence": "torchvision BSD-3-Clause; COCO annotations CC BY 4.0",
        "expected_sha256": "fb6a3cc7",
    },
    {
        "name": "ResNet-18 (ImageNet): appearance features",
        "file": "resnet18-f37072fd.pth",
        "location": "torch hub cache",
        "source": "torchvision pretrained weights (IMAGENET1K_V1). torchvision downloads them from "
                  "download.pytorch.org the first time the appearance model is built.",
        "licence": "torchvision BSD-3-Clause; ImageNet terms apply to the training data",
        "expected_sha256": "f37072fd",
    },
    {
        "name": "S3D (Kinetics-400): experimental activity recognition",
        "file": "s3d-d76dad2f.pth",
        "location": "torch hub cache",
        "source": "torchvision pretrained weights (KINETICS400_V1). The application never downloads "
                  "them; they must already be in the cache (a download needs approval).",
        "licence": "torchvision BSD-3-Clause; Kinetics annotations CC BY 4.0",
        "expected_sha256": "d76dad2f",
    },
    {
        "name": "Normality checkpoint: ResNet-18 + motion -> PCA -> k-NN (UCSD Ped2)",
        "file": "outputs/checkpoints/ucsd_ped2_appearance_motion.pkl",
        "location": "project folder (git-ignored)",
        "source": "Written by the research training step (src/training/train.py, NormalityModel.save) "
                  "on UCSD Ped2 normal training clips. Regenerating it needs the UCSD Ped2 dataset "
                  "and the research run; the bytes may differ from this copy.",
        "licence": "project research output",
        "expected_sha256": "44155f6a591cc93900df131a321cec7a16729baf9ddfb705b4eedc194ed30cb8",
    },
    {
        "name": "MediaPipe Pose Landmarker (lite): experimental sitting / standing / walking",
        "file": "models/pose/pose_landmarker_lite.task",
        "location": "project folder (git-ignored)",
        "source": "Google MediaPipe model, copied in by hand. The application never downloads it. "
                  "Its licence is not clearly established (see app/README.md).",
        "licence": "not clearly established",
        "expected_sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    },
]


def torch_hub_dir(env: dict | None = None) -> Path:
    """Same folder torch.hub.get_dir() uses, computed without importing torch."""
    env = os.environ if env is None else env
    if env.get("TORCH_HOME"):
        return Path(env["TORCH_HOME"]) / "hub"
    base = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "torch" / "hub"


def location_of(entry: dict, project_root: Path, hub: Path) -> Path:
    if entry["location"] == "torch hub cache":
        return hub / "checkpoints" / entry["file"]
    return project_root / entry["file"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_all(models=MODELS, project_root: Path = PROJECT_ROOT, hub: Path | None = None) -> list[dict]:
    hub = hub or torch_hub_dir()
    rows = []
    for m in models:
        path = location_of(m, project_root, hub)
        row = {"name": m["name"], "file": m["file"], "path": str(path), "source": m["source"],
               "licence": m["licence"]}
        if not path.is_file():
            row.update(status="missing", size=None, sha256=None)
        else:
            digest = sha256_of(path)
            ok = digest.startswith(m["expected_sha256"].lower())
            row.update(status="ok" if ok else "hash mismatch", size=path.stat().st_size, sha256=digest)
        rows.append(row)
    return rows


def main() -> int:
    rows = check_all()
    for r in rows:
        size = f"{r['size'] / 1e6:6.1f} MB" if r["size"] is not None else "       -"
        print(f"[{r['status']:13s}] {size}  {r['file']}")
        print(f"               {r['name']}")
        print(f"               path: {r['path']}")
        print(f"               source: {r['source']}")
    bad = [r for r in rows if r["status"] != "ok"]
    print("\nAll model files present and matching." if not bad else
          f"\n{len(bad)} file(s) missing or not matching. Nothing was downloaded or changed.")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
