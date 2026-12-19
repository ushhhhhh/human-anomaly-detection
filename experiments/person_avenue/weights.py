"""Pretrained weights used by the Avenue per-person experiment: sources, versions and verification.

This module only reads files. It never downloads anything. The Colab notebook downloads the two weights
(only when you set DOWNLOAD_WEIGHTS = True) through torchvision, which checks the file name's hash prefix.

What is official and what is not:
  * The URLs and the 8-hex-digit SHA-256 prefixes come from torchvision's own source (the weight enums,
    checked by tests/test_person_avenue.py against the installed torchvision). torchvision's download
    helper compares the first 8 hex digits of the downloaded file's SHA-256 with the file-name prefix.
  * No full SHA-256 is published by torchvision or PyTorch. The full values below are SHA-256 values of the
    copies in the laptop's torch cache, computed on 2026-12-14. They are a cross-check, not an official
    checksum: the Colab download is accepted only if its full SHA-256 equals these values.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

WEIGHTS = (
    {
        "role": "person detector (COCO, people and objects)",
        "torchvision_enum": "FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1",
        "file": "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "url": "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "sha256_prefix": "fb6a3cc7",
        "sha256_full_observed": "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533",
        "bytes": 77844807,
        "licence": "torchvision BSD-3-Clause (code); COCO annotations CC BY 4.0",
    },
    {
        "role": "appearance backbone (ImageNet, ResNet-18)",
        "torchvision_enum": "ResNet18_Weights.IMAGENET1K_V1",
        "file": "resnet18-f37072fd.pth",
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "sha256_prefix": "f37072fd",
        "sha256_full_observed": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        "bytes": 46830571,
        "licence": "torchvision BSD-3-Clause (code); ImageNet terms apply to the training data",
    },
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, entry: dict) -> dict:
    """Check one weight file against its entry. Returns a report; raises nothing."""
    path = Path(path)
    if not path.is_file():
        return {"file": entry["file"], "present": False, "ok": False}
    size = path.stat().st_size
    digest = sha256_file(path)
    report = {
        "file": entry["file"], "present": True, "bytes": size,
        "bytes_match": size == entry["bytes"],
        "prefix_ok": digest.startswith(entry["sha256_prefix"]),
        "sha256": digest,
        "matches_laptop_copy": digest == entry["sha256_full_observed"],
    }
    report["ok"] = report["bytes_match"] and report["prefix_ok"] and report["matches_laptop_copy"]
    return report


def verify_cache(hub_dir: Path | None = None) -> list[dict]:
    """Verify the weights in the torch hub cache (read-only). Default: torch's own cache folder."""
    if hub_dir is None:
        import torch
        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    return [verify(Path(hub_dir) / e["file"], e) for e in WEIGHTS]
