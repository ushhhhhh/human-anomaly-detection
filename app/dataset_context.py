"""Dataset-category context for uploaded videos.

A video counts as in the Guns category only when its SHA-256 matches a row whose `folder`
is "guns" in the local dataset manifest (datasets/video_manifest/manifest.csv, which git
ignores). Filenames are never used.

This is a dataset label, not a detection result: the app has no firearm detector. The
result is stored in a separate dataset_context.json inside the analysis folder and does
not change result.json, the anomaly score, the decision, events or alerts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

CONTEXT_FILE = "dataset_context.json"
GUNS_FOLDER = "guns"  # the `folder` value used in the manifest for the Guns category


def labels_enabled(cfg: dict) -> bool:
    """Research-only switch (configs/app.yaml, research.dataset_labels). Off by default.
    When off, dataset-folder matches are not read, shown or returned by the API."""
    return bool((cfg or {}).get("research", {}).get("dataset_labels", False))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guns_hashes(manifest: Path) -> set[str]:
    """SHA-256 values of the Guns rows. An absent or unreadable manifest gives an empty set."""
    try:
        with open(manifest, encoding="utf-8", newline="") as f:
            return {r["sha256"].strip().lower() for r in csv.DictReader(f)
                    if r.get("folder") == GUNS_FOLDER and r.get("sha256")}
    except (OSError, KeyError):
        return set()


def context_for_sha(sha: str, manifest: Path) -> dict:
    in_guns = sha in guns_hashes(manifest)
    return {
        "category": "guns" if in_guns else None,
        "sha256": sha,
        "matched_by": "SHA-256 of the file against the local dataset manifest (folder = guns)" if in_guns else None,
        "detector": "none",  # no firearm detector exists; the category is a dataset label only
    }


def compute(video: Path, manifest: Path) -> dict:
    return context_for_sha(sha256_file(video), manifest)


def for_analysis(result_dir: Path, video_name: str, manifest: Path, sha256: str | None = None) -> dict | None:
    """Context for one analysis. Computed once and cached in dataset_context.json.

    `sha256` is the stored hash of a shared video file (new analyses). Without it the video is
    read from the analysis folder (legacy analyses), exactly as before.
    """
    cached = result_dir / CONTEXT_FILE
    try:
        return json.loads(cached.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    if sha256:
        ctx = context_for_sha(sha256, manifest)
    else:
        video = result_dir / Path(video_name).name
        if not video.is_file():
            return None
        ctx = compute(video, manifest)
    try:
        tmp = cached.with_name(cached.name + ".tmp")
        tmp.write_text(json.dumps(ctx, indent=2), encoding="utf-8")
        os.replace(tmp, cached)
    except OSError:
        pass  # analysis folder removed meanwhile; the answer is still correct
    return ctx
