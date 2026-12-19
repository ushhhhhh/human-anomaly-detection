"""Google Colab helpers: stage dataset archives from Google Drive, check them, save results back.

Used by colab/HAD_research_colab.ipynb. Nothing here is tied to one Google account: every
path is passed in by the notebook, and nothing is downloaded from the internet.

Design
  * A dataset is copied from Drive as ONE large archive (fast, few files), then extracted on the
    Colab disk. Reading thousands of small frame files directly from Drive is slow.
  * The Drive copy is resumable: an interrupted copy continues from the bytes already written.
  * The archive is checked against its published SHA-256 (from the .sha256 / SHA256SUMS file
    uploaded next to it) before extraction.
  * A marker file records each completed extraction, so re-running the notebook skips work that
    is already done.
  * Results are copied to a NEW timestamped folder on Drive. An existing folder is never
    overwritten.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime
from pathlib import PurePosixPath
from pathlib import Path

from src.data.dataset_loader import _find_dir, get_adapter
from src.data.download import extract_subset, extract_zip_safe, sha256

CHUNK = 8 << 20
# Standard protocol counts (the local loaders report the same numbers on the local copies).
EXPECTED_VIDEOS = {"ucsd_ped2": {"train": 16, "test": 12}, "avenue": {"train": 16, "test": 21}}
# Folder inside each archive that the extractor keeps (UCSD archive also holds Ped1).
UCSD_SUBSET = "UCSDped2"
# Avenue frame labels are NOT in Avenue_Dataset.zip. They are in ground_truth_demo.zip, under
# ground_truth_demo/testing_label_mask/<n>_label.mat. Only those masks are extracted from it.
AVENUE_LABEL_DIR = "ground_truth_demo/testing_label_mask/"
AVENUE_LABEL_FOLDER = "testing_label_mask"


def copy_resumable(src: Path, dst: Path) -> Path:
    """Copy a large file. A partial copy with the same name is continued from its current size.
    The copy is accepted only when its size equals the source size (checksum is checked later)."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = src.stat().st_size
    have = dst.stat().st_size if dst.exists() else 0
    if have > total:                      # not a prefix of this file: start again
        dst.unlink()
        have = 0
    if have == total:
        return dst
    with open(src, "rb") as fi:
        fi.seek(have)
        with open(dst, "ab" if have else "wb") as fo:
            while chunk := fi.read(CHUNK):
                fo.write(chunk)
    if dst.stat().st_size != total:
        raise IOError(f"copy incomplete: {dst.name} is {dst.stat().st_size} bytes, expected {total}")
    return dst


def read_expected_sha256(checksum_file: Path, filename: str) -> str | None:
    """Read the expected hash for `filename` from a sha256sum-style file ("<hash>  <name>")
    or from a single-hash .sha256 file. Returns None when the file has no entry for it."""
    lines = [ln.split() for ln in Path(checksum_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for parts in lines:
        name = parts[-1].lstrip("*") if len(parts) > 1 else None
        if name == filename:
            return parts[0].lower()
    if len(lines) == 1 and len(lines[0]) == 1:   # bare hash, no file name
        return lines[0][0].lower()
    return None


def _marker(dest_root: Path, key: str) -> Path:
    return Path(dest_root) / f".staged_{key}.json"


def stage_dataset(key: str, archive: Path, dest_root: Path, work_dir: Path,
                  checksum_file: Path | None = None) -> dict:
    """Copy `archive` from Drive into work_dir, verify it, and extract the dataset under dest_root.

    key: "ucsd_ped2" (extracts only the UCSDped2 folder) or "avenue" (whole archive).
    Returns a dict describing what happened. Safe to re-run: a completed stage is skipped."""
    archive = Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(f"{key}: archive not found at {archive}. Place it in Drive first (see colab/README.md).")
    meta = {"key": key, "archive": archive.name, "bytes": archive.stat().st_size}
    marker = _marker(dest_root, key)
    if marker.exists():
        prev = json.loads(marker.read_text(encoding="utf-8"))
        if prev.get("archive") == archive.name and prev.get("bytes") == meta["bytes"]:
            return {**prev, "status": "already staged, skipped"}

    local = copy_resumable(archive, Path(work_dir) / archive.name)
    expected = read_expected_sha256(checksum_file, archive.name) if checksum_file and Path(checksum_file).is_file() else None
    digest = sha256(local)
    if expected is not None and digest != expected:
        local.unlink(missing_ok=True)     # never extract a file that failed its checksum
        raise IOError(f"{key}: SHA-256 mismatch for {archive.name} (expected {expected[:12]}..., got {digest[:12]}...). "
                      "The partial copy was removed; run the cell again.")
    if key == "ucsd_ped2":
        n_files = extract_subset(local, Path(dest_root), UCSD_SUBSET)
    elif key == "avenue":
        n_files = extract_zip_safe(local, Path(dest_root))
    else:
        raise ValueError(f"no extractor for dataset key '{key}'")
    result = {**meta, "sha256": digest, "sha256_checked": expected is not None, "files": n_files,
              "dest": str(dest_root)}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {**result, "status": "staged"}


def stage_avenue_labels(archive: Path, dest_root: Path, work_dir: Path,
                        checksum_file: Path | None = None) -> dict:
    """Extract the Avenue ground-truth masks from ground_truth_demo.zip into
    dest_root/testing_label_mask/. Only the <n>_label.mat files are extracted; the demo's own
    testing_videos/ copy is ignored. Same checksum rule and skip-on-rerun marker as stage_dataset."""
    archive = Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(f"avenue labels: archive not found at {archive}. "
                                "Place ground_truth_demo.zip in Drive first (see colab/README.md).")
    meta = {"key": "avenue_labels", "archive": archive.name, "bytes": archive.stat().st_size}
    marker = _marker(dest_root, "avenue_labels")
    if marker.exists():
        prev = json.loads(marker.read_text(encoding="utf-8"))
        if prev.get("archive") == archive.name and prev.get("bytes") == meta["bytes"]:
            return {**prev, "status": "already staged, skipped"}

    local = copy_resumable(archive, Path(work_dir) / archive.name)
    expected = read_expected_sha256(checksum_file, archive.name) if checksum_file and Path(checksum_file).is_file() else None
    digest = sha256(local)
    if expected is not None and digest != expected:
        local.unlink(missing_ok=True)
        raise IOError(f"avenue labels: SHA-256 mismatch for {archive.name} (expected {expected[:12]}..., "
                      f"got {digest[:12]}...). The partial copy was removed; run the cell again.")
    out = Path(dest_root) / AVENUE_LABEL_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    n_files = 0
    with zipfile.ZipFile(local) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.startswith(AVENUE_LABEL_DIR) or not name.lower().endswith(".mat"):
                continue
            target = out / PurePosixPath(name).name      # file name only: no folders from the archive
            with z.open(info) as src, open(target, "wb") as fh:
                shutil.copyfileobj(src, fh, CHUNK)
            n_files += 1
    if n_files == 0:
        raise IOError(f"avenue labels: no {AVENUE_LABEL_DIR}*.mat files found in {archive.name}")
    result = {**meta, "sha256": digest, "sha256_checked": expected is not None, "files": n_files,
              "dest": str(out)}
    marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {**result, "status": "staged"}


def drive_inputs_report(items: dict[str, tuple[Path, Path | None]]) -> list[str]:
    """Describe the archives expected on Drive (names, sizes, checksum file). Reads no content."""
    lines = []
    for label, (archive, checksum) in items.items():
        archive = Path(archive)
        if archive.is_file():
            size_gb = archive.stat().st_size / 1e9
            cks = "checksum file found" if checksum and Path(checksum).is_file() else "no checksum file (not verified)"
            lines.append(f"[OK]      {label}: {archive.name} ({size_gb:.2f} GB), {cks}")
        else:
            lines.append(f"[MISSING] {label}: {archive}")
    return lines


def check_datasets(cfg: dict, keys=("ucsd_ped2", "avenue")) -> list[dict]:
    """Readiness of the research datasets: archive extracted, and the video counts match the
    standard protocol. Reads folder listings only."""
    rows = []
    for key in keys:
        row = {"dataset": key, "root": None, "train": 0, "test": 0, "ready": False, "note": ""}
        try:
            a = get_adapter(key, cfg)
            row["root"] = str(a.root)
            if a.is_available():
                row["train"] = len(a.train_videos())
                row["test"] = len(a.test_videos())
            exp = EXPECTED_VIDEOS[key]
            row["ready"] = row["train"] == exp["train"] and row["test"] == exp["test"]
            if not row["ready"]:
                row["note"] = (f"expected {exp['train']} training and {exp['test']} test videos, "
                               f"found {row['train']} and {row['test']}")
                if key == "avenue" and _find_dir(a.root, AVENUE_LABEL_FOLDER) is None:
                    row["note"] += (f"; no {AVENUE_LABEL_FOLDER}/ folder found: the Avenue labels "
                                    "(ground_truth_demo.zip) have not been staged")
        except Exception as exc:  # noqa: BLE001 - report every problem, never crash the check
            row["note"] = f"error: {exc}"
        rows.append(row)
    return rows


def save_run_to_drive(out_dir: Path, runs_dir: Path, stamp: str | None = None) -> Path:
    """Copy one run's results (metrics, graphs, RESULTS.md, checkpoints, logs, config) into a new
    timestamped folder under runs_dir. The feature cache is not copied (it is regenerated).
    Refuses to write into a folder that already exists."""
    out_dir, runs_dir = Path(out_dir), Path(runs_dir)
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = runs_dir / f"run_{stamp}"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; nothing was copied")
    dest.mkdir(parents=True)
    copied = 0
    for src in sorted(out_dir.rglob("*")):
        rel = src.relative_to(out_dir)
        if rel.parts and rel.parts[0] == "cache":
            continue
        target = dest / rel
        if src.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            copied += 1
    return dest


def describe_run(dest: Path) -> dict:
    files = [p for p in Path(dest).rglob("*") if p.is_file()]
    return {"folder": str(dest), "files": len(files), "bytes": sum(p.stat().st_size for p in files)}
