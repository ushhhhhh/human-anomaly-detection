"""Restore the Avenue experiment's Colab environment after a runtime restart.

Used by experiments/person_avenue/avenue_person_experiment.ipynb. Every function is safe to call again: it checks
what is already in place and does only the missing work. Nothing here downloads from the internet.

Standard library only at import time, so it can be imported before scikit-learn or torch. Dataset helpers import
src/ lazily (they need the code on sys.path).

Drive layout expected (the names are case-insensitive for the project folder):
    <My Drive>/HAD_anomaly/code/had_code_person_avenue.zip   (or had_code.zip if it is the new bundle)
    <My Drive>/HAD_anomaly/outputs/checkpoints/ucsd_ped2_appearance_motion.pkl, ucsd_ped2_appearance.pkl
    <My Drive>/HAD_anomaly/datasets/Avenue_Dataset.zip, ground_truth_demo.zip, SHA256SUMS (optional)

Colab layout written by the setup:
    /content/had_code                 the code bundle (sys.path entry)
    /content/had_code/outputs/checkpoints/   the two Ped2 checkpoints (paths are relative to the code root)
    /content/data/avenue              videos and testing_label_mask/
"""
from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import os
import shutil
import sys
import zipfile
from pathlib import Path

# scikit-learn 1.10.0 is the version the Ped2 checkpoints were pickled with (checked on 2026-12-14).
PINNED = {"scikit-learn": "1.10.0"}
# scikit-learn 1.10.0 publishes Linux wheels for CPython 3.12 and 3.13 (checked 2026-12-14: manylinux_2_27_x86_64
# cp312 and cp313; requires-python >=3.12; no cp311 wheel). Colab's runtime is Python 3.13.18.
MIN_PYTHON = (3, 12)
VERIFIED_PYTHON = ((3, 12), (3, 13))
PROJECT_FOLDER = "HAD_anomaly"          # matched case-insensitively: the Drive folder may be shown as HAD_Anomaly
CODE_ZIPS = ("code/had_code_person_avenue.zip", "code/had_code.zip")
# A zip is usable only if it holds these files (the rebuilt bundle; the old bundle lacks the experiment).
CODE_MARKERS = (
    "experiments/person_avenue/run_avenue.py",
    "experiments/person_avenue/weights.py",
    "experiments/person_avenue/colab_setup.py",
    "src/data/colab_stage.py",
    "configs/colab.yaml",
    "configs/person_avenue.yaml",
)
# name -> (size in bytes, SHA-256), measured on the laptop copies. The Drive copies must match exactly.
CHECKPOINTS = {
    "ucsd_ped2_appearance_motion.pkl": (858473, "44155f6a591cc93900df131a321cec7a16729baf9ddfb705b4eedc194ed30cb8"),
    "ucsd_ped2_appearance.pkl": (689809, "dc27da45a3b1b397991bf3096c92de6e9db83a5b6eca7c709459072aeaa386e0"),
}
AVENUE_ARCHIVE = "Avenue_Dataset.zip"
LABEL_ARCHIVE = "ground_truth_demo.zip"
CHECKSUM_FILE = "SHA256SUMS"
EXPECTED_VIDEOS = {"train": 16, "test": 21, "labels": 21}
AVENUE_MARKER = ".staged_avenue.json"            # written by src/data/colab_stage.stage_dataset
LABEL_MARKER = ".staged_avenue_labels.json"       # written by src/data/colab_stage.stage_avenue_labels


# ----------------------------------------------------------------------------- environment
def check_python(version: tuple | None = None) -> str:
    """Refuse Pythons that cannot install the pinned scikit-learn."""
    v = tuple(version) if version else tuple(sys.version_info[:3])
    text = ".".join(str(x) for x in v)
    if v[:2] < MIN_PYTHON:
        raise RuntimeError(
            f"This runtime has Python {text}. scikit-learn {PINNED['scikit-learn']} needs Python "
            f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer (3.12 and 3.13 are verified). Change the Colab runtime, "
            "then run this notebook again.")
    return text


def installed_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def pin_mismatches(pins: dict | None = None) -> dict:
    """{package: (wanted, installed)} for every pinned package that is missing or different."""
    pins = PINNED if pins is None else pins
    return {n: (w, installed_version(n)) for n, w in pins.items() if installed_version(n) != w}


# ----------------------------------------------------------------------------- Drive and code
def find_drive_project(mydrive: Path, name: str = PROJECT_FOLDER) -> Path:
    mydrive = Path(mydrive)
    if not mydrive.is_dir():
        raise FileNotFoundError(f"Google Drive is not mounted at {mydrive}. Set MOUNT_DRIVE = True and run the Drive cell.")
    hits = [p for p in mydrive.iterdir() if p.is_dir() and p.name.lower() == name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        near = sorted(p.name for p in mydrive.iterdir() if p.is_dir() and "had" in p.name.lower())
        raise FileNotFoundError(f"No folder named '{name}' (any capitals) in My Drive. Folders that contain 'had': "
                                f"{near or 'none'}. Set PROJECT_FOLDER in the switch cell to the right name.")
    raise RuntimeError(f"More than one folder matches '{name}': {[h.name for h in hits]}")


def zip_names(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as z:
        return set(z.namelist())


def find_code_zip(project: Path) -> Path:
    """The first code ZIP that holds the experiment. Explains why each candidate was refused."""
    problems = []
    for rel in CODE_ZIPS:
        p = Path(project) / rel
        if not p.is_file():
            problems.append(f"{rel}: not found")
            continue
        missing = [m for m in CODE_MARKERS if m not in zip_names(p)]
        if not missing:
            return p
        problems.append(f"{rel}: is an older bundle (missing {missing[0]}). Build colab/build_code_bundle.py "
                        "on the laptop and upload the result as code/had_code_person_avenue.zip")
    raise FileNotFoundError("No usable code ZIP on Drive. " + "; ".join(problems))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def restore_code(zip_path: Path, dest: Path) -> str:
    """Unpack the code ZIP into dest. Skipped when the same ZIP (by SHA-256) is already unpacked there."""
    dest = Path(dest)
    digest = sha256_file(zip_path)
    marker = dest / ".bundle_sha256"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == digest \
            and all((dest / m).is_file() for m in CODE_MARKERS):
        return "already unpacked"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)                  # zipfile drops absolute and '..' member paths
    marker.write_text(digest, encoding="utf-8")
    return "unpacked"


# ----------------------------------------------------------------------------- checkpoints
def restore_checkpoints(drive_dir: Path, dest_dir: Path) -> list[dict]:
    """Copy the Ped2 checkpoints from Drive, verify size and SHA-256 against the laptop copies.
    A Drive copy that does not match is an error: no different checkpoint is used silently."""
    rows = []
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in CHECKPOINTS.items():
        dst = dest_dir / name
        if dst.is_file() and dst.stat().st_size == size and sha256_file(dst) == digest:
            rows.append({"file": name, "status": "already in place, verified"})
            continue
        src = Path(drive_dir) / name
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint missing on Drive: {src}. Upload {name} to outputs/checkpoints/.")
        if src.stat().st_size != size or sha256_file(src) != digest:
            raise IOError(f"{src} does not match the checkpoint used for the Objective 3 results "
                          f"(size {src.stat().st_size}, expected {size}). Replace it with the laptop copy.")
        tmp = dst.with_suffix(dst.suffix + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        if sha256_file(dst) != digest:
            raise IOError(f"copy of {name} failed verification; run the cell again")
        rows.append({"file": name, "status": "copied from Drive, verified"})
    return rows


# ----------------------------------------------------------------------------- Avenue dataset
def dataset_status(root: Path) -> dict:
    """Counts of the staged Avenue files (folder listings and file names only; no masks are read)."""
    from src.data.dataset_loader import _find_dir, _videos_in   # needs the code on sys.path
    root = Path(root)
    tr = _find_dir(root, "training_videos") if root.is_dir() else None
    te = _find_dir(root, "testing_videos") if root.is_dir() else None
    mk = _find_dir(root, "testing_label_mask") if root.is_dir() else None
    counts = {"train": len(_videos_in(tr)) if tr else 0,
              "test": len(_videos_in(te)) if te else 0,
              "labels": len(list(mk.glob("*_label.mat"))) if mk else 0}
    problems = [f"{k}: expected {EXPECTED_VIDEOS[k]}, found {counts[k]}"
                for k in EXPECTED_VIDEOS if counts[k] != EXPECTED_VIDEOS[k]]
    return {"counts": counts, "problems": problems, "ready": not problems}


def restore_avenue(project: Path, root: Path, work_dir: Path) -> dict:
    """Stage the Avenue videos and labels from Drive, only where they are missing.

    A complete folder is never re-copied or re-extracted. A stage marker is trusted only while the folder it
    describes is complete; otherwise it is removed first, so the stage runs again."""
    from src.data import colab_stage as cs
    project, root, work_dir = Path(project), Path(root), Path(work_dir)
    datasets = project / "datasets"
    checksum = datasets / CHECKSUM_FILE
    checksum = checksum if checksum.is_file() else None
    log = []
    status = dataset_status(root)

    if status["counts"]["train"] != EXPECTED_VIDEOS["train"] or status["counts"]["test"] != EXPECTED_VIDEOS["test"]:
        (root / AVENUE_MARKER).unlink(missing_ok=True)
        archive = datasets / AVENUE_ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(f"Avenue archive missing on Drive: {archive}. Upload {AVENUE_ARCHIVE} to datasets/.")
        res = cs.stage_dataset("avenue", archive, root, work_dir, checksum_file=checksum)
        log.append(f"videos: {res['status']}; SHA-256 checked: {res['sha256_checked']}")
    else:
        log.append("videos: already extracted, not copied again")

    if status["counts"]["labels"] != EXPECTED_VIDEOS["labels"]:
        (root / LABEL_MARKER).unlink(missing_ok=True)
        label_archive = datasets / LABEL_ARCHIVE
        if label_archive.is_file():
            res = cs.stage_avenue_labels(label_archive, root, work_dir, checksum_file=checksum)
            log.append(f"labels: {res['status']}; SHA-256 checked: {res['sha256_checked']}")
        else:
            log.append(f"labels: MISSING {label_archive}; the test stage cannot run until it is uploaded")
    else:
        log.append("labels: already extracted, not copied again")

    final = dataset_status(root)
    return {"ready": final["ready"], "counts": final["counts"], "problems": final["problems"], "log": log}


# ----------------------------------------------------------------------------- weights and switches
def weights_missing(hub_checkpoints: Path, names) -> list[str]:
    """Names of the pretrained weight files not present in the torch hub cache (presence only)."""
    return [n for n in names if not (Path(hub_checkpoints) / n).is_file()]


def require_switches(namespace: dict, names) -> None:
    """Raise a clear error if a switch is not defined (run the switch cell first)."""
    missing = [n for n in names if n not in namespace]
    if missing:
        raise NameError(f"Switches not defined: {missing}. Run the switch cell at the top of the notebook first.")
