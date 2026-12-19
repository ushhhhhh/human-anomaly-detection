"""Build the code-only zip that the Colab notebook loads from Google Drive.

    python colab/build_code_bundle.py                 -> colab/build/had_code.zip
    python colab/build_code_bundle.py --out <file>    -> any other path (outside the project if you like)

The bundle holds only what the research pipeline (Objectives 1-3) needs: main.py, the source
package, the three objective folders, the configs and the Colab notebook. It also holds the
EXPERIMENTAL Avenue per-person run (experiments/person_avenue). It never contains
datasets, results, checkpoints, the app database, images, videos, caches, virtual environments
or git data. A BUNDLE_MANIFEST.json inside the zip lists every file with its SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INCLUDE_FILES = [
    "main.py",
    "requirements.txt",
    "configs/config.yaml",
    "configs/colab.yaml",
    "configs/person_avenue.yaml",
    "experiments/__init__.py",
    "experiments/common.py",
    "colab/HAD_research_colab.ipynb",
    "colab/README.md",
]
INCLUDE_DIRS = [
    "src",
    "experiments/objective_1",
    "experiments/objective_2",
    "experiments/objective_3",
    "experiments/person_avenue",   # EXPERIMENTAL per-person Avenue run (not the application)
]
# Anything under these top-level names is never bundled, even if it is listed above.
FORBIDDEN_TOP = {"datasets", "outputs", "outputs_synthetic", "app_data", "app", "tests", "models",
                 ".venv", ".pose-venv", ".git"}
EXCLUDE_NAMES = {"__pycache__"}
EXCLUDE_SUFFIXES = {".pyc", ".pt", ".pth", ".pkl", ".ckpt", ".npz", ".npy", ".png", ".jpg", ".jpeg",
                    ".tif", ".tiff", ".bmp", ".avi", ".mp4", ".mov", ".mat", ".zip", ".tar", ".gz",
                    ".csv", ".log", ".task"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def collect(root: Path) -> list[Path]:
    """Files to bundle, relative to root. Raises if a required file is missing or a forbidden folder
    would be included."""
    root = Path(root)
    files: list[Path] = []
    for rel in INCLUDE_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"required file missing: {rel}")
        files.append(p)
    for rel in INCLUDE_DIRS:
        base = root / rel
        if not base.is_dir():
            raise FileNotFoundError(f"required folder missing: {rel}")
        for p in sorted(base.rglob("*")):
            if p.is_dir():
                continue
            parts = p.relative_to(root).parts
            if any(part in EXCLUDE_NAMES for part in parts):
                continue
            if p.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            files.append(p)
    seen = set()
    for p in files:
        rel = p.relative_to(root)
        if rel.parts[0] in FORBIDDEN_TOP:
            raise ValueError(f"refusing to bundle {rel.as_posix()} (forbidden folder)")
        if rel.as_posix() in seen:
            raise ValueError(f"duplicate entry {rel.as_posix()}")
        seen.add(rel.as_posix())
    return files


def build(root: Path, out_zip: Path) -> dict:
    root, out_zip = Path(root), Path(out_zip)
    files = collect(root)
    entries = []
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(root).as_posix()
            z.write(p, arcname=rel)
            entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": _sha256(p)})
        manifest = {"built": datetime.now().isoformat(timespec="seconds"), "files": len(entries),
                    "bytes": sum(e["bytes"] for e in entries), "entries": entries}
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "colab" / "build" / "had_code.zip"))
    a = ap.parse_args(argv)
    m = build(Path(a.root), Path(a.out))
    print(f"wrote {a.out}: {m['files']} files, {m['bytes'] / 1e6:.2f} MB uncompressed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
