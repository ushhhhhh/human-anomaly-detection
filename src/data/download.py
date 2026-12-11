"""Download helpers for datasets that have a public, official direct link.

Only UCSD Ped1/Ped2 qualify: the authors (SVCL, UC San Diego) publish one
archive with both subsets. Every other dataset needs a manual download from
its official page (see datasets/README.md).

Safety:
  * one hard-coded official URL - nothing else is ever fetched;
  * the downloaded size must equal the server's Content-Length;
  * the SHA-256 is computed and written next to the archive (the authors do
    not publish a checksum, so it is recorded for provenance, not compared);
  * extraction accepts only regular files/dirs under `UCSDpedN/` and rejects
    absolute paths, `..`, links and device files (path-traversal guard).
The archive and extracted frames live under datasets/, which is git-ignored.
"""
from __future__ import annotations

import hashlib
import logging
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

logger = logging.getLogger("had")

UCSD_URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"
UCSD_ARCHIVE = "UCSD_Anomaly_Dataset.tar.gz"
_CHUNK = 1 << 20


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = r.headers.get("Content-Length")
    if not size:
        raise IOError(f"Server did not report a size for {url}")
    return int(size)


def download_file(url: str, dest: Path) -> Path:
    """Download `url` to `dest`, resuming a partial `.part` file if present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = _remote_size(url)
    if dest.exists() and dest.stat().st_size == total:
        logger.info("Archive already downloaded: %s", dest)
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:          # server ignored the range: restart
            have = 0
        mode = "ab" if have else "wb"
        with open(part, mode) as fh:
            done, last_pct = have, -1
            while chunk := r.read(_CHUNK):
                fh.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total)
                if pct != last_pct and pct % 5 == 0:
                    logger.info("  %3d%%  (%d / %d MB)", pct, done >> 20, total >> 20)
                    last_pct = pct
    got = part.stat().st_size
    if got != total:
        raise IOError(f"Incomplete download: {got} of {total} bytes (run the command again to resume)")
    part.replace(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _safe_members(tar: tarfile.TarFile, subset: str):
    for m in tar:
        p = PurePosixPath(m.name)
        if p.is_absolute() or ".." in p.parts:
            raise IOError(f"Unsafe path in archive: {m.name}")
        if subset not in p.parts:
            continue
        if not (m.isfile() or m.isdir()):
            logger.warning("Skipping non-regular archive entry %s", m.name)
            continue
        # macOS resource-fork files (._*) are not frames
        if p.name.startswith("._"):
            continue
        yield m


def extract_subset(archive: Path, out_dir: Path, subset: str) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive, "r:gz") as tar:
        for m in _safe_members(tar, subset):
            # keep the path from the subset folder down, dropping wrapper folders
            parts = PurePosixPath(m.name).parts
            rel = PurePosixPath(*parts[parts.index(subset):])
            target = (out_dir / rel).resolve()
            if out_dir.resolve() not in target.parents and target != out_dir.resolve():
                raise IOError(f"Unsafe extraction target: {target}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            with open(target, "wb") as fh:
                while chunk := src.read(_CHUNK):
                    fh.write(chunk)
            n += 1
    return n


def download_ucsd(cfg: dict, key: str, keep_archive: bool = True) -> Path:
    """Fetch the official UCSD archive and extract UCSDped1 or UCSDped2 into the
    configured dataset root. Returns the extracted subset folder."""
    from src.utils import resolve_path
    if key not in ("ucsd_ped1", "ucsd_ped2"):
        raise ValueError(f"No automatic download for '{key}'; see datasets/README.md")
    subset = "UCSDped1" if key == "ucsd_ped1" else "UCSDped2"
    root = resolve_path(cfg["datasets"][key]["root"])
    archive = download_file(UCSD_URL, root / "_download" / UCSD_ARCHIVE)
    digest = sha256(archive)
    (archive.parent / (UCSD_ARCHIVE + ".sha256")).write_text(f"{digest}  {UCSD_ARCHIVE}\n", encoding="utf-8")
    logger.info("SHA-256 %s", digest)
    n = extract_subset(archive, root, subset)
    logger.info("Extracted %d files to %s", n, root / subset)
    if not keep_archive:
        archive.unlink()
    return root / subset
