"""Download helpers for datasets that have a public, official direct link.

Supported (official author pages only):
  * UCSD Ped1/Ped2 - SVCL, UC San Diego: one archive with both subsets
  * CUHK Avenue    - CUHK (Lu, Shi, Jia, ICCV 2013): videos + ground truth zips
Every other dataset needs a manual download from its official page (see
datasets/README.md).

Safety:
  * hard-coded official URLs only - nothing else is ever fetched;
  * the downloaded size must equal the server's Content-Length;
  * the SHA-256 is computed and written next to the archive (the authors do
    not publish a checksum, so it is recorded for provenance, not compared);
  * extraction rejects absolute paths, `..`, links and device files
    (path-traversal guard); UCSD extraction keeps only `UCSDpedN/`.
The archive and extracted frames live under datasets/, which is git-ignored.
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
import ssl
import subprocess
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

logger = logging.getLogger("had")

UCSD_URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"
UCSD_ARCHIVE = "UCSD_Anomaly_Dataset.tar.gz"
AVENUE_BASE = "https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/"
AVENUE_ARCHIVES = ("Avenue_Dataset.zip", "ground_truth_demo.zip")
_CHUNK = 1 << 20


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = r.headers.get("Content-Length")
    if not size:
        raise IOError(f"Server did not report a size for {url}")
    return int(size)


def _is_cert_error(exc: Exception) -> bool:
    return isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)


def _curl_download(url: str, dest: Path) -> Path:
    """Fallback for HTTPS servers that omit their intermediate certificate
    (e.g. the CUHK Avenue page): Python cannot build the chain, the OS
    verifier (curl/Schannel on Windows, which fetches missing intermediates)
    can. Certificate verification stays ON - curl verifies by default and no
    insecure flag is ever passed."""
    curl = shutil.which("curl")
    if not curl:
        raise IOError(f"TLS certificate of {url} cannot be verified by Python and curl is not "
                      f"available; download it manually from the official page.")
    head = subprocess.run([curl, "-sSIL", "--fail", url], capture_output=True, text=True, check=True).stdout
    sizes = re.findall(r"(?im)^content-length:\s*(\d+)", head)
    if not sizes:
        raise IOError(f"Server did not report a size for {url}")
    total = int(sizes[-1])
    if dest.exists() and dest.stat().st_size == total:
        logger.info("Archive already downloaded: %s", dest)
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading with curl (OS certificate verification): %s (%d MB)", url, total >> 20)
    subprocess.run([curl, "-sS", "--fail", "-L", "-C", "-", "-o", str(part), url], check=True)
    got = part.stat().st_size
    if got != total:
        raise IOError(f"Incomplete download: {got} of {total} bytes (run the command again to resume)")
    part.replace(dest)
    return dest


def download_file(url: str, dest: Path) -> Path:
    """Download `url` to `dest`, resuming a partial `.part` file if present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        total = _remote_size(url)
    except urllib.error.URLError as exc:
        if _is_cert_error(exc):
            return _curl_download(url, dest)
        raise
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


def extract_zip_safe(archive: Path, out_dir: Path) -> int:
    """Extract every regular file of a zip, refusing paths that escape out_dir.
    macOS metadata (__MACOSX/, ._*) is skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    n = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            p = PurePosixPath(info.filename.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
                raise IOError(f"Unsafe path in archive: {info.filename}")
            if "__MACOSX" in p.parts or p.name.startswith("._"):
                continue
            # symlinks are stored with unix mode S_IFLNK in the high bits
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                logger.warning("Skipping link %s", info.filename)
                continue
            target = (out_dir / p).resolve()
            if root not in target.parents:
                raise IOError(f"Unsafe extraction target: {target}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as fh:
                while chunk := src.read(_CHUNK):
                    fh.write(chunk)
            n += 1
    return n


def download_avenue(cfg: dict, keep_archive: bool = True) -> Path:
    """Fetch the official Avenue videos and ground truth into the dataset root."""
    from src.utils import resolve_path
    root = resolve_path(cfg["datasets"]["avenue"]["root"])
    sums = []
    for name in AVENUE_ARCHIVES:
        archive = download_file(AVENUE_BASE + name, root / "_download" / name)
        digest = sha256(archive)
        sums.append(f"{digest}  {name}")
        logger.info("SHA-256 %s  %s", digest, name)
        n = extract_zip_safe(archive, root)
        logger.info("Extracted %d files from %s", n, name)
        if not keep_archive:
            archive.unlink()
    (root / "_download" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return root


def download_dataset(cfg: dict, key: str, keep_archive: bool = True) -> Path:
    if key in ("ucsd_ped1", "ucsd_ped2"):
        return download_ucsd(cfg, key, keep_archive)
    if key == "avenue":
        return download_avenue(cfg, keep_archive)
    raise ValueError(f"No automatic download for '{key}'; see datasets/README.md")
