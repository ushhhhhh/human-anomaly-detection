"""Inventory, validation and training-readiness for labelled video folders.

Read-only with respect to the videos: it never moves, renames, edits or deletes them.
Folder names are treated as provisional labels. Each clip still needs a manual
`label_verified` = yes before it can be used.

Commands (run from the project root):
    python -m experiments.dataset_inventory.inventory scan        # discover, probe, hash -> manifest + report
    python -m experiments.dataset_inventory.inventory split       # propose a source-grouped train/val/test split
    python -m experiments.dataset_inventory.inventory readiness   # is there enough verified, rights-cleared data?

Manual columns (source, licence, rights_status, person_or_source_id, label_verified,
label_note, split, notes) are kept across rescans, so you can add videos at any time
and run `scan` again.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "video_datasets.yaml"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".m4v", ".mpg", ".mpeg", ".3gp"}
IGNORED_NAMES = {"desktop.ini", "thumbs.db"}

MANUAL_COLS = ["source", "licence", "rights_status", "person_or_source_id", "label_verified", "label_note", "split", "notes"]
GENERATED_COLS = [
    "folder", "label", "role", "validation_status", "validation_issues", "duplicate_of", "proposed_split",
    "duration_s", "frames_declared", "frames_decoded", "fps", "width", "height", "codec", "size_bytes",
    "sha256", "present", "first_seen", "last_seen",
]
COLUMNS = ["relative_path"] + MANUAL_COLS + GENERATED_COLS

MANUAL_DEFAULTS = {"source": "", "licence": "", "rights_status": "unknown", "person_or_source_id": "",
                   "label_verified": "", "label_note": "", "split": "", "notes": ""}


# ----------------------------------------------------------------- configuration
def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = Path(os.environ.get("HAD_VIDEO_ROOT") or cfg["video_root"])
    if not root.is_absolute():
        root = ROOT / root
    cfg["_video_root"] = root.resolve()
    cfg["_manifest"] = ROOT / cfg["manifest"]
    cfg["_report"] = ROOT / cfg["report"]
    cfg["categories"] = {k.lower(): v for k, v in cfg["categories"].items()}
    return cfg


# ----------------------------------------------------------------- discovery
def discover(video_root: Path, categories: dict) -> tuple[list[tuple[str, Path]], list[str], list[str]]:
    """Return (videos as (folder, path), non-video files, configured folders that are missing)."""
    videos, other, missing = [], [], []
    subdirs = {p.name.lower(): p for p in video_root.iterdir() if p.is_dir()} if video_root.is_dir() else {}
    for folder in categories:
        d = subdirs.get(folder)
        if d is None:
            missing.append(folder)
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.name.lower() in IGNORED_NAMES or p.name.startswith("."):
                continue
            if p.suffix.lower() in VIDEO_EXT:
                videos.append((folder, p))
            else:
                other.append(rel(p, video_root))
    return videos, other, missing


def unlisted_folders(video_root: Path, categories: dict, project_name: str) -> dict[str, int]:
    """Folders next to the videos that are not in the config: name -> number of video files (not used)."""
    out = {}
    if not video_root.is_dir():
        return out
    for p in sorted(video_root.iterdir()):
        if not p.is_dir() or p.name.lower() in categories or p.name.startswith(".") or p.name == project_name:
            continue
        n = sum(1 for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT)
        if n:
            out[p.name] = n
    return out


def rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


# ----------------------------------------------------------------- probing
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fourcc(value: float) -> str:
    v = int(value)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    s = "".join(c for c in s if c.isprintable()).strip()
    return s or "unknown"


def probe(path: Path) -> dict:
    """Open and fully decode a clip. Returns metadata or {'error': ...}."""
    import cv2

    if path.stat().st_size == 0:
        return {"error": "empty file (0 bytes)"}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {"error": "cannot be opened by OpenCV (corrupt or unsupported codec)"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    codec = _fourcc(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    decoded = 0
    while True:  # full decode: catches truncated or corrupt files that open but fail mid-stream
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    info = {"fps": round(fps, 3), "frames_declared": declared, "frames_decoded": decoded,
            "width": width, "height": height, "codec": codec}
    if fps > 0 and decoded > 0:
        info["duration_s"] = round(decoded / fps, 2)
    elif fps > 0 and declared > 0:
        info["duration_s"] = round(declared / fps, 2)
    else:
        info["duration_s"] = 0.0
    return info


# ----------------------------------------------------------------- validation
def validate(info: dict, cfg_val: dict, duplicate_of: str) -> tuple[str, str]:
    """Return (validation_status, issues). status is error / needs_review / ok."""
    errors, warnings = [], []
    if "error" in info:
        errors.append(info["error"])
    else:
        dec, dec_decl = info["frames_decoded"], info["frames_declared"]
        if dec == 0:
            errors.append("no frames could be decoded")
        elif dec_decl and dec < cfg_val["min_decoded_share"] * dec_decl:
            errors.append(f"truncated or corrupt: decoded {dec} of {dec_decl} declared frames")
        dur = info["duration_s"]
        if dur < cfg_val["error_below_s"]:
            errors.append(f"shorter than {cfg_val['error_below_s']} s")
        elif dur < cfg_val["min_duration_s"]:
            warnings.append(f"short clip ({dur:.1f} s, below {cfg_val['min_duration_s']} s)")
        short_side = min(info["width"], info["height"])
        if short_side and short_side < cfg_val["min_short_side_px"]:
            warnings.append(f"low resolution ({info['width']}x{info['height']})")
    if duplicate_of:
        warnings.append(f"exact duplicate of {duplicate_of}")
    status = "error" if errors else ("needs_review" if warnings else "ok")
    return status, "; ".join(errors + warnings)


# ----------------------------------------------------------------- manifest
def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["relative_path"]: r for r in csv.DictReader(fh) if r.get("relative_path")}


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    tmp.replace(path)


def scan(cfg: dict, now: str | None = None) -> list[dict]:
    """Discover, probe and hash every configured video; keep manual columns; write manifest."""
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    video_root, categories = cfg["_video_root"], cfg["categories"]
    old = read_manifest(cfg["_manifest"])
    found, _, _ = discover(video_root, categories)

    records, first_hash_owner = [], {}
    for folder, path in found:
        r = rel(path, video_root)
        info = probe(path)
        digest = sha256(path)
        rec = {"relative_path": r, "folder": folder, "label": categories[folder]["label"],
               "role": categories[folder]["role"], "size_bytes": path.stat().st_size, "sha256": digest,
               "present": "yes"}
        rec.update({k: info.get(k, "") for k in ["duration_s", "frames_declared", "frames_decoded", "fps",
                                                  "width", "height", "codec"]})
        rec["_info"] = info
        rec["_hash"] = digest
        records.append(rec)

    # exact duplicates: the first path in sorted order is the original, the others point to it
    for rec in sorted(records, key=lambda x: x["relative_path"]):
        first_hash_owner.setdefault(rec["_hash"], rec["relative_path"])
    out = []
    for rec in records:
        owner = first_hash_owner[rec["_hash"]]
        dup_of = owner if owner != rec["relative_path"] else ""
        status, issues = validate(rec.pop("_info"), cfg["validation"], dup_of)
        rec.pop("_hash")
        rec.update({"validation_status": status, "validation_issues": issues, "duplicate_of": dup_of})
        prev = old.get(rec["relative_path"], {})
        merged = dict(MANUAL_DEFAULTS)
        merged.update({k: prev.get(k, "") for k in MANUAL_COLS if prev.get(k, "") != ""})
        merged.update(rec)
        merged["first_seen"] = prev.get("first_seen") or now
        merged["last_seen"] = now
        merged["proposed_split"] = prev.get("proposed_split", "")
        out.append(merged)

    # files that were in the manifest but are no longer on disk: keep the row, mark missing
    found_keys = {r["relative_path"] for r in out}
    for key, prev in old.items():
        if key in found_keys:
            continue
        gone = dict(prev)
        gone.update({"present": "no", "validation_status": "missing",
                     "validation_issues": "file not found on the last scan"})
        out.append(gone)

    out.sort(key=lambda r: (r.get("present") != "yes", r["relative_path"]))
    write_manifest(cfg["_manifest"], out)
    return out


def write_report(cfg: dict, rows: list[dict], other_files: list[str], missing_folders: list[str],
                 unlisted: dict[str, int]) -> None:
    lines = ["# Video dataset inventory", "",
             "Generated by `python -m experiments.dataset_inventory.inventory scan`. Local only (datasets/ is git-ignored).",
             "Folder names are provisional labels. A clip is used for training only after `label_verified` is `yes`.", ""]
    present = [r for r in rows if r["present"] == "yes"]
    lines += ["## Counts per folder", "", "| folder | label | role | videos | ok | needs review | error | total duration (s) |",
              "|---|---|---|---|---|---|---|---|"]
    for folder, spec in cfg["categories"].items():
        group = [r for r in present if r["folder"] == folder]
        dur = sum(float(r["duration_s"] or 0) for r in group)
        cnt = Counter(r["validation_status"] for r in group)
        lines.append(f"| {folder} | {spec['label']} | {spec['role']} | {len(group)} | {cnt['ok']} | "
                     f"{cnt['needs_review']} | {cnt['error']} | {dur:.1f} |")
    lines += ["", f"Configured folders missing from the video root: {', '.join(missing_folders) or 'none'}.", ""]
    if unlisted:
        lines += ["## Folders with videos that are NOT configured (not used)", ""]
        lines += [f"- {name}: {n} video file(s)" for name, n in unlisted.items()] + [""]
    lines += ["## Per video", "",
              "| relative path | label | status | duration (s) | resolution | codec | label verified | rights | issues |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        res = f"{r['width']}x{r['height']}" if r["width"] else ""
        lines.append(f"| {r['relative_path']} | {r['label']} | {r['validation_status']} | {r['duration_s']} | {res} | "
                     f"{r['codec']} | {r['label_verified'] or 'no'} | {r['rights_status'] or 'unknown'} | "
                     f"{r['validation_issues']} |")
    lines += ["", "## Non-video files in the category folders (ignored)", ""]
    lines += [f"- {p}" for p in other_files] or ["- none"]
    cfg["_report"].parent.mkdir(parents=True, exist_ok=True)
    cfg["_report"].write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- split
def _eligible(r: dict) -> bool:
    return (r["present"] == "yes" and r["validation_status"] != "error"
            and r["label_verified"].strip().lower() == "yes")


def propose_split(rows: list[dict], cfg: dict) -> dict[str, int]:
    """Assign source groups to train/val/test. A group (person or source) always stays in one split.

    Without a person_or_source_id each clip is its own group, which can leak identity.
    Those groups are counted and reported. Writes `proposed_split`; manual `split` is never changed.
    """
    fractions = cfg["readiness"]["split_fractions"]
    rng = random.Random(cfg["readiness"]["seed"])
    for r in rows:
        r["proposed_split"] = ""
    eligible = [r for r in rows if _eligible(r)]
    groups = defaultdict(list)
    for r in eligible:
        key = r["person_or_source_id"].strip() or f"clip:{r['relative_path']}"
        groups[key].append(r)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k))
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # largest first, shuffled among equal sizes
    total = len(eligible)
    target = {s: fractions[s] * total for s in fractions}
    filled = {s: 0 for s in fractions}
    for k in keys:
        split = max(fractions, key=lambda s: target[s] - filled[s])
        filled[split] += len(groups[k])
        for r in groups[k]:
            r["proposed_split"] = split
    counts = Counter(r["proposed_split"] for r in eligible)
    return dict(counts)


def write_split_to_manifest(cfg: dict, rows: list[dict]) -> None:
    write_manifest(cfg["_manifest"], rows)


# ----------------------------------------------------------------- readiness
def readiness(rows: list[dict], cfg: dict) -> tuple[bool, list[str], dict]:
    """Return (ready, reasons, per-label table). Training stays blocked until every label passes."""
    gate = cfg["readiness"]
    labels = sorted({spec["label"] for spec in cfg["categories"].values()})
    table, reasons = {}, []
    for label in labels:
        group_rows = [r for r in rows if r["label"] == label and _eligible(r)]
        rights_ok = [r for r in group_rows if r["rights_status"].strip().lower() == "confirmed"]
        sources = {r["person_or_source_id"].strip() or f"clip:{r['relative_path']}" for r in rights_ok}
        split_sources = defaultdict(set)
        for r in rights_ok:
            if r["proposed_split"]:
                split_sources[r["proposed_split"]].add(r["person_or_source_id"].strip() or f"clip:{r['relative_path']}")
        entry = {"clips_all": sum(1 for r in rows if r["label"] == label and r["present"] == "yes"),
                 "eligible_label_verified": len(group_rows), "eligible_and_rights_confirmed": len(rights_ok),
                 "sources": len(sources),
                 "val_sources": len(split_sources["val"]), "test_sources": len(split_sources["test"])}
        table[label] = entry
        if entry["eligible_and_rights_confirmed"] < gate["min_eligible_clips_per_label"]:
            reasons.append(f"{label}: {entry['eligible_and_rights_confirmed']} verified, rights-confirmed clips "
                           f"(need {gate['min_eligible_clips_per_label']})")
        if entry["sources"] < gate["min_sources_per_label"]:
            reasons.append(f"{label}: {entry['sources']} distinct sources (need {gate['min_sources_per_label']})")
        for split in ("val", "test"):
            if entry[f"{split}_sources"] < gate["min_groups_per_eval_split_per_label"]:
                reasons.append(f"{label}: {entry[f'{split}_sources']} source group(s) in {split} "
                               f"(need {gate['min_groups_per_eval_split_per_label']})")
    return (not reasons), reasons, table


# ----------------------------------------------------------------- CLI
def _print_table(rows: list[dict]) -> None:
    present = [r for r in rows if r["present"] == "yes"]
    print(f"{'folder':<10}{'label':<10}{'videos':>7}{'ok':>5}{'review':>8}{'error':>7}{'minutes':>9}")
    for folder in sorted({r["folder"] for r in present}):
        g = [r for r in present if r["folder"] == folder]
        c = Counter(r["validation_status"] for r in g)
        mins = sum(float(r["duration_s"] or 0) for r in g) / 60
        print(f"{folder:<10}{g[0]['label']:<10}{len(g):>7}{c['ok']:>5}{c['needs_review']:>8}{c['error']:>7}{mins:>9.1f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["scan", "split", "readiness"])
    args = ap.parse_args(argv)
    cfg = load_config()
    if not cfg["_video_root"].is_dir():
        print(f"Video root not found. Set HAD_VIDEO_ROOT or edit configs/video_datasets.yaml (video_root).")
        return 2

    if args.command == "scan":
        rows = scan(cfg)
        _, other, missing = discover(cfg["_video_root"], cfg["categories"])
        unlisted = unlisted_folders(cfg["_video_root"], cfg["categories"], ROOT.name)
        write_report(cfg, rows, other, missing, unlisted)
        _print_table(rows)
        for name in missing:
            print(f"configured folder not found: {name}")
        for name, n in unlisted.items():
            print(f"unlisted folder with {n} video(s), not used: {name}")
        print(f"manifest: {cfg['manifest']}  report: {cfg['report']}")
        return 0

    rows = list(read_manifest(cfg["_manifest"]).values())
    if not rows:
        print("No manifest yet. Run: python -m experiments.dataset_inventory.inventory scan")
        return 1
    if args.command == "split":
        counts = propose_split(rows, cfg)
        write_split_to_manifest(cfg, rows)
        print(f"proposed split of eligible clips (label_verified=yes, not error): {counts or 'none eligible'}")
        return 0

    ready, reasons, table = readiness(rows, cfg)
    for label, e in table.items():
        print(f"{label:<8} clips={e['clips_all']:<3} verified={e['eligible_label_verified']:<3} "
              f"rights_confirmed={e['eligible_and_rights_confirmed']:<3} sources={e['sources']:<3} "
              f"val_sources={e['val_sources']} test_sources={e['test_sources']}")
    print("READY for training" if ready else "NOT ready for training:")
    for reason in reasons:
        print(f"  - {reason}")
    return 0 if ready else 3


if __name__ == "__main__":
    sys.exit(main())
