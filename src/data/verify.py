"""Structural verification of the UCSD Ped1/Ped2 data on disk.

    python main.py verify-dataset --dataset ucsd_ped2

Checks (nothing is modified):
  * expected number of Train/Test clips (Ped1: 34/36, Ped2: 16/12)
  * every frame is a readable image; frame files are numbered 001..N without gaps
  * all frames share one size and one pixel type
  * the UCSDpedN.m file has one entry per test clip and every range lies
    inside its clip
  * where TestXXX_gt/ pixel masks exist, the frame labels they imply are
    compared with the .m ranges (agreement is reported, not enforced)
  * training and test clips share no frame file (content hash)
  * the adapter used by the experiments returns the same clips
Writes outputs/metrics/dataset_verification/<dataset>.json and .md.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.data import annotations as ann
from src.data.dataset_loader import get_adapter
from src.data.preprocessing import IMAGE_EXTS
from src.utils import PROJECT_ROOT, output_dir, save_json

EXPECTED = {"ucsd_ped1": {"train": 34, "test": 36}, "ucsd_ped2": {"train": 16, "test": 12}}


def _rel(p: Path) -> str:
    """Project-relative path, so reports do not leak the local user folder."""
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(p).name


def _frames(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def _clip_report(folder: Path) -> dict:
    import cv2
    files = _frames(folder)
    nums = [int(m.group()) for p in files if (m := re.search(r"\d+", p.stem))]
    gaps = sorted(set(range(1, len(files) + 1)) - set(nums))
    shapes, dtypes, unreadable, hashes = Counter(), Counter(), [], {}
    for f in files:
        raw = f.read_bytes()
        hashes[hashlib.md5(raw).hexdigest()] = f
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            unreadable.append(f.name)
            continue
        shapes[str(img.shape)] += 1
        dtypes[str(img.dtype)] += 1
    others = sorted(p.name for p in folder.iterdir() if p.is_file() and p not in files)
    return {"n_frames": len(files), "extensions": sorted({p.suffix.lower() for p in files}),
            "shapes": dict(shapes), "dtypes": dict(dtypes), "unreadable": unreadable,
            "missing_numbers": gaps, "other_files": others, "_hashes": hashes}


def verify_ucsd(cfg: dict, key: str) -> dict:
    adapter = get_adapter(key, cfg)
    problems: list[str] = []
    notes: list[str] = []
    rep: dict = {"dataset": key, "root": _rel(adapter.root), "available": adapter.is_available()}
    if not rep["available"]:
        rep["problems"] = [adapter.missing_message()]
        return rep
    base = adapter._base()
    rep["base"] = _rel(base)
    exp = EXPECTED[key]
    hashes = {"train": {}, "test": {}}
    for split, prefix in (("train", "Train"), ("test", "Test")):
        clips = adapter._clips(base / prefix, prefix)
        if len(clips) != exp[split]:
            problems.append(f"{split}: expected {exp[split]} clips, found {len(clips)}")
        per = {}
        for c in clips:
            r = _clip_report(c)
            hashes[split].update(r.pop("_hashes"))
            per[c.name] = r
            if r["n_frames"] == 0:
                problems.append(f"{c.name}: no frames")
            if r["unreadable"]:
                problems.append(f"{c.name}: unreadable frames {r['unreadable'][:5]}")
            if r["missing_numbers"]:
                problems.append(f"{c.name}: frame numbers missing {r['missing_numbers'][:5]}")
            if r["other_files"]:
                notes.append(f"{c.name}: non-frame files ignored by the loader: {r['other_files'][:5]}")
        rep[split] = {"n_clips": len(clips), "n_frames": sum(v["n_frames"] for v in per.values()),
                      "clips": per}
    shapes = Counter(s for sp in ("train", "test") for v in rep[sp]["clips"].values() for s in v["shapes"])
    dtypes = Counter(d for sp in ("train", "test") for v in rep[sp]["clips"].values() for d in v["dtypes"])
    rep["frame_shapes"], rep["frame_dtypes"] = dict(shapes), dict(dtypes)
    if len(shapes) > 1:
        problems.append(f"frames have several sizes: {dict(shapes)}")

    # ---- leakage: identical files in train and test --------------------
    shared = set(hashes["train"]) & set(hashes["test"])
    rep["train_test_identical_files"] = len(shared)
    if shared:
        problems.append(f"{len(shared)} frame files are byte-identical between train and test")

    # ---- ground truth --------------------------------------------------
    test_dir = base / "Test"
    m_files = sorted(test_dir.glob("UCSDped*.m"))
    gt = {"m_file": _rel(m_files[0]) if m_files else None, "clips": {}}
    if not m_files:
        problems.append("UCSDpedN.m ground-truth file not found in Test/")
    else:
        ranges = ann.parse_ucsd_m_file(m_files[0])
        gt["n_entries"] = len(ranges)
        if len(ranges) != rep["test"]["n_clips"]:
            problems.append(f".m file has {len(ranges)} entries for {rep['test']['n_clips']} test clips")
        for i, (name, info) in enumerate(rep["test"]["clips"].items()):
            n = info["n_frames"]
            iv = ranges[i] if i < len(ranges) else []
            lab = ann.intervals_to_labels(iv, n)
            out_of_range = [x for x in iv if x[0] < 0 or x[1] >= n or x[1] < x[0]]
            if out_of_range:
                problems.append(f"{name}: GT range outside clip (n={n}): {out_of_range}")
            entry = {"intervals_0based": [list(x) for x in iv], "n_frames": n,
                     "n_anomalous": int(lab.sum())}
            mdir = test_dir / f"{name}_gt"
            if mdir.is_dir():
                mlab = ann.ucsd_labels_from_masks(mdir)
                entry["mask_frames"] = int(len(mlab))
                if len(mlab) == n:
                    agree = int((mlab == lab).sum())
                    entry["mask_agreement"] = round(agree / n, 4)
                    entry["mask_n_anomalous"] = int(mlab.sum())
                    if agree != n:
                        notes.append(f"{name}: .m labels and pixel masks differ on {n - agree} of {n} "
                                     f"frames (.m is used for evaluation)")
                else:
                    notes.append(f"{name}: {len(mlab)} mask files for {n} frames")
            gt["clips"][name] = entry
        gt["n_anomalous_frames"] = sum(c["n_anomalous"] for c in gt["clips"].values())
        gt["n_normal_test_clips"] = sum(1 for c in gt["clips"].values() if c["n_anomalous"] == 0)
    rep["ground_truth"] = gt

    # ---- adapter agrees with what is on disk ---------------------------
    tr, te = adapter.train_videos(), adapter.test_videos()
    rep["adapter"] = {"train": len(tr), "test": len(te),
                      "train_annotation_types": sorted({v.annotation_type for v in tr}),
                      "train_video_labels": sorted({v.video_label for v in tr}),
                      "test_annotation_types": sorted({v.annotation_type for v in te})}
    if [v.video_id for v in tr] != list(rep["train"]["clips"]):
        problems.append("adapter train clips differ from the clips on disk")
    if [v.video_id for v in te] != list(rep["test"]["clips"]):
        problems.append("adapter test clips differ from the clips on disk")
    if any(v.video_label != 0 for v in tr):
        problems.append("a training video is not labelled normal")
    rep["problems"], rep["notes"] = problems, notes
    rep["ok"] = not problems
    return rep


def _md(rep: dict) -> str:
    if not rep.get("available"):
        return f"# Dataset verification: {rep['dataset']}\n\nNOT AVAILABLE\n\n```\n{rep['problems'][0]}\n```\n"
    g = rep["ground_truth"]
    lines = [f"# Dataset verification: {rep['dataset']}\n",
             f"- Result: **{'PASS' if rep['ok'] else 'FAIL'}**",
             f"- Location: `{Path(rep['base']).name}/` under the dataset root",
             f"- Train: {rep['train']['n_clips']} clips, {rep['train']['n_frames']} frames (all normal)",
             f"- Test: {rep['test']['n_clips']} clips, {rep['test']['n_frames']} frames, "
             f"{g.get('n_anomalous_frames', 'n/a')} anomalous per `{Path(g['m_file']).name if g['m_file'] else '-'}`",
             f"- Frame size / type: {rep['frame_shapes']} / {rep['frame_dtypes']}",
             f"- Byte-identical frames shared by train and test: {rep['train_test_identical_files']}",
             f"- Loader: {rep['adapter']['train']} train / {rep['adapter']['test']} test videos; "
             f"train labels {rep['adapter']['train_video_labels']} (0 = normal)\n",
             "## Test clips\n", "| clip | frames | GT ranges (0-based) | anomalous | mask agreement |",
             "|---|---|---|---|---|"]
    for name, c in g["clips"].items():
        lines.append(f"| {name} | {c['n_frames']} | {c['intervals_0based']} | {c['n_anomalous']} | "
                     f"{c.get('mask_agreement', 'no masks')} |")
    lines += ["\n## Training clips\n", "| clip | frames |", "|---|---|"]
    lines += [f"| {n} | {c['n_frames']} |" for n, c in rep["train"]["clips"].items()]
    lines += ["\n## Problems\n"] + ([f"- {p}" for p in rep["problems"]] or ["- none"])
    lines += ["\n## Notes\n"] + ([f"- {n}" for n in rep["notes"]] or ["- none"])
    return "\n".join(lines) + "\n"


def verify_and_save(cfg: dict, key: str) -> dict:
    if key not in EXPECTED:
        raise ValueError(f"verify-dataset supports {sorted(EXPECTED)}")
    rep = verify_ucsd(cfg, key)
    d = output_dir(cfg, "metrics", "dataset_verification")
    save_json(rep, d / f"{key}.json")
    (d / f"{key}.md").write_text(_md(rep), encoding="utf-8")
    return rep
