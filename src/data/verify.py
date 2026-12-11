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
Avenue: 16/21 videos, every frame decodable, decoded frame counts, one
volLabel .mat per test video with one label per decoded frame, no file
shared between train and test.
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


# ======================================================================
# CUHK Avenue (videos + per-frame pixel masks)
# ======================================================================
AVENUE_EXPECTED = {"train": 16, "test": 21, "train_frames": 15328, "test_frames": 15324}


def _video_report(path: Path) -> dict:
    """Decode every frame (the container's frame count is not always exact)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False, "n_frames": 0}
    meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n, shape = 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        shape = shape or fr.shape
        n += 1
    cap.release()
    return {"opened": True, "n_frames": n, "container_frames": meta, "fps": round(fps, 2),
            "shape": str(shape), "md5": hashlib.md5(path.read_bytes()).hexdigest()}


def verify_avenue(cfg: dict, key: str = "avenue") -> dict:
    from src.data.dataset_loader import _find_dir, _videos_in
    adapter = get_adapter(key, cfg)
    problems, notes = [], []
    rep: dict = {"dataset": key, "root": _rel(adapter.root), "available": adapter.is_available()}
    if not rep["available"]:
        rep["problems"] = [adapter.missing_message()]
        return rep
    dirs = {"train": _find_dir(adapter.root, "training_videos"),
            "test": _find_dir(adapter.root, "testing_videos")}
    mask_dir = _find_dir(adapter.root, "testing_label_mask")
    rep["folders"] = {k: _rel(v) for k, v in dirs.items()} | {"labels": _rel(mask_dir) if mask_dir else None}
    for split, d in dirs.items():
        vids = _videos_in(d)
        if len(vids) != AVENUE_EXPECTED[split]:
            problems.append(f"{split}: expected {AVENUE_EXPECTED[split]} videos, found {len(vids)}")
        per = {p.stem: _video_report(p) for p in vids}
        for v, r in per.items():
            if not r["opened"] or r["n_frames"] == 0:
                problems.append(f"{split}/{v}: cannot be decoded")
            elif r["container_frames"] != r["n_frames"]:
                notes.append(f"{split}/{v}: container says {r['container_frames']} frames, "
                             f"{r['n_frames']} decoded (decoded count is used)")
        total = sum(r["n_frames"] for r in per.values())
        if total != AVENUE_EXPECTED[f"{split}_frames"]:
            notes.append(f"{split}: {total} decoded frames vs {AVENUE_EXPECTED[f'{split}_frames']} "
                         f"stated on the official page")
        rep[split] = {"n_videos": len(vids), "n_frames": total, "videos": per}
    shapes = Counter(r["shape"] for sp in ("train", "test") for r in rep[sp]["videos"].values())
    rep["frame_shapes"] = dict(shapes)
    shared = ({r["md5"] for r in rep["train"]["videos"].values()} &
              {r["md5"] for r in rep["test"]["videos"].values()})
    rep["train_test_identical_files"] = len(shared)
    if shared:
        problems.append(f"{len(shared)} video files are identical between train and test")

    # ---- ground truth: one volLabel .mat per test video ----------------
    gt = {"clips": {}}
    for v, r in rep["test"]["videos"].items():
        f = mask_dir / f"{int(v)}_label.mat" if mask_dir else None
        if not f or not f.exists():
            problems.append(f"test/{v}: label file {int(v)}_label.mat missing")
            continue
        try:
            lab = ann.parse_avenue_mat(f)
        except Exception as exc:  # noqa: BLE001 - report every bad file
            problems.append(f"test/{v}: cannot parse {f.name}: {exc}")
            continue
        entry = {"label_frames": int(len(lab)), "video_frames": r["n_frames"],
                 "n_anomalous": int(lab.sum()),
                 "intervals_0based": [list(x) for x in ann.labels_to_intervals(lab)]}
        if len(lab) != r["n_frames"]:
            problems.append(f"test/{v}: {len(lab)} labels for {r['n_frames']} decoded frames")
        gt["clips"][v] = entry
    gt["n_anomalous_frames"] = sum(c["n_anomalous"] for c in gt["clips"].values())
    gt["n_events"] = sum(len(c["intervals_0based"]) for c in gt["clips"].values())
    gt["n_fully_normal_test_videos"] = sum(1 for c in gt["clips"].values() if c["n_anomalous"] == 0)
    rep["ground_truth"] = gt

    tr, te = adapter.train_videos(), adapter.test_videos()
    rep["adapter"] = {"train": len(tr), "test": len(te),
                      "train_video_labels": sorted({v.video_label for v in tr}),
                      "test_annotation_types": sorted({v.annotation_type for v in te})}
    if [v.video_id for v in tr] != list(rep["train"]["videos"]):
        problems.append("adapter train videos differ from the files on disk")
    if [v.video_id for v in te] != list(rep["test"]["videos"]):
        problems.append("adapter test videos differ from the files on disk")
    rep["problems"], rep["notes"] = problems, notes
    rep["ok"] = not problems
    return rep


def _md_avenue(rep: dict) -> str:
    if not rep.get("available"):
        return f"# Dataset verification: avenue\n\nNOT AVAILABLE\n\n```\n{rep['problems'][0]}\n```\n"
    g = rep["ground_truth"]
    n_test = rep["test"]["n_frames"]
    lines = ["# Dataset verification: avenue\n",
             f"- Result: **{'PASS' if rep['ok'] else 'FAIL'}**",
             f"- Folders: {rep['folders']}",
             f"- Train: {rep['train']['n_videos']} videos, {rep['train']['n_frames']} decoded frames (normal by protocol)",
             f"- Test: {rep['test']['n_videos']} videos, {n_test} decoded frames, {g['n_anomalous_frames']} anomalous "
             f"({g['n_anomalous_frames'] / max(n_test, 1):.1%}), {g['n_events']} contiguous anomalous segments",
             f"- Fully normal test videos: {g['n_fully_normal_test_videos']}",
             f"- Frame size: {rep['frame_shapes']}",
             f"- Identical video files shared by train and test: {rep['train_test_identical_files']}",
             f"- Loader: {rep['adapter']['train']} train / {rep['adapter']['test']} test videos\n",
             "## Test videos\n", "| video | frames | labels | anomalous | anomalous segments (0-based) |",
             "|---|---|---|---|---|"]
    for v, c in g["clips"].items():
        lines.append(f"| {v} | {c['video_frames']} | {c['label_frames']} | {c['n_anomalous']} | "
                     f"{c['intervals_0based']} |")
    lines += ["\n## Training videos\n", "| video | frames | fps |", "|---|---|---|"]
    lines += [f"| {v} | {r['n_frames']} | {r.get('fps')} |" for v, r in rep["train"]["videos"].items()]
    lines += ["\n## Problems\n"] + ([f"- {p}" for p in rep["problems"]] or ["- none"])
    lines += ["\n## Notes\n"] + ([f"- {n}" for n in rep["notes"]] or ["- none"])
    return "\n".join(lines) + "\n"


def verify_and_save(cfg: dict, key: str) -> dict:
    if key == "avenue":
        rep, md = verify_avenue(cfg, key), _md_avenue
    elif key in EXPECTED:
        rep, md = verify_ucsd(cfg, key), _md
    else:
        raise ValueError(f"verify-dataset supports {sorted(EXPECTED) + ['avenue']}")
    d = output_dir(cfg, "metrics", "dataset_verification")
    save_json(rep, d / f"{key}.json")
    (d / f"{key}.md").write_text(md(rep), encoding="utf-8")
    return rep
