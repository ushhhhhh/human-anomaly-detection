"""EXPERIMENTAL activity-recognition pipeline (manual clip route).

Separate from the anomaly model and from Objectives 1-3. It classifies short
clips into labelled activity categories using a frozen, pretrained video
backbone (torchvision S3D, Kinetics-400) and a small supervised classifier.

Commands (run from the project root):
    python -m experiments.activity.pipeline status      # what is ready, what is missing
    python -m experiments.activity.pipeline validate    # format / duration / label / duplicate checks
    python -m experiments.activity.pipeline split       # video-level, creator-grouped train/val/test
    python -m experiments.activity.pipeline features    # frozen S3D features (needs approved weights)
    python -m experiments.activity.pipeline train       # trains, then evaluates on the TEST split;
                                                        # refuses to run unless the data is sufficient

Nothing here is wired into the anomaly model, the decision engine or alerts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "experiments" / "activity" / "manifest.csv"
VIDEO_DIR = ROOT / "datasets" / "activity" / "videos"
OUT_DIR = ROOT / "outputs" / "activity"

CATEGORIES = {
    "walking": "a person walking across the frame",
    "running": "a person running or jogging",
    "standing": "a person standing still, idle or talking in place",
    "sitting": "a person seated (desk, chair, sofa)",
    "boxing_sparring": "sports boxing or sparring with gloves (gym, ring) - NOT violence",
    "fighting": "a real physical fight or altercation (not sport, not acting out a sport)",
    "falling": "a person falling or slipping to the ground",
    "normal_interaction": "two or more people talking, shaking hands, or working together",
}
REQUIRED = ["filename", "category", "source_url", "creator"]
OPTIONAL = ["declared_duration_s", "width", "height", "licence_note", "download_date", "notes"]
MIN_DURATION_S = 4.0          # shorter clips cannot fill the 16-frame window with real motion
MAX_DURATION_S = 60.0         # longer clips are not used for this short-clip experiment
DURATION_TOLERANCE_S = 0.5
MIN_CLIPS_PER_CLASS = 5       # below this the experiment is reported as incomplete
MIN_TEST_PER_CLASS = 2        # below this a class's test metrics are not reported
SPLIT_FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
N_FRAMES = 16                 # S3D input window
SEED = 42


# ----------------------------------------------------------------- manifest + validation
def read_manifest(path: Path = MANIFEST) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if any((v or "").strip() for v in r.values())]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe(path: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"error": "cannot be opened as a video"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or frames <= 0:
        return {"error": "no usable frame rate or frame count"}
    return {"fps": round(fps, 3), "frames": frames, "duration_s": round(frames / fps, 2), "width": w, "height": h}


def validate(rows: list[dict], video_dir: Path = VIDEO_DIR) -> list[dict]:
    """One report row per manifest row. `ok` is True only when there are no errors."""
    report, seen_hash = [], {}
    for r in rows:
        issues, warnings = [], []
        name = (r.get("filename") or "").strip()
        cat = (r.get("category") or "").strip()
        rep = {"filename": name, "category": cat, "creator": (r.get("creator") or "").strip(),
               "source_url": (r.get("source_url") or "").strip()}
        for col in REQUIRED:
            if not (r.get(col) or "").strip():
                issues.append(f"missing {col}")
        if cat and cat not in CATEGORIES:
            issues.append(f"unknown category '{cat}'")
        path = video_dir / name if name else None
        if path is None or not path.is_file():
            issues.append("file not found in datasets/activity/videos")
        else:
            if path.suffix.lower() != ".mp4":
                issues.append("not an .mp4 file (convert or re-download as MP4)")
            info = probe(path)
            if "error" in info:
                issues.append(info["error"])
            else:
                rep.update(duration_s=info["duration_s"], width=info["width"], height=info["height"], fps=info["fps"])
                if info["duration_s"] < MIN_DURATION_S:
                    issues.append(f"too short ({info['duration_s']} s < {MIN_DURATION_S} s)")
                if info["duration_s"] > MAX_DURATION_S:
                    issues.append(f"too long ({info['duration_s']} s > {MAX_DURATION_S} s)")
                declared = (r.get("declared_duration_s") or "").strip()
                if declared:
                    try:
                        if abs(float(declared) - info["duration_s"]) > DURATION_TOLERANCE_S:
                            issues.append(f"declared duration {declared} s differs from {info['duration_s']} s")
                    except ValueError:
                        issues.append("declared_duration_s is not a number")
                if min(info["width"], info["height"]) < 240:
                    warnings.append("resolution below 240 px")
            digest = _sha256(path)
            rep["sha256"] = digest[:16]
            if digest in seen_hash:
                issues.append(f"exact duplicate of {seen_hash[digest]}")
            else:
                seen_hash[digest] = name
        rep.update(ok=not issues, issues="; ".join(issues), warnings="; ".join(warnings))
        report.append(rep)
    return report


def readiness(report: list[dict]) -> dict:
    """Per-class counts of valid clips and what is still missing for a valid experiment."""
    valid = [r for r in report if r["ok"]]
    counts = Counter(r["category"] for r in valid)
    missing = {c: max(0, MIN_CLIPS_PER_CLASS - counts.get(c, 0)) for c in CATEGORIES}
    missing = {c: n for c, n in missing.items() if n}
    return {"valid_clips": len(valid), "invalid_clips": len(report) - len(valid),
            "per_class": {c: counts.get(c, 0) for c in CATEGORIES}, "missing_per_class": missing,
            "ready": not missing}


# ----------------------------------------------------------------- video-level split
def split_videos(valid: list[dict], seed: int = SEED) -> dict[str, str]:
    """Assign each clip to train/val/test. All clips by the same creator go to the same
    split (creator leakage), and no clip is ever split across sets (frame leakage).
    Greedy: groups are placed where each class is furthest below its target share."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in valid:
        key = r["creator"].strip().lower() or r["filename"]
        groups[key].append(r)
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng.shuffle(order)
    order.sort(key=lambda kv: -len(kv[1]))
    per_class_total = Counter(r["category"] for r in valid)
    counts = {s: Counter() for s in SPLIT_FRACTIONS}
    out = {}
    for _, rows in order:
        def cost(s):
            return sum(counts[s][r["category"]] / max(1.0, per_class_total[r["category"]] * SPLIT_FRACTIONS[s])
                       for r in rows)
        best = min(SPLIT_FRACTIONS, key=lambda s: (cost(s), list(SPLIT_FRACTIONS).index(s)))
        for r in rows:
            out[r["filename"]] = best
            counts[best][r["category"]] += 1
    return out


def check_split(valid: list[dict], assign: dict[str, str]) -> dict:
    by_file = {r["filename"]: r for r in valid}
    creator_splits = defaultdict(set)
    for f, s in assign.items():
        creator_splits[by_file[f]["creator"].strip().lower() or f].add(s)
    per = {s: Counter() for s in SPLIT_FRACTIONS}
    for f, s in assign.items():
        per[s][by_file[f]["category"]] += 1
    return {"creator_in_two_splits": sum(1 for v in creator_splits.values() if len(v) > 1),
            "video_in_two_splits": 0,  # one assignment per filename by construction
            "per_split": {s: dict(per[s]) for s in SPLIT_FRACTIONS},
            "classes_missing_from_test": [c for c in CATEGORIES if per["test"][c] < MIN_TEST_PER_CLASS and
                                          per_class_total_of(valid, c) > 0]}


def per_class_total_of(valid, c):
    return sum(1 for r in valid if r["category"] == c)


# ----------------------------------------------------------------- features (frozen S3D)
def sample_indices(n_frames: int, k: int = N_FRAMES) -> list[int]:
    if n_frames <= 0:
        return []
    return [min(n_frames - 1, round(i * (n_frames - 1) / max(1, k - 1))) for i in range(k)]


def load_clip(path: Path, k: int = N_FRAMES, size: int = 224):
    """(T, H, W, 3) float32 in [0, 1]: k frames spread over the clip, short side resized, centre crop."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    idx = sample_indices(len(frames), k)
    out = []
    for i in idx:
        fr = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        h, w = fr.shape[:2]
        s = size / min(h, w)
        fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = fr.shape[:2]
        y, x = (h - size) // 2, (w - size) // 2
        out.append(fr[y:y + size, x:x + size])
    return np.stack(out).astype(np.float32) / 255.0


def s3d_extractor():
    """Frozen torchvision S3D (Kinetics-400). Needs the pretrained weights, which are NOT
    downloaded by this module: they are fetched only when `features` is run."""
    import torch
    from torchvision.models.video import S3D_Weights, s3d
    weights = S3D_Weights.KINETICS400_V1
    model = s3d(weights=weights).eval()
    model.classifier = torch.nn.Identity()          # 1024-d clip embedding
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)

    def run(clip):                                  # clip: (T,H,W,3) float32
        x = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0)
        x = (x - mean) / std
        with torch.inference_mode():
            return model(x)[0].numpy()
    return run


def extract_features(assign: dict[str, str], extractor, video_dir: Path, cache_dir: Path) -> dict[str, "object"]:
    import numpy as np
    cache_dir.mkdir(parents=True, exist_ok=True)
    feats = {}
    for f in sorted(assign):
        cp = cache_dir / (Path(f).stem + ".npy")
        if cp.exists():
            feats[f] = np.load(cp)
        else:
            feats[f] = np.asarray(extractor(load_clip(video_dir / f)), dtype=np.float32).reshape(-1)
            np.save(cp, feats[f])
    return feats


# ----------------------------------------------------------------- classifier + metrics
def train_head(X_tr, y_tr, X_va, y_va, seed: int = SEED):
    """Logistic regression on frozen features; C chosen on the VALIDATION split only."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_tr)
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed)
        clf.fit(sc.transform(X_tr), y_tr)
        f1 = f1_score(y_va, clf.predict(sc.transform(X_va)), average="macro", zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    return {"scaler": sc, "clf": best[2], "C": best[1], "val_macro_f1": round(float(best[0]), 4)}


def evaluate_split(y_true, y_pred, labels: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f.mean()), 4),
            "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                              "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(labels)},
            "confusion_matrix": {"labels": labels, "rows_true_cols_pred": cm.tolist()},
            "n": len(y_true)}


# ----------------------------------------------------------------- CLI
def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cmd_status(args) -> int:
    rows = read_manifest(args.manifest)
    rep = validate(rows, args.video_dir) if rows else []
    rd = readiness(rep)
    print(f"manifest rows: {len(rows)}   valid clips: {rd['valid_clips']}   invalid: {rd['invalid_clips']}")
    for c, desc in CATEGORIES.items():
        print(f"  {c:20s} {rd['per_class'][c]:3d} valid   ({desc})")
    if rd["ready"]:
        print("READY: every category has enough clips. Run split, features, train, evaluate.")
    else:
        print("INCOMPLETE: clips still needed per category: "
              + ", ".join(f"{c} +{n}" for c, n in rd["missing_per_class"].items()))
    return 0


def cmd_validate(args) -> int:
    rows = read_manifest(args.manifest)
    if not rows:
        print(f"No rows in {args.manifest}. Add clips to the manifest first (see experiments/activity/README.md).")
        return 1
    rep = validate(rows, args.video_dir)
    _write_csv(args.out / "validation.csv", rep)
    for r in rep:
        flag = "OK     " if r["ok"] else "REJECT "
        extra = f"  -> {r['issues']}" if r["issues"] else ""
        extra += f"  [warning: {r['warnings']}]" if r["warnings"] else ""
        print(f"{flag}{r['filename']} ({r['category']}){extra}")
    rd = readiness(rep)
    print(json.dumps(rd, indent=1))
    return 0


def cmd_split(args) -> int:
    rows = read_manifest(args.manifest)
    rep = validate(rows, args.video_dir)
    valid = [r for r in rep if r["ok"]]
    if not valid:
        print("No valid clips to split.")
        return 1
    assign = split_videos(valid)
    out = [{"filename": f, "category": next(r["category"] for r in valid if r["filename"] == f), "split": s}
           for f, s in sorted(assign.items())]
    _write_csv(args.out / "split.csv", out)
    chk = check_split(valid, assign)
    (args.out / "split_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(json.dumps(chk, indent=1))
    return 0


def _load_split(out_dir: Path):
    with open(out_dir / "split.csv", newline="", encoding="utf-8") as fh:
        return {r["filename"]: r["split"] for r in csv.DictReader(fh)}


def cmd_features(args) -> int:
    assign = _load_split(args.out)
    extractor = s3d_extractor()        # the only step that needs the pretrained weights
    feats = extract_features(assign, extractor, args.video_dir, args.out / "cache")
    print(f"features: {len(feats)} clips, dimension {len(next(iter(feats.values())))}")
    return 0


def cmd_train(args) -> int:
    rows = read_manifest(args.manifest)
    rep = validate(rows, args.video_dir)
    rd = readiness(rep)
    assign = _load_split(args.out)
    tr_counts = Counter(assign[r["filename"]] + ":" + r["category"] for r in rep if r["ok"] and r["filename"] in assign)
    too_few_test = [c for c in CATEGORIES if tr_counts[f"test:{c}"] < MIN_TEST_PER_CLASS]
    if not rd["ready"] or too_few_test:
        print("TRAINING NOT RUN - the data is insufficient for a valid experiment:")
        if not rd["ready"]:
            print("  clips missing per category:", rd["missing_per_class"])
        if too_few_test:
            print(f"  test split has fewer than {MIN_TEST_PER_CLASS} clips for: {too_few_test}")
        return 2
    import numpy as np
    feats = extract_features(assign, s3d_extractor(), args.video_dir, args.out / "cache")
    labels = list(CATEGORIES)
    def XY(split):
        fs = [f for f in assign if assign[f] == split]
        return np.stack([feats[f] for f in fs]), np.array([next(r["category"] for r in rep if r["filename"] == f) for f in fs]), fs
    Xtr, ytr, _ = XY("train")
    Xva, yva, _ = XY("val")
    model = train_head(Xtr, ytr, Xva, yva)
    Xte, yte, fte = XY("test")
    pred = model["clf"].predict(model["scaler"].transform(Xte))
    proba = model["clf"].predict_proba(model["scaler"].transform(Xte))
    res = evaluate_split(list(yte), list(pred), labels)
    res.update(chosen_C=model["C"], val_macro_f1=model["val_macro_f1"], n_train=len(ytr), n_val=len(yva))
    (args.out / "metrics_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    preds = []
    for f, t, p, pr in zip(fte, yte, pred, proba):
        top = sorted(zip(model["clf"].classes_, pr), key=lambda x: -x[1])[:3]
        preds.append({"filename": f, "true": t, "predicted": p, "confidence": round(float(max(pr)), 3),
                      "top3": "; ".join(f"{c} {v:.2f}" for c, v in top)})
    _write_csv(args.out / "predictions_test.csv", preds)
    print(json.dumps({k: res[k] for k in ("accuracy", "macro_f1", "chosen_C", "n_train", "n_val", "n")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="experiments.activity.pipeline")
    ap.add_argument("command", choices=["status", "validate", "split", "features", "train"])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    return {"status": cmd_status, "validate": cmd_validate, "split": cmd_split,
            "features": cmd_features, "train": cmd_train}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
