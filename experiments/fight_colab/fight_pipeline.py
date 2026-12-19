"""Fight / non-fight clip classifier: pipeline code used by the Colab notebook.

Separate from the general anomaly detector and from Objectives 1-3. Nothing here
downloads data or trains anything when imported. The notebook calls these
functions inside Google Colab; the laptop only holds the code.

Output wording is deliberately not an accusation: "Potential Fight Detected - Review Required".

Design
- Per-frame features from a frozen ImageNet ResNet-18 (512-d), 16 frames per clip.
- A small temporal head (1-D convolution over time, max-pool) trained on those features.
  Temporal information comes from the frame sequence, not from single still frames.
- Splits are grouped by source. A source group (person, camera or upload) never appears
  in two splits. Without source information each video is its own group, which can
  leak identity; the report says so.
- The decision threshold is chosen on the validation split only. The test split is used once.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_FRAMES = 16
IMG_SIZE = 224
FEATURE_DIM = 512
SPLITS = ("train", "val", "test")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".m4v", ".mpg", ".mpeg", ".3gp"}
REVIEW_TEXT = "Potential Fight Detected - Review Required"
CLASS_MAP = {0: "non_fight", 1: "fight"}

_NON_FIGHT = {"nonfight", "nonfights", "nonfighting", "nonviolence", "nonviolent", "normal"}
_FIGHT = {"fight", "fights", "fighting"}


# ----------------------------------------------------------------- labels
def label_from_folder(name: str) -> int | None:
    """Map a folder name to 1 (fight), 0 (non-fight) or None (not a label).

    Folder names are provisional. Check them against each dataset's own annotations
    before training. 'violence' is deliberately not mapped, because it is ambiguous.
    """
    key = re.sub(r"[^a-z]", "", name.lower())
    if key in _NON_FIGHT:
        return 0
    if key in _FIGHT:
        return 1
    return None


def label_from_path(rel_path: str) -> tuple[int | None, str]:
    """Use the nearest ancestor folder that maps to a label. Returns (label, folder_used)."""
    for part in reversed(Path(rel_path).parts[:-1]):
        lab = label_from_folder(part)
        if lab is not None:
            return lab, part
    return None, ""


def split_hint_from_path(rel_path: str) -> str:
    """A dataset's own train/val/test folder, if the path has one. Otherwise ''."""
    for part in Path(rel_path).parts[:-1]:
        if part.lower() in SPLITS:
            return part.lower()
        if part.lower() in {"validation", "valid"}:
            return "val"
    return ""


# ----------------------------------------------------------------- discovery
def load_groups(groups_csv) -> dict:
    """Read relative_path,source_group. Keys are exactly as written in the CSV (match the manifest paths)."""
    out = {}
    if groups_csv and Path(groups_csv).exists():
        with open(groups_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r.get("relative_path") or "").strip():
                    out[r["relative_path"].strip()] = (r.get("source_group") or "").strip()
    return out


def discover(root: Path, groups_csv: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Find videos under root. Returns (rows, skipped). Nothing is copied or modified.

    groups_csv (optional): a CSV with columns relative_path, source_group. Fill it in
    when you know which clips come from the same person, camera or upload.
    """
    root = Path(root)
    groups = {}
    if groups_csv and Path(groups_csv).exists():
        with open(groups_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("relative_path"):
                    groups[r["relative_path"]] = (r.get("source_group") or "").strip()
    rows, skipped = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT or p.name.startswith("."):
            continue
        rel = p.relative_to(root).as_posix()
        label, folder = label_from_path(rel)
        if label is None:
            skipped.append({"relative_path": rel, "reason": "no fight / non-fight folder above this file"})
            continue
        rows.append({"relative_path": rel, "label": label, "label_name": CLASS_MAP[label],
                     "label_folder": folder, "split_hint": split_hint_from_path(rel),
                     "source_group": groups.get(rel, "")})
    return rows, skipped


# ----------------------------------------------------------------- splitting
def group_key(row: dict) -> str:
    return row["source_group"] or f"video:{row['relative_path']}"


def assign_splits(rows: list[dict], fractions=None, seed: int = 42) -> dict:
    """Set row['split'] for every row. Returns a summary with leakage checks.

    If every row has a dataset split_hint, the dataset's own split is used. Otherwise
    source groups are assigned to train/val/test to match the fractions, with the
    group sizes shuffled by seed. A group never spans two splits.
    """
    fractions = fractions or {"train": 0.6, "val": 0.2, "test": 0.2}
    if rows and all(r.get("split_hint") in SPLITS for r in rows):
        for r in rows:
            r["split"] = r["split_hint"]
        method = "dataset-provided split folders"
    else:
        groups = defaultdict(list)
        for r in rows:
            groups[group_key(r)].append(r)
        for k, members in groups.items():
            if len({m["label"] for m in members}) > 1:
                raise ValueError(f"source group '{k}' contains both fight and non-fight clips; fix groups.csv")
        rng = random.Random(seed)
        by_label = defaultdict(list)
        for k, members in groups.items():
            by_label[members[0]["label"]].append(k)
        # split each label separately, so every split gets both classes where the data allows it
        for label in sorted(by_label):
            keys = sorted(by_label[label])
            rng.shuffle(keys)
            keys.sort(key=lambda k: -len(groups[k]))  # largest groups first, seeded order among ties
            total = sum(len(groups[k]) for k in keys)
            filled = {s: 0 for s in SPLITS}
            for k in keys:
                split = max(SPLITS, key=lambda s: fractions[s] * total - filled[s])
                filled[split] += len(groups[k])
                for r in groups[k]:
                    r["split"] = split
        method = "grouped assignment by source, per label (seeded)"
    leaks = leaking_groups(rows)
    counts = {s: Counter(r["label_name"] for r in rows if r["split"] == s) for s in SPLITS}
    empty = [f"{s}:{c}" for s in SPLITS for c in CLASS_MAP.values() if counts[s][c] == 0]
    return {"method": method, "leaking_groups": leaks, "class_counts": {s: dict(counts[s]) for s in SPLITS},
            "splits_missing_a_class": empty}


def leaking_groups(rows: list[dict]) -> list[str]:
    """Source groups that appear in more than one split. Must be empty."""
    seen = defaultdict(set)
    for r in rows:
        seen[group_key(r)].add(r.get("split"))
    return sorted(k for k, v in seen.items() if len(v) > 1)


def groups_without_source(rows: list[dict]) -> int:
    """How many rows have no source information (each is treated as its own group)."""
    return sum(1 for r in rows if not r["source_group"])


# ----------------------------------------------------------------- clip health
def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe_clip(path: Path, min_decoded_share: float = 0.9) -> dict:
    """Open and fully decode a clip. ok=False marks corrupt, empty or truncated files.

    Frames are decoded and discarded, so memory stays flat. Files are never modified.
    """
    import cv2

    path = Path(path)
    if path.stat().st_size == 0:
        return {"ok": False, "error": "empty file"}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {"ok": False, "error": "cannot be opened"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    info = {"ok": True, "error": "", "fps": round(fps, 3), "frames_declared": declared,
            "frames_decoded": decoded, "duration_s": round(decoded / fps, 2) if fps > 0 and decoded else 0.0}
    if decoded == 0:
        info.update(ok=False, error="no frames decoded")
    elif declared and decoded < min_decoded_share * declared:
        info.update(ok=False, error=f"truncated: {decoded} of {declared} frames")
    return info


# ----------------------------------------------------------------- frames
def frame_indices(n_frames: int, k: int = N_FRAMES) -> np.ndarray:
    """k indices spread evenly over the clip. Clips shorter than k repeat frames."""
    if n_frames <= 0:
        raise ValueError("clip has no frames")
    return np.linspace(0, n_frames - 1, k).round().astype(int)


def read_sampled_frames(path: Path, k: int = N_FRAMES, size: int = IMG_SIZE) -> np.ndarray:
    """Decode the clip once, keeping only the k sampled frames, resized to size x size RGB.

    Returns uint8 array (k, size, size, 3). Memory use is bounded by k frames, not clip length.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:
            raise ValueError("frame count unavailable")
        wanted = frame_indices(n, k)
        need = {}
        for slot, idx in enumerate(wanted):
            need.setdefault(int(idx), []).append(slot)
        out = np.zeros((k, size, size, 3), dtype=np.uint8)
        filled = 0
        last = None
        i = 0
        max_idx = int(wanted.max())
        while i <= max_idx:
            ok, frame = cap.read()
            if not ok:
                break
            if i in need:
                rgb = cv2.cvtColor(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                for slot in need[i]:
                    out[slot] = rgb
                filled += len(need[i])
                last = rgb
            i += 1
        if last is None:
            raise ValueError("no frames could be decoded")
        if filled < k:  # truncated file: repeat the last decoded frame for the missing slots
            for slot in range(k):
                if not out[slot].any():
                    out[slot] = last
        return out
    finally:
        cap.release()


# ----------------------------------------------------------------- metrics
def _div(a, b):
    return a / b if b else None


def binary_metrics(y_true, y_pred) -> dict:
    """Confusion matrix and rates for labels 1 = fight, 0 = non-fight. Undefined values are None."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred differ in length")
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": int(len(yt)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": _div(tp + tn, len(yt)), "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": _div(fp, fp + tn), "false_negative_rate": _div(fn, fn + tp),
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows: true non-fight, true fight; cols: predicted
    }


def choose_threshold(y_val, p_val) -> tuple[float, dict]:
    """Threshold on the validation split that maximises F1 (ties go to the higher threshold).

    Only validation labels are used here. The test split is never used for this choice.
    """
    y_val = np.asarray(y_val).astype(int)
    p_val = np.asarray(p_val, dtype=float)
    best_t, best_m = 0.5, None
    for t in sorted(set(np.round(p_val, 6).tolist()) | {0.5}):
        m = binary_metrics(y_val, (p_val >= t).astype(int))
        score = -1.0 if m["f1"] is None else m["f1"]
        if best_m is None or score >= (-1.0 if best_m["f1"] is None else best_m["f1"]):
            best_t, best_m = t, m
    return float(best_t), best_m


# ----------------------------------------------------------------- model
def build_temporal_head(in_dim: int = FEATURE_DIM, hidden: int = 128, dropout: float = 0.3):
    import torch
    from torch import nn

    class TemporalHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.temporal = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.fc = nn.Linear(hidden, 1)

        def forward(self, x):  # x: (batch, frames, features) -> logits (batch,)
            h = self.proj(x)
            h = torch.relu(self.temporal(h.transpose(1, 2)))
            h = h.max(dim=2).values
            return self.fc(h).squeeze(1)

    return TemporalHead()


def predict_proba(model, X: np.ndarray, device: str = "cpu", batch: int = 128) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def save_checkpoint(path: Path, model, optimizer, state: dict) -> None:
    """Write atomically, so a runtime reset mid-save cannot leave a half-written file."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, tmp)
    try:
        os.replace(tmp, path)
    except OSError:  # some network-mounted drives refuse rename; copy instead
        import shutil
        shutil.copyfile(tmp, path)
        os.remove(tmp)


def load_checkpoint(path: Path, model, optimizer) -> dict | None:
    import torch

    if not Path(path).exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    return ck["state"]


def train_head(X_tr, y_tr, X_va, y_va, ckpt_path: Path, epochs: int = 30, lr: float = 1e-3,
               batch: int = 64, seed: int = 42, patience: int = 5, device: str = "cpu", log=print) -> dict:
    """Train the temporal head with early stopping on validation loss. Resumes from ckpt_path.

    Returns {'model', 'best_epoch', 'history', 'threshold_info'}. The best-epoch weights are
    the ones saved in the checkpoint, so resuming after a runtime reset continues cleanly.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_temporal_head().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training split needs both fight and non-fight clips")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))

    state = load_checkpoint(ckpt_path, model, opt) or {
        "epoch": 0, "best_val_loss": float("inf"), "best_epoch": 0, "bad_epochs": 0,
        "history": [], "best_state_dict": None}
    if state.get("best_state_dict") is None and state["epoch"] > 0:
        raise RuntimeError("checkpoint has no best weights; delete it to start over")
    rng = np.random.default_rng(seed + state["epoch"])
    Xt = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    Xv = torch.as_tensor(X_va, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_va, dtype=torch.float32, device=device)

    for epoch in range(state["epoch"] + 1, epochs + 1):
        model.train()
        order = rng.permutation(len(Xt))
        losses = []
        for i in range(0, len(order), batch):
            idx = torch.as_tensor(order[i:i + batch], device=device)
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xv), yv))
        train_loss = float(np.mean(losses)) if losses else float("nan")
        state["history"].append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}")
        if val_loss < state["best_val_loss"] - 1e-6:
            state.update(best_val_loss=val_loss, best_epoch=epoch, bad_epochs=0,
                         best_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        save_checkpoint(ckpt_path, model, opt, state)
        if state["bad_epochs"] >= patience:
            log(f"early stop at epoch {epoch} (best epoch {state['best_epoch']})")
            break

    model.load_state_dict(state["best_state_dict"])
    p_val = predict_proba(model, X_va, device)
    threshold, val_metrics = choose_threshold(y_va, p_val)
    return {"model": model, "best_epoch": state["best_epoch"], "history": state["history"],
            "threshold": threshold, "val_metrics": val_metrics}


# ----------------------------------------------------------------- evaluation + export
def per_video_table(rows: list[dict], probs: np.ndarray, threshold: float) -> list[dict]:
    out = []
    for r, p in zip(rows, probs):
        pred = int(p >= threshold)
        out.append({"relative_path": r["relative_path"], "split": r["split"], "source_group": r["source_group"],
                    "label": r["label_name"], "probability_fight": round(float(p), 4),
                    "prediction": CLASS_MAP[pred], "correct": int(pred == r["label"]),
                    "review_text": REVIEW_TEXT if pred == 1 else ""})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def export_bundle(out_dir: Path, model, threshold: float, config: dict, metrics: dict, per_video: list[dict]) -> None:
    """Write only what the project needs: weights, config, class map, metrics, per-video results, report.

    Video files and feature caches are never exported.
    """
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "fight_head.pt")
    (out / "config.json").write_text(json.dumps({**config, "threshold": threshold, "review_text": REVIEW_TEXT},
                                                indent=2), encoding="utf-8")
    (out / "class_map.json").write_text(json.dumps({str(k): v for k, v in CLASS_MAP.items()}, indent=2),
                                        encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    write_csv(out / "per_video_predictions.csv", per_video)
    (out / "report.md").write_text(render_report(config, threshold, metrics), encoding="utf-8")


def render_report(config: dict, threshold: float, metrics: dict) -> str:
    def f(v):
        return "undefined" if v is None else f"{v:.3f}"

    lines = ["# Fight / non-fight clip classifier: evaluation report", "",
             "Measured on the labelled test split only. Threshold chosen on the validation split.", "",
             f"Threshold: {threshold:.3f}", "", "| split | n | precision | recall | F1 | FPR | FNR | accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("val", "test"):
        m = metrics.get(name)
        if m:
            lines.append(f"| {name} | {m['n']} | {f(m['precision'])} | {f(m['recall'])} | {f(m['f1'])} | "
                         f"{f(m['false_positive_rate'])} | {f(m['false_negative_rate'])} | {f(m['accuracy'])} |")
    t = metrics.get("test")
    if t:
        lines += ["", "Test confusion matrix (rows: true non-fight, true fight; columns: predicted):", "",
                  f"    [[{t['tn']}, {t['fp']}], [{t['fn']}, {t['tp']}]]"]
    lines += ["", "## Limits", "",
              f"- Data: {config.get('datasets', 'not recorded')}.",
              f"- Split method: {config.get('split_method', 'not recorded')}.",
              f"- Clips without source information (each treated as its own group): {config.get('no_source_info', 'unknown')}.",
              "- Test size is small; intervals are wide. Results apply only to the datasets listed above.",
              "- Output is a review prompt, not a finding that a fight occurred.", ""]
    return "\n".join(lines)
