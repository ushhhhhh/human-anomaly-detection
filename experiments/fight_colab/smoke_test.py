"""End-to-end smoke test for the fight / non-fight pipeline on SYNTHETIC videos.

No real dataset, no download (the backbone uses random weights unless you pass weights="imagenet",
which uses torchvision's cached ImageNet weights if present). It checks, in order:
imports, device, synthetic clips, probing, source-grouped split, frame reading, features,
training, checkpoint save, resume, evaluation, export.

It proves the code path runs. It says nothing about accuracy: the synthetic classes are trivially separable.

Run locally:   python -m experiments.fight_colab.smoke_test
Colab: see fight_smoke_test.ipynb, which runs the same steps.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from experiments.fight_colab import fight_pipeline as fp


def make_synthetic_dataset(root: Path, n_groups: int = 4, clips_per_group: int = 2, frames: int = 40,
                           fps: float = 10.0, size=(96, 72), seed: int = 0) -> Path:
    """Write Fight/ and NonFight/ folders of small MJPG .avi clips and a groups.csv.

    Fight clips: random noise frames (large frame-to-frame change). Non-fight: a slow gradient.
    Each source group holds clips_per_group clips, so the leakage check has something to test.
    """
    import cv2

    rng = np.random.default_rng(seed)
    groups_path = root / "groups.csv"
    rows = []
    for label_dir, is_fight in (("Fight", True), ("NonFight", False)):
        for g in range(n_groups):
            for c in range(clips_per_group):
                rel = f"{label_dir}/src{g}/clip{c}.avi"
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
                for t in range(frames):
                    if is_fight:
                        img = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
                    else:
                        base = (np.arange(size[0]) + t) % 256
                        img = np.repeat(base[None, :, None], size[1], axis=0).repeat(3, axis=2).astype(np.uint8)
                    w.write(img)
                w.release()
                rows.append((rel, f"{label_dir.lower()}_src{g}"))
    with open(groups_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["relative_path", "source_group"])
        writer.writerows(rows)
    return root


def build_backbone(device: str, weights: str = "random"):
    import torch
    import torchvision

    if weights == "imagenet":
        backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        torch.manual_seed(0)
        backbone = torchvision.models.resnet18(weights=None)
    backbone.fc = torch.nn.Identity()
    return backbone.eval().to(device)


def clip_features(backbone, path: Path, device: str) -> np.ndarray:
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    frames = fp.read_sampled_frames(path)
    x = torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        f = backbone((x - mean) / std)
    return f.cpu().numpy().astype(np.float16)


def run_smoke(work: Path, device: str | None = None, weights: str = "random", epochs_first: int = 3,
              epochs_resume: int = 5, log=print) -> dict:
    """Run every stage on synthetic data under `work`. Returns a summary used by the tests and the notebook."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    work = Path(work)
    data = make_synthetic_dataset(work / "data")
    log(f"[1] synthetic clips written under {data}")

    rows, skipped = fp.discover(data, data / "groups.csv")
    assert not skipped, skipped
    for r in rows:
        info = fp.probe_clip(data / r["relative_path"])
        r.update(ok=info["ok"], error=info["error"])
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    log(f"[2] discovered and probed {len(rows)} clips; all readable")

    info = fp.assign_splits(rows, fractions={"train": 0.5, "val": 0.25, "test": 0.25})
    assert info["leaking_groups"] == [], info["leaking_groups"]
    log(f"[3] split by source group: {info['class_counts']}; leaking groups: 0")

    backbone = build_backbone(device, weights)
    feats = {}
    for r in rows:
        feats.setdefault(r["split"], []).append((clip_features(backbone, data / r["relative_path"], device),
                                                  r["label"], r["relative_path"]))
    log("[4] frames read and features extracted (16 frames x 512-d per clip)")

    def stack(split):
        items = feats[split]
        return (np.stack([x for x, _, _ in items]).astype(np.float32),
                np.array([y for _, y, _ in items]), [n for _, _, n in items])

    Xtr, ytr, _ = stack("train")
    Xva, yva, _ = stack("val")
    Xte, yte, names_te = stack("test")
    ckpt = work / "ckpt" / "fight_head_ckpt.pt"

    res1 = fp.train_head(Xtr, ytr, Xva, yva, ckpt, epochs=epochs_first, batch=4, device=device, log=lambda *_: None)
    assert ckpt.exists(), "checkpoint not written"
    log(f"[5] trained {epochs_first} epochs; checkpoint saved at {ckpt.name}")

    res2 = fp.train_head(Xtr, ytr, Xva, yva, ckpt, epochs=epochs_resume, batch=4, device=device,
                         log=lambda *_: None)
    epochs_logged = [h["epoch"] for h in res2["history"]]
    assert epochs_logged == list(range(1, epochs_resume + 1)), epochs_logged
    log(f"[6] resumed from checkpoint and continued to epoch {epochs_resume}")

    by_name = {r["relative_path"]: r for r in rows}
    test_rows = [by_name[n] for n in names_te]
    probs = fp.predict_proba(res2["model"], Xte, device)
    test_m = fp.binary_metrics(yte, (probs >= res2["threshold"]).astype(int))
    per = fp.per_video_table(test_rows, probs, res2["threshold"])
    log(f"[7] evaluated test split: n={test_m['n']}, confusion {test_m['confusion_matrix']}")

    out = work / "export" / "run_smoke"
    config = {"datasets": "synthetic smoke test (not real data)", "split_method": info["method"],
              "no_source_info": 0, "frames_per_clip": fp.N_FRAMES, "image_size": fp.IMG_SIZE,
              "backbone": f"ResNet-18 ({'ImageNet' if weights == 'imagenet' else 'random'}, frozen)"}
    fp.export_bundle(out, res2["model"], res2["threshold"], config,
                     {"val": res2["val_metrics"], "test": test_m}, per)
    names = sorted(p.name for p in out.iterdir())
    log(f"[8] exported {names}")
    return {"device": device, "clips": len(rows), "class_counts": info["class_counts"],
            "history_epochs": epochs_logged, "test_metrics": test_m, "export_files": names,
            "threshold": res2["threshold"], "out": str(out)}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        summary = run_smoke(Path(tmp))
    print(json.dumps({k: v for k, v in summary.items() if k != "out"}, indent=2, default=str))
    print("SMOKE TEST PASSED (pipeline runs end to end; accuracy on synthetic data is not evidence)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
