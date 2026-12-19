"""Firearm image detector: Colab pipeline (Open Images Handgun + Rifle merged into `firearm`).

Run inside a free Google Colab session. Images are downloaded there, never onto the local machine.
Stages, each gated (the script stops if a gate fails):

  1. download_all      - fetch each OriginalURL, check it is a JPEG, re-check the live landing page
                         for CC BY 2.0, record sha256 and size. Writes download_log.csv.
  2. validate_reviews  - visual-inspection sign-off must exist AND be internally consistent
                         (see review/README.md). Stops otherwise.
  3. train             - Faster R-CNN MobileNetV3-Large FPN, COCO-pretrained, 2 classes
                         (background, firearm). Trains on TRAIN only; picks the epoch and the score
                         threshold on VALIDATION only.
  4. evaluate_test     - held-out TEST, run once, with the threshold fixed on validation.

Test images are never read by stages 1-3 except to download them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from experiments.firearm_colab.firearm_metrics import match, normalised_to_pixels, prf, read_csv, sweep

USER_AGENT = "HumanAnomalyDetectionTest/1.0 (research)"   # no personal contact details
CC_BY_20 = "creativecommons.org/licenses/by/2.0"
JPEG_MAGIC = b"\xff\xd8\xff"


# ----------------------------------------------------------------------------- stage 1
def _get(url: str, timeout: int = 30) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:  # noqa: BLE001 - recorded in the log, not fatal
        return -1, str(e).encode()


def licence_on_landing_page(landing_url: str) -> tuple[bool, int]:
    """True only if the live Flickr landing page still links to CC BY 2.0."""
    status, body = _get(landing_url)
    if status != 200:
        return False, status
    return CC_BY_20 in body.decode("utf-8", "ignore"), status


def download_all(manifest_path: Path, out_dir: Path, log_path: Path, sleep_s: float = 0.2,
                 splits: set[str] | None = None, only_ids: set[str] | None = None) -> list[dict]:
    """Download manifest images not already logged as ok. Resumable.

    splits / only_ids restrict the download (e.g. only the approved negatives after sign-off).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_csv(manifest_path)
            if (splits is None or r["split"] in splits) and (only_ids is None or r["image_id"] in only_ids)]
    done = {}
    if log_path.exists():
        done = {r["image_id"]: r for r in read_csv(log_path)}
    log = list(done.values())
    for row in rows:
        iid = row["image_id"]
        if iid in done and done[iid]["status"] == "ok":
            continue
        dest = out_dir / f"{iid}.jpg"
        status, data = _get(row["url"], timeout=60)
        rec = {"image_id": iid, "split": row["split"], "http_status": status, "status": "fail",
               "reason": "", "sha256": "", "bytes": 0, "landing_licence_ok": "", "landing_http": ""}
        if status != 200:
            rec["reason"] = f"image http {status}"
        elif not data.startswith(JPEG_MAGIC):
            rec["reason"] = "not a JPEG"
        else:
            dest.write_bytes(data)
            lic_ok, lhttp = licence_on_landing_page(row["landing"])
            rec.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                       landing_licence_ok=lic_ok, landing_http=lhttp)
            if lic_ok:
                rec["status"] = "ok"
            else:
                rec["reason"] = "landing page no longer shows CC BY 2.0 (or unreachable)"
                dest.unlink(missing_ok=True)
        log = [r for r in log if r["image_id"] != iid] + [{k: str(v) for k, v in rec.items()}]
        time.sleep(sleep_s)
    if not log:
        return log
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    return log


def usable_counts(log: list[dict]) -> dict:
    out = {}
    for r in log:
        key = r["split"]
        out.setdefault(key, {"attempted": 0, "usable": 0, "failed": 0})
        out[key]["attempted"] += 1
        out[key]["usable" if r["status"] == "ok" else "failed"] += 1
    return out


# ----------------------------------------------------------------------------- stage 2
REVIEW_FILES = {
    "negatives": "review/negatives_approved.txt",             # one image_id per line
    "negatives_excluded": "review/negatives_excluded.csv",    # image_id,reason
    "negative_review_complete": "review/negative_review_complete.txt",  # first line YES, then the count reviewed
    "test_corrections": "review/test_label_corrections.csv",  # image_id,action,class,xmin,xmax,ymin,ymax,reason
    "test_review_complete": "review/test_review_complete.txt",          # first line YES, then the count reviewed
}
EXCLUDED_FIELDS = ["image_id", "reason"]
CORRECTION_FIELDS = ["image_id", "action", "class", "xmin", "xmax", "ymin", "ymax", "reason"]
NEG_MIN, NEG_MAX = 250, 360      # sanity range for approved negatives (target about 300)
TEST_COUNT = 334                 # every held-out test image must have been viewed


def validate_reviews(root: Path, meta_dir: Path) -> dict:
    """Stop (SystemExit) unless every sign-off file exists and is internally consistent.

    Checks: every negative candidate is either approved or excluded (not both, none missing);
    exclusions have reasons; the review-complete markers say YES; corrections are well-formed and
    refer to test images; removals match an existing original box. Nothing is auto-approved.
    """
    problems = []
    for key in REVIEW_FILES.values():
        if not (root / key).exists():
            problems.append(f"missing {key}")
    if problems:
        raise SystemExit("Stopped at sign-off: " + "; ".join(problems))

    candidates = [l.strip() for l in open(meta_dir / "negative_candidates_ids.txt", encoding="utf-8") if l.strip()]
    cand = set(candidates)
    approved = [l.strip() for l in open(root / REVIEW_FILES["negatives"], encoding="utf-8") if l.strip()]
    ex_rows = read_csv(root / REVIEW_FILES["negatives_excluded"])
    with open(root / REVIEW_FILES["negatives_excluded"], encoding="utf-8") as f:
        if next(csv.reader(f)) != EXCLUDED_FIELDS:
            problems.append(f"{REVIEW_FILES['negatives_excluded']} header must be {','.join(EXCLUDED_FIELDS)}")
    excluded = [r["image_id"].strip() for r in ex_rows]
    if any(not r["reason"].strip() for r in ex_rows):
        problems.append("every excluded negative needs a reason")
    if len(set(approved)) != len(approved):
        problems.append("duplicate image IDs in negatives_approved.txt")
    if len(set(excluded)) != len(excluded):
        problems.append("duplicate image IDs in negatives_excluded.csv")
    if set(approved) - cand:
        problems.append(f"{len(set(approved) - cand)} approved IDs are not negative candidates")
    if set(excluded) - cand:
        problems.append(f"{len(set(excluded) - cand)} excluded IDs are not negative candidates")
    if set(approved) & set(excluded):
        problems.append("an image is both approved and excluded")
    if cand - set(approved) - set(excluded):
        problems.append(f"{len(cand - set(approved) - set(excluded))} candidates not yet decided")
    if not (NEG_MIN <= len(approved) <= NEG_MAX):
        problems.append(f"approved negatives {len(approved)} outside {NEG_MIN}-{NEG_MAX}")
    for key, need in (("negative_review_complete", len(candidates)), ("test_review_complete", TEST_COUNT)):
        first = (root / REVIEW_FILES[key]).read_text(encoding="utf-8").splitlines()[:1]
        if not first or first[0].strip() != "YES":
            problems.append(f"{REVIEW_FILES[key]} must start with YES after the full review")

    # test-label corrections
    test_boxes = load_split_boxes(meta_dir)["test"]
    corr_path = root / REVIEW_FILES["test_corrections"]
    with open(corr_path, encoding="utf-8") as f:
        if next(csv.reader(f)) != CORRECTION_FIELDS:
            problems.append(f"test_label_corrections.csv header must be {','.join(CORRECTION_FIELDS)}")
    n_corr = 0
    for i, c in enumerate(read_csv(corr_path), start=2):
        n_corr += 1
        iid = c["image_id"].strip()
        if iid not in test_boxes:
            problems.append(f"row {i}: {iid} is not a test image with boxes")
            continue
        if c["class"].strip() != "firearm":
            problems.append(f"row {i}: class must be 'firearm' (Shotgun and other classes are out of scope)")
        if c["action"].strip() not in ("add", "remove"):
            problems.append(f"row {i}: action must be add or remove")
            continue
        try:
            box = tuple(float(c[k]) for k in ("xmin", "xmax", "ymin", "ymax"))
        except ValueError:
            problems.append(f"row {i}: coordinates must be numbers")
            continue
        if not all(0.0 <= v <= 1.0 for v in box) or box[0] >= box[1] or box[2] >= box[3]:
            problems.append(f"row {i}: need 0<=coords<=1 with xmin<xmax and ymin<ymax")
            continue
        exists = any(_same(b, box) for b in test_boxes[iid])
        if c["action"].strip() == "remove" and not exists:
            problems.append(f"row {i}: remove refers to a box that is not in the original annotation")
        if c["action"].strip() == "add" and exists:
            problems.append(f"row {i}: add duplicates an existing original box")
    if problems:
        raise SystemExit("Stopped at sign-off:\n  - " + "\n  - ".join(problems))
    return {"approved_negatives": len(approved), "excluded_negatives": len(excluded), "test_corrections": n_corr}


# ----------------------------------------------------------------------------- stage 3/4
def load_split_boxes(meta_dir: Path) -> dict[str, dict[str, list[tuple]]]:
    """{split: {image_id: [(xmin,xmax,ymin,ymax), ...]}} from the boxes_*.csv files."""
    out = {}
    for split, name in (("train", "boxes_train.csv"), ("validation", "boxes_val.csv"), ("test", "boxes_test.csv")):
        d: dict[str, list] = {}
        for r in read_csv(meta_dir / name):
            d.setdefault(r["image_id"], []).append(tuple(float(r[k]) for k in ("xmin", "xmax", "ymin", "ymax")))
        out[split] = d
    return out


def apply_test_corrections(original: dict, corrections_path: Path, audit_path: Path) -> dict:
    """Return a CORRECTED copy of the test boxes. The original annotation dict is never modified.

    Writes an audit CSV listing every applied change, so the originals and corrections can be compared.
    """
    corrected = {k: list(v) for k, v in original.items()}
    audit = []
    for c in read_csv(corrections_path):
        iid = c["image_id"].strip()
        box = tuple(float(c[k]) for k in ("xmin", "xmax", "ymin", "ymax"))
        if c["action"].strip() == "add":
            corrected.setdefault(iid, []).append(box)
        else:
            corrected[iid] = [b for b in corrected.get(iid, []) if not _same(b, box)]
        audit.append({"image_id": iid, "action": c["action"].strip(), "class": c["class"].strip(),
                      "xmin": c["xmin"], "xmax": c["xmax"], "ymin": c["ymin"], "ymax": c["ymax"],
                      "reason": c["reason"]})
    with open(audit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "action", "class", "xmin", "xmax", "ymin", "ymax", "reason"])
        w.writeheader(); w.writerows(audit)
    return corrected


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same(a, b) -> bool:
    return all(abs(x - y) < 1e-4 for x, y in zip(a, b))


def train_and_evaluate(root: Path, img_dir: Path, meta_dir: Path, out_dir: Path, epochs: int = 10,
                       batch: int = 4, lr: float = 0.01, seed: int = 0) -> dict:
    """Stage 3 (train + validation) and stage 4 (test, once). Requires torch and torchvision (GPU in Colab)."""
    import torch
    from PIL import Image
    import torchvision.transforms.functional as TF
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    # Gate: every sign-off must validate before anything is trained.
    signoff = validate_reviews(root, meta_dir)
    random.seed(seed); torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not (root / "download_log.csv").exists():
        raise SystemExit("Stopped: download_log.csv not found. Run the download stage first.")
    log = {r["image_id"]: r for r in read_csv(root / "download_log.csv")}
    usable = {iid for iid, r in log.items() if r["status"] == "ok"}
    manifest = {r["image_id"]: r for r in read_csv(meta_dir / "manifest_all.csv")}
    boxes = load_split_boxes(meta_dir)                      # originals, never written to
    original_test_boxes = boxes["test"]
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes["test"] = apply_test_corrections(original_test_boxes, root / REVIEW_FILES["test_corrections"],
                                           out_dir / "test_corrections_audit.csv")
    approved_neg = {l.strip() for l in open(root / REVIEW_FILES["negatives"], encoding="utf-8") if l.strip()}
    provenance = {
        "boxes_test_original_sha256": sha256_file(meta_dir / "boxes_test.csv"),
        "test_corrections_sha256": sha256_file(root / REVIEW_FILES["test_corrections"]),
        "approved_negatives_sha256": sha256_file(root / REVIEW_FILES["negatives"]),
        "signoff": signoff,
    }

    def items(split):
        ids = [i for i, r in manifest.items() if r["split"] == split and i in usable]
        if split == "negative_test":
            ids = [i for i in ids if i in approved_neg]
        return [(i, boxes.get(split, {}).get(i, [])) for i in ids]

    train_items = items("train")
    val_items = items("validation")      # validation has firearm images only; negatives are test-only
    test_items = items("test") + items("negative_test")
    assert not ({i for i, _ in train_items} & {i for i, _ in test_items}), "train/test leakage"
    assert not ({i for i, _ in val_items} & {i for i, _ in test_items}), "val/test leakage"

    def load(iid, bxs):
        im = Image.open(img_dir / f"{iid}.jpg").convert("RGB")
        w, h = im.size
        t = TF.to_tensor(im)
        pix = [normalised_to_pixels(b, w, h) for b in bxs]
        return t, pix, (w, h)

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, min_size=480)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.to(dev)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, best = [], (-1.0, None)
    for ep in range(epochs):
        model.train()
        random.shuffle(train_items)
        for k in range(0, len(train_items), batch):
            imgs, tgts = [], []
            for iid, bxs in train_items[k:k + batch]:
                t, pix, _ = load(iid, bxs)
                b = torch.tensor(pix, dtype=torch.float32).reshape(-1, 4)
                if random.random() < 0.5:                       # horizontal flip
                    t = torch.flip(t, dims=[2])
                    W = t.shape[2]
                    b = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], dim=1) if len(b) else b
                imgs.append(t.to(dev))
                tgts.append({"boxes": b.to(dev), "labels": torch.ones(len(b), dtype=torch.int64, device=dev)})
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        val_pr = _evaluate(model, val_items, load, dev)
        history.append({"epoch": ep + 1, "train_loss_last": float(loss), **val_pr})
        if val_pr["f1_at_0.5"] is not None and val_pr["f1_at_0.5"] > best[0]:
            best = (val_pr["f1_at_0.5"], {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    # threshold chosen on VALIDATION only
    val_sweep = sweep(_predictions(model, val_items, load, dev), [round(x / 20, 2) for x in range(6, 19)])
    chosen = max(val_sweep, key=lambda r: (r["f1"] or 0.0))["threshold"]
    # held-out TEST, run once
    test_res = sweep(_predictions(model, test_items, load, dev), [chosen])[0]
    cpu_ms = _cpu_timing(model, test_items[:20], load)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "firearm_fasterrcnn_mobilenet_v3.pt")
    summary = {"train_images": len(train_items), "val_images": len(val_items),
               "test_images": len(test_items), "test_positive_images": sum(1 for _, b in test_items if b),
               "test_negative_images": sum(1 for _, b in test_items if not b),
               "chosen_threshold_on_validation": chosen, "history": history,
               "validation_threshold_sweep": val_sweep, "test": test_res, "cpu_ms_per_image_colab": cpu_ms,
               "device": str(dev), "epochs": epochs, "batch": batch, "lr": lr, "seed": seed, **provenance}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _predictions(model, items, load, dev):
    import torch
    model.eval(); res = []
    with torch.no_grad():
        for iid, bxs in items:
            t, pix, _ = load(iid, bxs)
            out = model([t.to(dev)])[0]
            preds = [(float(s), tuple(float(v) for v in b)) for s, b in zip(out["scores"].cpu(), out["boxes"].cpu())]
            res.append((preds, pix))
    return res


def _evaluate(model, items, load, dev) -> dict:
    tot = {"tp": 0, "fp": 0, "fn": 0}
    for preds, truths in _predictions(model, items, load, dev):
        kept = [(s, b) for s, b in preds if s >= 0.5]
        m = match(kept, truths)
        for k in tot:
            tot[k] += m[k]
    return {**{k: v for k, v in tot.items()}, "f1_at_0.5": prf(tot["tp"], tot["fp"], tot["fn"])["f1"]}


def _cpu_timing(model, items, load) -> float | None:
    import torch
    if not items:
        return None
    cpu = torch.device("cpu")
    m = model.to(cpu).eval()
    t0 = time.time()
    with torch.no_grad():
        for iid, bxs in items:
            t, _, _ = load(iid, bxs)
            m([t])
    return round((time.time() - t0) * 1000 / len(items), 1)
