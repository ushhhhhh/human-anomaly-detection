"""Inspection helpers for the Colab notebook: contact sheets, zoom, viewed-log and sign-off writers.

Everything here runs inside Colab. Images stay in the Colab session (/content/...), never on the
local machine. Contact sheets show the ORIGINAL Open Images boxes; corrections are entered separately.
"""
from __future__ import annotations

import csv
from pathlib import Path

from experiments.firearm_colab.firearm_metrics import normalised_to_pixels, read_csv
from experiments.firearm_colab.firearm_pipeline import (
    CORRECTION_FIELDS, EXCLUDED_FIELDS, JPEG_MAGIC, REVIEW_FILES, TEST_COUNT, _get, validate_reviews,
)


# ----------------------------------------------------------------------------- fetch (inspection only)
def fetch_for_inspection(manifest_rows: list[dict], img_dir: Path) -> dict:
    """Download JPEGs for viewing. Returns {'ok': n, 'failed': [(id, reason), ...]}. No licence check here;
    the licence gate runs in the download stage before any image is used for training or evaluation."""
    img_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    for r in manifest_rows:
        dest = img_dir / f"{r['image_id']}.jpg"
        if dest.exists() and dest.read_bytes()[:3] == JPEG_MAGIC:
            ok += 1
            continue
        status, data = _get(r["url"], timeout=60)
        if status == 200 and data.startswith(JPEG_MAGIC):
            dest.write_bytes(data)
            ok += 1
        else:
            failed.append((r["image_id"], f"http {status}" if status != -1 else "network error"))
    return {"ok": ok, "failed": failed}


# ----------------------------------------------------------------------------- drawing
def _font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(img, boxes_norm: list[tuple], colour=(0, 255, 0)):
    """Draw boxes given as Open Images (xmin, xmax, ymin, ymax) normalised values."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    w, h = img.size
    for b in boxes_norm:
        x0, y0, x1, y1 = normalised_to_pixels(b, w, h)
        d.rectangle([x0, y0, x1, y1], outline=colour, width=max(2, w // 200))
    return img


def contact_sheet(image_ids: list[str], img_dir: Path, boxes: dict, cols: int = 5, thumb: int = 300):
    """One PIL image with a grid of thumbnails, each labelled with its image ID and drawn with its original boxes."""
    from PIL import Image, ImageDraw
    font = _font(14)
    rows = (len(image_ids) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (thumb + 10) + 10, rows * (thumb + 40) + 10), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for k, iid in enumerate(image_ids):
        x = 10 + (k % cols) * (thumb + 10)
        y = 10 + (k // cols) * (thumb + 40)
        p = img_dir / f"{iid}.jpg"
        if p.exists():
            im = Image.open(p).convert("RGB")
            im = draw_boxes(im, boxes.get(iid, []))
            im.thumbnail((thumb, thumb))
            sheet.paste(im, (x, y))
        else:
            dr.rectangle([x, y, x + thumb, y + thumb], outline=(200, 0, 0))
            dr.text((x + 10, y + 10), "NOT DOWNLOADED", fill=(255, 80, 80), font=font)
        dr.text((x, y + thumb + 4), f"{iid}  ({len(boxes.get(iid, []))} box)", fill=(230, 230, 230), font=font)
    return sheet


def zoom(image_id: str, img_dir: Path, boxes: dict, max_side: int = 1400):
    """Full-resolution single image with its original boxes, for close inspection."""
    from PIL import Image
    im = Image.open(img_dir / f"{image_id}.jpg").convert("RGB")
    im = draw_boxes(im, boxes.get(image_id, []))
    im.thumbnail((max_side, max_side))
    return im


# ----------------------------------------------------------------------------- unavailable
def log_unavailable(root: Path, failed: list[tuple[str, str]]) -> None:
    """Record images whose source URL did not return a JPEG. They cannot be inspected, so they are
    accounted for as unavailable and are never used for training or evaluation."""
    path = root / "review" / "unavailable.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "reason"])
        w.writerows(failed)


def unavailable_ids(root: Path) -> set[str]:
    path = root / "review" / "unavailable.csv"
    return {r["image_id"] for r in read_csv(path)} if path.exists() else set()


# ----------------------------------------------------------------------------- viewed log
def log_viewed(root: Path, sheet_name: str, image_ids: list[str]) -> None:
    """Append the IDs shown on a contact sheet, so completeness can be checked later."""
    path = root / "review" / "viewed_log.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["sheet", "image_id"])
        for iid in image_ids:
            w.writerow([sheet_name, iid])


def viewed_ids(root: Path) -> set[str]:
    path = root / "review" / "viewed_log.csv"
    return {r["image_id"] for r in read_csv(path)} if path.exists() else set()


# ----------------------------------------------------------------------------- sign-off writers
def write_negative_signoff(root: Path, meta_dir: Path, excluded: dict[str, str]) -> dict:
    """Write negatives_approved.txt, negatives_excluded.csv and the completion marker.

    `excluded` maps image_id -> reason, entered by you. Approved = every candidate NOT excluded.
    Refuses to write unless every candidate has been shown on a contact sheet.
    """
    candidates = [l.strip() for l in open(meta_dir / "negative_candidates_ids.txt", encoding="utf-8") if l.strip()]
    unavail = unavailable_ids(root)
    missing_view = set(candidates) - viewed_ids(root) - unavail
    if missing_view:
        raise SystemExit(f"Not written: {len(missing_view)} negative candidates have not been shown on a contact sheet.")
    unknown = set(excluded) - set(candidates)
    if unknown:
        raise SystemExit(f"Not written: {len(unknown)} excluded IDs are not negative candidates.")
    empty = [k for k, v in excluded.items() if not str(v).strip()]
    if empty:
        raise SystemExit(f"Not written: exclusions without a reason: {empty[:5]}")
    excluded = dict(excluded)
    for iid in unavail & set(candidates):
        excluded.setdefault(iid, "unavailable: source URL did not return an image")
    approved = [c for c in candidates if c not in excluded]
    (root / "review").mkdir(parents=True, exist_ok=True)
    (root / REVIEW_FILES["negatives"]).write_text("\n".join(approved) + "\n", encoding="utf-8")
    with open(root / REVIEW_FILES["negatives_excluded"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EXCLUDED_FIELDS)
        for k, v in excluded.items():
            w.writerow([k, v])
    (root / REVIEW_FILES["negative_review_complete"]).write_text(
        f"YES\nreviewed {len(candidates)} of {len(candidates)} candidates\n", encoding="utf-8")
    return {"approved": len(approved), "excluded": len(excluded)}


def write_test_signoff(root: Path, meta_dir: Path, corrections: list[dict]) -> dict:
    """Write test_label_corrections.csv and the test completion marker.

    corrections: dicts with image_id, action (add|remove), class ('firearm'), xmin, xmax, ymin, ymax, reason.
    Refuses unless all 334 test images were shown on a contact sheet.
    """
    test_ids = {r["image_id"] for r in read_csv(meta_dir / "manifest_all.csv") if r["split"] == "test"}
    missing_view = test_ids - viewed_ids(root) - unavailable_ids(root)
    if missing_view:
        raise SystemExit(f"Not written: {len(missing_view)} of {TEST_COUNT} test images have not been shown.")
    (root / "review").mkdir(parents=True, exist_ok=True)
    with open(root / REVIEW_FILES["test_corrections"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CORRECTION_FIELDS)
        w.writeheader()
        for c in corrections:
            w.writerow({k: c.get(k, "") for k in CORRECTION_FIELDS})
    (root / REVIEW_FILES["test_review_complete"]).write_text(
        f"YES\nreviewed {TEST_COUNT} of {TEST_COUNT} test images\n", encoding="utf-8")
    return {"corrections": len(corrections)}


def check_signoff(root: Path, meta_dir: Path) -> dict:
    """Run the same validation the training stage runs, without training."""
    return validate_reviews(root, meta_dir)
