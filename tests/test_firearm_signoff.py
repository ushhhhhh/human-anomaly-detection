"""Offline tests for the firearm sign-off gates and test-label corrections.

Uses small temporary files only: no images, no network, no torch.
"""
import csv

import pytest

from experiments.firearm_colab import firearm_inspect as ins
from experiments.firearm_colab import firearm_pipeline as pipe


@pytest.fixture
def setup(tmp_path, monkeypatch):
    meta = tmp_path / "meta"
    root = tmp_path / "root"
    (root / "review").mkdir(parents=True)
    meta.mkdir()
    # tiny stand-in for the real metadata
    cands = [f"neg{i:02d}" for i in range(6)]
    (meta / "negative_candidates_ids.txt").write_text("\n".join(cands) + "\n")
    (meta / "boxes_train.csv").write_text("image_id,class,label_original,xmin,xmax,ymin,ymax,is_group_of\n"
                                          "tr1,firearm,Rifle,0.1,0.5,0.1,0.5,0\n")
    (meta / "boxes_val.csv").write_text("image_id,class,label_original,xmin,xmax,ymin,ymax,is_group_of\n"
                                        "va1,firearm,Handgun,0.2,0.6,0.2,0.6,0\n")
    (meta / "boxes_test.csv").write_text("image_id,class,label_original,xmin,xmax,ymin,ymax,is_group_of\n"
                                         "te1,firearm,Rifle,0.1,0.4,0.1,0.4,0\n"
                                         "te2,firearm,Handgun,0.5,0.9,0.5,0.9,0\n")
    rows = ["image_id,split,class,url,licence,author,landing,title,size,download_status"]
    rows += [f"te1,test,firearm,,,,,,,pending", f"te2,test,firearm,,,,,,,pending"]
    (meta / "manifest_all.csv").write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(pipe, "NEG_MIN", 1)
    monkeypatch.setattr(pipe, "NEG_MAX", 100)
    return meta, root, cands


def _viewed(root, ids):
    ins.log_viewed(root, "sheet1", ids)


def _write_corrections(root, rows):
    with open(root / pipe.REVIEW_FILES["test_corrections"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pipe.CORRECTION_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in pipe.CORRECTION_FIELDS})
    (root / pipe.REVIEW_FILES["test_review_complete"]).write_text("YES\n")


def _write_negatives(root, approved, excluded):
    (root / pipe.REVIEW_FILES["negatives"]).write_text("\n".join(approved) + "\n")
    with open(root / pipe.REVIEW_FILES["negatives_excluded"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(pipe.EXCLUDED_FIELDS)
        for k, v in excluded.items():
            w.writerow([k, v])
    (root / pipe.REVIEW_FILES["negative_review_complete"]).write_text("YES\n")


def test_missing_signoff_blocks(setup):
    meta, root, _ = setup
    with pytest.raises(SystemExit, match="missing"):
        pipe.validate_reviews(root, meta)


def test_complete_consistent_signoff_passes(setup):
    meta, root, cands = setup
    _viewed(root, cands)
    _write_negatives(root, approved=cands[:4], excluded={cands[4]: "firearm visible", cands[5]: "ambiguous"})
    _write_corrections(root, [])
    assert pipe.validate_reviews(root, meta)["approved_negatives"] == 4


def test_candidate_left_undecided_blocks(setup):
    meta, root, cands = setup
    _write_negatives(root, approved=cands[:3], excluded={cands[4]: "ambiguous"})   # cands[3], cands[5] undecided
    _write_corrections(root, [])
    with pytest.raises(SystemExit, match="not yet decided"):
        pipe.validate_reviews(root, meta)


def test_same_image_approved_and_excluded_blocks(setup):
    meta, root, cands = setup
    _write_negatives(root, approved=cands, excluded={cands[0]: "x"})
    _write_corrections(root, [])
    with pytest.raises(SystemExit, match="both approved and excluded"):
        pipe.validate_reviews(root, meta)


def test_exclusion_needs_reason_and_full_view(setup):
    meta, root, cands = setup
    with pytest.raises(SystemExit, match="not been shown"):
        ins.write_negative_signoff(root, meta, {cands[0]: "x"})
    _viewed(root, cands)
    with pytest.raises(SystemExit, match="without a reason"):
        ins.write_negative_signoff(root, meta, {cands[0]: " "})


def test_writer_output_passes_validator(setup):
    meta, root, cands = setup
    _viewed(root, cands)
    ins.write_negative_signoff(root, meta, {cands[5]: "firearm visible"})
    _viewed(root, ["te1", "te2"])
    ins.write_test_signoff(root, meta, [])
    assert pipe.validate_reviews(root, meta)["excluded_negatives"] == 1


def test_correction_rules(setup):
    meta, root, cands = setup
    _viewed(root, cands)
    _write_negatives(root, approved=cands[:5], excluded={cands[5]: "ambiguous"})
    bad_class = [{"image_id": "te1", "action": "add", "class": "shotgun", "xmin": "0.1", "xmax": "0.2",
                  "ymin": "0.1", "ymax": "0.2", "reason": "x"}]
    _write_corrections(root, bad_class)
    with pytest.raises(SystemExit, match="class must be 'firearm'"):
        pipe.validate_reviews(root, meta)
    remove_missing = [{"image_id": "te1", "action": "remove", "class": "firearm", "xmin": "0.7", "xmax": "0.8",
                       "ymin": "0.7", "ymax": "0.8", "reason": "x"}]
    _write_corrections(root, remove_missing)
    with pytest.raises(SystemExit, match="not in the original"):
        pipe.validate_reviews(root, meta)
    dup_add = [{"image_id": "te1", "action": "add", "class": "firearm", "xmin": "0.1", "xmax": "0.4",
                "ymin": "0.1", "ymax": "0.4", "reason": "x"}]
    _write_corrections(root, dup_add)
    with pytest.raises(SystemExit, match="duplicates"):
        pipe.validate_reviews(root, meta)
    ok = [{"image_id": "te2", "action": "add", "class": "firearm", "xmin": "0.05", "xmax": "0.2",
           "ymin": "0.05", "ymax": "0.2", "reason": "missed rifle, bottom-left"}]
    _write_corrections(root, ok)
    assert pipe.validate_reviews(root, meta)["test_corrections"] == 1


def test_corrections_keep_originals_and_write_audit(setup):
    meta, root, _ = setup
    original = pipe.load_split_boxes(meta)["test"]
    before = {k: list(v) for k, v in original.items()}
    rows = [{"image_id": "te1", "action": "remove", "class": "firearm", "xmin": "0.1", "xmax": "0.4",
             "ymin": "0.1", "ymax": "0.4", "reason": "not a firearm"},
            {"image_id": "te2", "action": "add", "class": "firearm", "xmin": "0.05", "xmax": "0.2",
             "ymin": "0.05", "ymax": "0.2", "reason": "missed"}]
    _write_corrections(root, rows)
    audit = root / "audit.csv"
    corrected = pipe.apply_test_corrections(original, root / pipe.REVIEW_FILES["test_corrections"], audit)
    assert original == before                       # originals untouched
    assert corrected["te1"] == []
    assert len(corrected["te2"]) == 2
    assert len(list(csv.DictReader(open(audit)))) == 2


def test_unavailable_negative_is_excluded_not_approved(setup):
    meta, root, cands = setup
    _viewed(root, cands[1:])                     # cands[0] was never shown: its URL failed
    ins.log_unavailable(root, [(cands[0], "http 404")])
    ins.write_negative_signoff(root, meta, {})
    approved = [l.strip() for l in open(root / pipe.REVIEW_FILES["negatives"]) if l.strip()]
    excluded = {r["image_id"]: r["reason"] for r in pipe.read_csv(root / pipe.REVIEW_FILES["negatives_excluded"])}
    assert cands[0] not in approved
    assert "unavailable" in excluded[cands[0]]
