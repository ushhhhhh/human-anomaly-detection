"""Tests for the EXPERIMENTAL activity pipeline (validation, split, gating, metric code).

Synthetic videos and synthetic features only. These tests check the pipeline's logic;
they produce no activity-recognition results and do not download any weights."""
import csv
import shutil

import cv2
import numpy as np
import pytest

from experiments.activity import pipeline as P


def make_video(path, seconds=5.0, fps=10, size=(160, 120), seed=0):
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(int(seconds * fps)):
        w.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    w.release()
    return path


def row(name, cat, creator, **kw):
    return {"filename": name, "category": cat, "source_url": f"https://example.com/clips/{name}",
            "creator": creator, "declared_duration_s": "", **kw}


@pytest.fixture
def vdir(tmp_path):
    d = tmp_path / "videos"
    d.mkdir()
    return d


def test_valid_clip_passes(vdir):
    make_video(vdir / "walking_1.mp4")
    rep = P.validate([row("walking_1.mp4", "walking", "Alice")], vdir)
    assert rep[0]["ok"] is True and rep[0]["issues"] == ""
    assert rep[0]["duration_s"] == 5.0 and rep[0]["width"] == 160


def test_each_format_problem_is_reported(vdir):
    make_video(vdir / "short.mp4", seconds=2.0)
    make_video(vdir / "wrong_decl.mp4", seconds=5.0)
    (vdir / "clip.avi").write_bytes(b"not really")
    rows = [
        row("short.mp4", "walking", "A"),                                   # too short
        row("wrong_decl.mp4", "running", "B", declared_duration_s="12"),   # declared != measured
        row("missing.mp4", "sitting", "C"),                                 # file absent
        row("clip.avi", "standing", "D"),                                   # not mp4
        row("x.mp4", "dancing", "F"),                                       # unknown category
        row("", "walking", ""),                                             # missing fields
    ]
    rep = {r["filename"] + "|" + r["category"]: r for r in P.validate(rows, vdir)}
    assert "too short" in rep["short.mp4|walking"]["issues"]
    assert "differs" in rep["wrong_decl.mp4|running"]["issues"]
    assert "file not found" in rep["missing.mp4|sitting"]["issues"]
    assert "not an .mp4" in rep["clip.avi|standing"]["issues"]
    assert "unknown category" in rep["x.mp4|dancing"]["issues"]
    assert "missing filename" in rep["|walking"]["issues"]
    assert all(not r["ok"] for r in rep.values() if r["category"] != "falling")


def test_exact_duplicates_are_rejected(vdir):
    a = make_video(vdir / "walking_1.mp4", seed=1)
    shutil.copy(a, vdir / "walking_copy.mp4")
    make_video(vdir / "walking_2.mp4", seed=2)
    rep = {r["filename"]: r for r in P.validate([row("walking_1.mp4", "walking", "A"),
                                                  row("walking_copy.mp4", "walking", "B"),
                                                  row("walking_2.mp4", "walking", "C")], vdir)}
    assert rep["walking_1.mp4"]["ok"] is True
    assert rep["walking_copy.mp4"]["ok"] is False and "duplicate" in rep["walking_copy.mp4"]["issues"]
    assert rep["walking_2.mp4"]["ok"] is True


def test_any_source_page_is_recorded_without_a_site_restriction(vdir):
    make_video(vdir / "a.mp4")
    r = row("a.mp4", "walking", "A", source_url="https://example.com/x")
    rep = P.validate([r], vdir)[0]
    assert rep["ok"] is True and "source_url" not in rep["warnings"]


def test_split_is_by_video_and_keeps_creators_together(vdir):
    rows = []
    for cat in P.CATEGORIES:
        for k in range(6):
            creator = f"creator_{k % 4}"          # several clips per creator, spanning categories
            rows.append({"filename": f"{cat}_{k}.mp4", "category": cat, "creator": creator})
    assign = P.split_videos(rows)
    assert set(assign) == {r["filename"] for r in rows}          # every video assigned exactly once
    by_creator = {}
    for r in rows:
        by_creator.setdefault(r["creator"], set()).add(assign[r["filename"]])
    assert all(len(v) == 1 for v in by_creator.values())          # no creator leaks across splits
    chk = P.check_split(rows, assign)
    assert chk["creator_in_two_splits"] == 0 and chk["video_in_two_splits"] == 0


def test_split_is_deterministic_and_roughly_proportional(vdir):
    rows = [{"filename": f"f{i}.mp4", "category": list(P.CATEGORIES)[i % 8], "creator": f"c{i}"} for i in range(160)]
    a, b = P.split_videos(rows), P.split_videos(rows)
    assert a == b
    shares = {s: sum(1 for v in a.values() if v == s) / len(a) for s in P.SPLIT_FRACTIONS}
    assert 0.5 < shares["train"] < 0.7 and 0.1 < shares["test"] < 0.3


def test_training_refuses_when_data_is_insufficient(vdir, tmp_path, capsys):
    make_video(vdir / "w1.mp4")
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "category", "source_url", "creator"])
        w.writeheader()
        w.writerow({"filename": "w1.mp4", "category": "walking",
                    "source_url": "https://example.com/clips/w1", "creator": "A"})
    out = tmp_path / "out"
    assert P.main(["split", "--manifest", str(manifest), "--video-dir", str(vdir), "--out", str(out)]) == 0
    assert P.main(["train", "--manifest", str(manifest), "--video-dir", str(vdir), "--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert "TRAINING NOT RUN" in text and "clips missing per category" in text


def test_readiness_lists_what_is_missing(vdir):
    rep = [{"ok": True, "category": "walking"}] * 5 + [{"ok": False, "category": "running"}]
    rd = P.readiness(rep)
    assert rd["ready"] is False and rd["valid_clips"] == 5 and rd["invalid_clips"] == 1
    assert "walking" not in rd["missing_per_class"] and rd["missing_per_class"]["running"] == 5


def test_metrics_match_hand_computed_values():
    y = ["walking", "walking", "running", "running", "sitting"]
    p = ["walking", "running", "running", "running", "sitting"]
    labels = ["walking", "running", "sitting"]
    res = P.evaluate_split(y, p, labels)
    assert res["accuracy"] == 0.8
    assert res["per_class"]["walking"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert res["per_class"]["running"]["precision"] == 0.6667 and res["per_class"]["running"]["recall"] == 1.0
    assert res["confusion_matrix"]["rows_true_cols_pred"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]


def test_classifier_pipeline_runs_on_separable_synthetic_features():
    """Pipeline plumbing only (synthetic features, not activity data)."""
    rng = np.random.default_rng(0)
    labels = ["walking", "running"]
    def block(lbl, n):
        return rng.normal(loc=2.0 * labels.index(lbl), scale=0.3, size=(n, 8))
    Xtr = np.vstack([block("walking", 10), block("running", 10)]); ytr = np.array(["walking"] * 10 + ["running"] * 10)
    Xva = np.vstack([block("walking", 4), block("running", 4)]); yva = np.array(["walking"] * 4 + ["running"] * 4)
    m = P.train_head(Xtr, ytr, Xva, yva)
    assert m["C"] in (0.01, 0.1, 1.0, 10.0)
    Xte = np.vstack([block("walking", 3), block("running", 3)]); yte = ["walking"] * 3 + ["running"] * 3
    pred = m["clf"].predict(m["scaler"].transform(Xte))
    assert P.evaluate_split(yte, list(pred), labels)["accuracy"] == 1.0


def test_sampling_and_no_frame_level_split():
    idx = P.sample_indices(100, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 99
    assert P.sample_indices(0) == []


def test_pipeline_has_no_link_to_anomaly_or_decision_code():
    import pathlib
    src = pathlib.Path(P.__file__).read_text(encoding="utf-8")
    for forbidden in ("from app", "import app", "decide_video", "anomaly_scorer", "server"):
        assert forbidden not in src
