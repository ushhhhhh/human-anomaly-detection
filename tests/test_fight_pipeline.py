"""Tests for the fight / non-fight Colab pipeline code. Synthetic data only; no videos, no downloads."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.fight_colab import fight_pipeline as fp


# ----------------------------------------------------------------- labels
@pytest.mark.parametrize("name,expected", [
    ("Fight", 1), ("fights", 1), ("NonFight", 0), ("Non-Fight", 0), ("non_fight", 0),
    ("NonFighting", 0), ("Normal", 0), ("violence", None), ("walking", None),
])
def test_folder_names_map_to_labels_without_mixing_nonfight_and_fight(name, expected):
    assert fp.label_from_folder(name) == expected


def test_label_from_path_uses_nearest_labelled_ancestor():
    assert fp.label_from_path("train/Fight/clip_001.avi") == (1, "Fight")
    assert fp.label_from_path("val/NonFight/a.mp4") == (0, "NonFight")
    assert fp.label_from_path("misc/unknown/a.mp4") == (None, "")


def test_split_hint_from_dataset_folders():
    assert fp.split_hint_from_path("train/Fight/a.avi") == "train"
    assert fp.split_hint_from_path("Validation/NonFight/a.avi") == "val"
    assert fp.split_hint_from_path("Fight/a.avi") == ""


# ----------------------------------------------------------------- discovery
def test_discover_finds_labelled_videos_and_reports_skipped(tmp_path):
    (tmp_path / "train" / "Fight").mkdir(parents=True)
    (tmp_path / "train" / "NonFight").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "train" / "Fight" / "f1.avi").write_bytes(b"x")
    (tmp_path / "train" / "NonFight" / "n1.mp4").write_bytes(b"x")
    (tmp_path / "other" / "stray.mp4").write_bytes(b"x")
    (tmp_path / "train" / "Fight" / "notes.txt").write_text("not a video")
    rows, skipped = fp.discover(tmp_path)
    assert {(r["relative_path"], r["label"], r["split_hint"]) for r in rows} == {
        ("train/Fight/f1.avi", 1, "train"), ("train/NonFight/n1.mp4", 0, "train")}
    assert [s["relative_path"] for s in skipped] == ["other/stray.mp4"]


def test_discover_reads_source_groups_csv(tmp_path):
    (tmp_path / "Fight").mkdir()
    (tmp_path / "Fight" / "a.mp4").write_bytes(b"x")
    groups = tmp_path / "groups.csv"
    groups.write_text("relative_path,source_group\nFight/a.mp4,cam-7\n", encoding="utf-8")
    rows, _ = fp.discover(tmp_path, groups)
    assert rows[0]["source_group"] == "cam-7"


# ----------------------------------------------------------------- splitting
def _row(path, label, group="", hint=""):
    return {"relative_path": path, "label": label, "label_name": fp.CLASS_MAP[label],
            "source_group": group, "split_hint": hint}


def test_grouped_split_never_puts_one_source_in_two_splits():
    rows = [_row(f"s{g}/c{i}.mp4", g % 2, group=f"src{g}") for g in range(20) for i in range(3)]
    info = fp.assign_splits(rows, seed=1)
    assert info["leaking_groups"] == []
    assert fp.leaking_groups(rows) == []
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    assert info["splits_missing_a_class"] == []


def test_each_split_gets_both_classes_when_the_data_allows():
    rows = [_row(f"f{g}/c{i}.mp4", 1, group=f"fight{g}") for g in range(4) for i in range(2)]
    rows += [_row(f"n{g}/c{i}.mp4", 0, group=f"non{g}") for g in range(4) for i in range(2)]
    info = fp.assign_splits(rows, fractions={"train": 0.5, "val": 0.25, "test": 0.25}, seed=0)
    assert info["splits_missing_a_class"] == []
    assert info["leaking_groups"] == []


def test_source_group_mixing_labels_is_rejected():
    rows = [_row("a.mp4", 1, group="same"), _row("b.mp4", 0, group="same")]
    with pytest.raises(ValueError):
        fp.assign_splits(rows)


def test_dataset_split_hints_are_used_when_present():
    rows = [_row("train/Fight/a.avi", 1, hint="train"), _row("val/NonFight/b.avi", 0, hint="val"),
            _row("test/Fight/c.avi", 1, hint="test"), _row("test/NonFight/d.avi", 0, hint="test")]
    info = fp.assign_splits(rows)
    assert info["method"] == "dataset-provided split folders"
    assert [r["split"] for r in rows] == ["train", "val", "test", "test"]


def test_leak_detector_flags_group_split_across_two_splits():
    rows = [_row("a.mp4", 1, group="same-person"), _row("b.mp4", 0, group="same-person")]
    rows[0]["split"], rows[1]["split"] = "train", "test"
    assert fp.leaking_groups(rows) == ["same-person"]


def test_groups_without_source_are_counted():
    rows = [_row("a.mp4", 1), _row("b.mp4", 0, group="g")]
    assert fp.groups_without_source(rows) == 1


# ----------------------------------------------------------------- frames
def test_frame_indices_are_spread_and_ordered():
    idx = fp.frame_indices(100, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 99
    assert np.all(np.diff(idx) >= 0)


def test_frame_indices_short_clip_repeats_frames_and_empty_clip_raises():
    idx = fp.frame_indices(3, 16)
    assert idx.min() == 0 and idx.max() == 2 and len(idx) == 16
    with pytest.raises(ValueError):
        fp.frame_indices(0)


# ----------------------------------------------------------------- metrics (hand-computed)
def test_binary_metrics_hand_computed_example():
    # truth: 4 fights, 4 non-fights. predictions: 3 fights caught, 1 fight missed,
    # 1 non-fight flagged, 3 non-fights correct.
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p = [1, 1, 1, 0, 1, 0, 0, 0]
    m = fp.binary_metrics(y, p)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 1, 3, 1)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["false_positive_rate"] == pytest.approx(0.25)
    assert m["false_negative_rate"] == pytest.approx(0.25)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[3, 1], [1, 3]]


def test_binary_metrics_undefined_values_are_none_not_zero():
    m = fp.binary_metrics([0, 0, 0], [0, 0, 0])  # no fights: precision and recall undefined
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None
    assert m["false_positive_rate"] == 0.0


def test_threshold_is_chosen_on_validation_scores_only():
    y_val = [0, 0, 1, 1]
    p_val = [0.1, 0.4, 0.6, 0.9]
    t, m = fp.choose_threshold(y_val, p_val)
    assert m["f1"] == pytest.approx(1.0)
    assert 0.4 < t <= 0.6


# ----------------------------------------------------------------- model + training
def test_temporal_head_output_shape():
    import torch
    model = fp.build_temporal_head()
    out = model(torch.zeros(5, fp.N_FRAMES, fp.FEATURE_DIM))
    assert tuple(out.shape) == (5,)


def _synthetic(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, fp.N_FRAMES, fp.FEATURE_DIM)).astype(np.float32)
    X[y == 1, :, :8] += 2.0  # separable signal in a few dimensions
    return X, y


def test_train_head_learns_separable_data_and_resumes_from_checkpoint(tmp_path):
    X, y = _synthetic()
    ck = tmp_path / "ck.pt"
    res = fp.train_head(X[:40], y[:40], X[40:], y[40:], ck, epochs=3, batch=16, log=lambda *_: None)
    assert ck.exists() and len(res["history"]) == 3
    # resume: asking for more epochs continues from the checkpoint instead of starting over
    res2 = fp.train_head(X[:40], y[:40], X[40:], y[40:], ck, epochs=5, batch=16, log=lambda *_: None)
    assert [h["epoch"] for h in res2["history"]][:3] == [1, 2, 3]
    assert res2["history"][-1]["epoch"] == 5
    probs = fp.predict_proba(res2["model"], X[40:])
    assert probs.shape == (20,) and np.all((probs >= 0) & (probs <= 1))


def test_train_head_refuses_single_class_training_data(tmp_path):
    X, _ = _synthetic(10)
    with pytest.raises(ValueError):
        fp.train_head(X, np.ones(10, dtype=int), X, np.ones(10, dtype=int), tmp_path / "c.pt", epochs=1,
                      log=lambda *_: None)


def test_export_bundle_writes_only_model_config_mapping_and_reports(tmp_path):
    X, y = _synthetic(30)
    res = fp.train_head(X[:20], y[:20], X[20:], y[20:], tmp_path / "ck.pt", epochs=2, batch=8,
                        log=lambda *_: None)
    rows = [{"relative_path": f"v{i}.mp4", "split": "test", "source_group": "", "label_name": fp.CLASS_MAP[int(y[i])],
             "label": int(y[i])} for i in range(20, 30)]
    probs = fp.predict_proba(res["model"], X[20:])
    per = fp.per_video_table(rows, probs, res["threshold"])
    tm = fp.binary_metrics(y[20:], (probs >= res["threshold"]).astype(int))
    out = tmp_path / "export"
    fp.export_bundle(out, res["model"], res["threshold"], {"datasets": "synthetic", "split_method": "test",
                                                          "no_source_info": 10}, {"val": res["val_metrics"], "test": tm}, per)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["class_map.json", "config.json", "fight_head.pt", "metrics.json",
                     "per_video_predictions.csv", "report.md"]
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["review_text"] == "Potential Fight Detected - Review Required"
    for r in per:  # review text appears exactly on fight predictions, never on non-fight ones
        assert (r["review_text"] == "Potential Fight Detected - Review Required") == (r["prediction"] == "fight")
    assert "Threshold" in (out / "report.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------- clip health
def test_probe_clip_flags_empty_and_unreadable_files(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"this is not a video" * 50)
    assert fp.probe_clip(empty)["ok"] is False
    assert fp.probe_clip(garbage)["ok"] is False


def test_probe_clip_accepts_a_valid_synthetic_video(tmp_path):
    import cv2
    path = tmp_path / "ok.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    w.release()
    info = fp.probe_clip(path)
    assert info["ok"] is True and info["frames_decoded"] == 20
    assert info["duration_s"] == pytest.approx(2.0, abs=0.2)


def test_sha256_file_detects_identical_copies(tmp_path):
    a, b, c = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "c.bin"
    a.write_bytes(b"same"); b.write_bytes(b"same"); c.write_bytes(b"different")
    assert fp.sha256_file(a) == fp.sha256_file(b) != fp.sha256_file(c)


def test_load_groups_keys_match_manifest_paths(tmp_path):
    g = tmp_path / "groups.csv"
    g.write_text("relative_path,source_group\nrwf2000/Fight/a.avi,cam-7\n", encoding="utf-8")
    assert fp.load_groups(g) == {"rwf2000/Fight/a.avi": "cam-7"}
    assert fp.load_groups(tmp_path / "missing.csv") == {}
