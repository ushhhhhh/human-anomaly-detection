"""Tests for EXPERIMENTAL activity recognition (app/activity.py).

Mapping, windowing, summary and no-download rules are tested offline with a stub model.
One test runs the real cached S3D model on a short synthetic clip (skipped if the
weights are not cached). These tests make no claim about accuracy."""
import inspect
import pathlib

import cv2
import numpy as np
import pytest
import yaml

from app import activity as A
from app import decision

CFG = {"window_s": 3.0, "stride_s": 2.0, "min_confidence": 0.5, "min_share": 0.4}


@pytest.fixture(scope="module")
def classes():
    return A.kinetics_classes()


def probs_for(classes, top, p=0.9):
    v = np.full(len(classes), (1 - p) / (len(classes) - 1), np.float32)
    v[classes.index(top)] = p
    return v


# ----------------------------------------------------------------- mapping integrity
def test_every_mapped_name_is_a_real_kinetics_class(classes):
    A.check_mapping()
    for names in A.MAPPED.values():
        for n in names:
            assert n in classes


def test_only_running_and_boxing_are_app_labels():
    assert set(A.MAPPED) == {"running", "boxing"}
    assert A.MAPPED["running"] == ["jogging", "running on treadmill"]
    assert A.MAPPED["boxing"] == ["punching bag", "punching person (boxing)"]


def test_contact_and_sport_classes_are_never_violence(classes):
    mapped = {n for names in A.MAPPED.values() for n in names}
    for n in ("wrestling", "arm wrestling", "sword fighting", "slapping"):
        assert n in classes                  # they exist in Kinetics ...
        assert n not in mapped               # ... and are never mapped to an app category
        assert A.app_label_for(n) is None
    assert "fighting" not in A.MAPPED and "violence" not in A.MAPPED


def test_unsupported_activities_are_never_produced(classes):
    for n in A.NOT_RECOGNISED_BY_THIS_MODEL:
        assert A.app_label_for(n) is None
    assert set(A.NOT_RECOGNISED_BY_THIS_MODEL) == {"walking", "standing", "sitting", "falling", "fighting"}


def test_label_text_only_for_mapped_labels():
    assert set(A.LABEL_TEXT) == set(A.MAPPED)


def test_broken_mapping_is_detected(monkeypatch):
    monkeypatch.setitem(A.MAPPED, "running", ["jogging", "not a kinetics class"])
    with pytest.raises(ValueError):
        A.check_mapping()


# ----------------------------------------------------------------- windows
def test_windows_fit_inside_the_video_and_are_ordered():
    wins = A.plan_windows(n_frames=300, fps=25.0, window_s=3.0, stride_s=2.0)
    assert wins and all(len(w["idx"]) == A.N_FRAMES for w in wins)
    assert all(w["idx"] == sorted(w["idx"]) and w["idx"][-1] < 300 for w in wins)
    starts = [w["start_s"] for w in wins]
    assert starts == sorted(starts) and abs(starts[1] - starts[0] - 2.0) < 1e-6
    assert wins[0]["end_s"] - wins[0]["start_s"] == pytest.approx(3.0)


def test_too_short_video_has_no_windows():
    assert A.plan_windows(n_frames=30, fps=25.0, window_s=3.0, stride_s=2.0) == []
    assert A.plan_windows(0, 25.0, 3.0, 2.0) == []


# ----------------------------------------------------------------- per-window decisions
def test_mapped_top_class_with_enough_confidence_is_recognised(classes):
    w = {"start_s": 0.0, "end_s": 3.0}
    r = A.window_result(probs_for(classes, "jogging", 0.8), classes, w, 0.5)
    assert r["label"] == "running" and r["confidence"] == 0.8 and r["top_kinetics"][0]["class"] == "jogging"


def test_low_confidence_is_not_forced_into_a_label(classes):
    w = {"start_s": 0.0, "end_s": 3.0}
    r = A.window_result(probs_for(classes, "punching bag", 0.3), classes, w, 0.5)
    assert r["label"] is None and r["confidence"] is None


def test_wrestling_with_high_confidence_is_not_violence(classes):
    w = {"start_s": 0.0, "end_s": 3.0}
    r = A.window_result(probs_for(classes, "wrestling", 0.95), classes, w, 0.5)
    assert r["label"] is None and r["top_kinetics"][0]["class"] == "wrestling"


# ----------------------------------------------------------------- summary
def _w(label=None, top1=0.9, start=0.0):
    return {"start_s": start, "end_s": start + 3.0, "label": label, "confidence": top1 if label else None,
            "label_text": A.LABEL_TEXT.get(label), "top1_prob": top1, "top_kinetics": []}


def test_summary_recognises_a_majority_label_with_segments():
    wins = [_w("running", 0.8, 0), _w("running", 0.7, 2), _w(None, 0.2, 4), _w("running", 0.9, 6)]
    s = A.summarize(wins, CFG)
    assert s["status"] == "recognised" and s["label"] == "running"
    assert s["share"] == 0.75 and s["confidence"] == pytest.approx(0.8)
    assert s["segments"][0]["start_s"] == 0.0 and s["segments"][0]["end_s"] == 5.0


def test_mixed_labels_below_share_are_not_recognised():
    wins = [_w("running", 0.8, 0), _w("boxing", 0.8, 2), _w(None, 0.2, 4), _w(None, 0.2, 6), _w(None, 0.2, 8)]
    s = A.summarize(wins, CFG)
    assert s["status"] == "not_recognised" and "not recognised" in s["summary"].lower()


def test_low_confidence_everywhere_is_insufficient_confidence():
    wins = [_w(None, 0.2, t) for t in (0, 2, 4)]
    s = A.summarize(wins, CFG)
    assert s["status"] == "insufficient_confidence" and "Insufficient confidence" in s["summary"]


def test_no_windows_is_insufficient_evidence():
    assert A.summarize([], CFG)["status"] == "insufficient_evidence"


# ----------------------------------------------------------------- combined reading (no alerts)
@pytest.mark.parametrize("act, status, events, level", [
    ({"status": "recognised", "label": "boxing"}, "ok", [], "none"),
    ({"status": "recognised", "label": "boxing"}, "ok", [{"start_s": 3, "end_s": 6}], "review"),
    ({"status": "recognised", "label": "running"}, "ok", [], "none"),
    ({"status": "not_recognised"}, "ok", [{"start_s": 3, "end_s": 6}], "review"),
    ({"status": "not_recognised"}, "ok", [], "none"),
    ({"status": "recognised", "label": "running"}, "insufficient_evidence", [], "info"),
])
def test_combined_reading_levels(act, status, events, level):
    c = A.combined_reading(act, status, events)
    assert c["level"] == level
    assert "alert" not in c["text"].lower()
    assert c["note"].startswith("Activity and anomaly are independent")


def test_running_or_boxing_is_never_called_suspicious():
    for label in ("running", "boxing"):
        c = A.combined_reading({"status": "recognised", "label": label}, "ok", [{"start_s": 1, "end_s": 4}])
        assert "not suspicious" in c["text"] and "suspicious" not in c["text"].replace("not suspicious", "")


# ----------------------------------------------------------------- weights: never downloaded
def test_missing_weights_raise_without_downloading(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "weights_path", lambda: tmp_path / "missing.pth")
    A._MODEL.pop("model", None)
    with pytest.raises(A.WeightsUnavailable, match="not found"):
        A.load_model()
    assert not (tmp_path / "missing.pth").exists()


def test_corrupt_weights_fail_the_checksum(monkeypatch, tmp_path):
    bad = tmp_path / "s3d.pth"
    bad.write_bytes(b"not the real weights")
    monkeypatch.setattr(A, "weights_path", lambda: bad)
    A._MODEL.pop("model", None)
    with pytest.raises(A.WeightsUnavailable, match="checksum"):
        A.load_model()


# ----------------------------------------------------------------- end to end (stub model, no weights)
def make_video(path, seconds=10.0, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(int(seconds * fps)):
        w.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    w.release()
    return path


def stub_bundle(classes, top):
    import torch

    class Stub(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], len(classes))
            out[:, classes.index(top)] = 8.0
            return out
    return {"torch": torch, "model": Stub().eval(), "classes": classes}


def test_analyse_activity_end_to_end_with_stub(tmp_path, classes):
    v = make_video(tmp_path / "clip.mp4")
    out = A.analyse_activity(v, 10.0, 100, CFG, bundle=stub_bundle(classes, "jogging"))
    assert out["status"] == "recognised" and out["label"] == "running"
    assert out["n_windows"] == out["n_planned"] > 0
    assert all(w["label"] == "running" for w in out["windows"])
    assert out["model"].startswith("torchvision S3D") and out["device"] == "CPU"


def test_unsupported_top_class_is_reported_as_not_recognised(tmp_path, classes):
    v = make_video(tmp_path / "clip.mp4")
    out = A.analyse_activity(v, 10.0, 100, CFG, bundle=stub_bundle(classes, "wrestling"))
    assert out["status"] == "not_recognised"
    assert out["windows"][0]["top_kinetics"][0]["class"] == "wrestling"


@pytest.mark.skipif(not A.weights_path().exists(), reason="S3D weights not in the local cache")
def test_real_cached_model_produces_valid_probabilities(tmp_path):
    v = make_video(tmp_path / "clip.mp4", seconds=6.0)
    bundle = A.load_model()
    clip = A._prepare([cv2.cvtColor(np.full((120, 160, 3), 90, np.uint8), cv2.COLOR_BGR2RGB)] * A.N_FRAMES)
    p = A.predict_probs(bundle, clip)
    assert p.shape == (400,) and abs(float(p.sum()) - 1.0) < 1e-3
    out = A.analyse_activity(v, 10.0, 60, CFG)
    assert out["n_windows"] >= 1 and out["seconds_per_window"] > 0


# ----------------------------------------------------------------- preservation
def test_anomaly_thresholds_and_decision_engine_are_unchanged():
    cfg = yaml.safe_load(open(pathlib.Path(__file__).resolve().parents[1] / "configs/app.yaml"))
    an = cfg["anomaly"]
    assert an["z_threshold"] == 3.5 and an["min_event_s"] == 1.0 and an["merge_gap_s"] == 1.0
    assert an["smoothing_s"] == 1.5
    assert "activity" not in inspect.signature(decision.decide_video).parameters
    assert "activity" not in inspect.signature(decision.decide_image).parameters
    src = pathlib.Path(decision.__file__).read_text(encoding="utf-8")
    assert "app.activity" not in src and "from app import activity" not in src


# ----------------------------------------------------------------- long, empty, corrupt, short inputs
def test_long_video_is_capped_and_the_cap_is_reported(tmp_path, classes):
    v = make_video(tmp_path / "long.mp4", seconds=10.0, fps=10)
    cfg = {**CFG, "max_seconds": 4}
    out = A.analyse_activity(v, 10.0, 100, cfg, bundle=stub_bundle(classes, "jogging"))
    assert out["truncated"] is True and out["analysed_s"] == 4.0
    assert all(w["end_s"] <= 4.0 + 1e-6 for w in out["windows"])
    assert "first 4 s" in out["truncation_note"] and "10 s video" in out["truncation_note"]


def test_video_within_the_cap_is_not_marked_truncated(tmp_path, classes):
    v = make_video(tmp_path / "ok.mp4", seconds=6.0, fps=10)
    out = A.analyse_activity(v, 10.0, 60, CFG, bundle=stub_bundle(classes, "jogging"))
    assert out["truncated"] is False and out["truncation_note"] is None


def test_corrupted_file_gives_insufficient_evidence_not_a_crash(tmp_path, classes):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"\x00\x01 not a video at all " * 500)
    out = A.analyse_activity(bad, 25.0, 250, CFG, bundle=stub_bundle(classes, "jogging"))
    assert out["status"] == "insufficient_evidence" and out["n_windows"] == 0


def test_empty_file_gives_insufficient_evidence(tmp_path, classes):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    out = A.analyse_activity(empty, 25.0, 250, CFG, bundle=stub_bundle(classes, "jogging"))
    assert out["status"] == "insufficient_evidence"


def test_short_video_gives_insufficient_evidence(tmp_path, classes):
    v = make_video(tmp_path / "short.mp4", seconds=2.0, fps=10)      # shorter than the 3 s window
    out = A.analyse_activity(v, 10.0, 20, CFG, bundle=stub_bundle(classes, "jogging"))
    assert out["status"] == "insufficient_evidence" and out["windows"] == []


def test_segment_timestamps_follow_the_labelled_windows():
    wins = [_w("boxing", 0.9, 0), _w("boxing", 0.9, 2), _w(None, 0.2, 4), _w("boxing", 0.9, 6)]
    segs = A._segments(wins, "boxing")
    assert len(segs) == 2
    assert (segs[0]["start_s"], segs[0]["end_s"], segs[0]["windows"]) == (0, 5.0, 2)
    assert (segs[1]["start_s"], segs[1]["end_s"], segs[1]["windows"]) == (6, 9.0, 1)


def test_activity_info_is_plain_and_honest(tmp_path):
    info = A.activity_info({**CFG, "max_seconds": 120})
    for k, v in info.items():
        assert isinstance(v, (str, int, float, bool, type(None))), k   # renders in the Models card
    assert "walking" in info["not_recognised_by_model"]
    assert "Not evaluated on labelled activity clips" in info["evaluation"]
    assert str(tmp_path) not in str(info)                              # no absolute local path


def test_capability_wording_matches_what_the_model_can_do():
    rows = {r["capability"]: r for r in decision.SUPPORTED}
    walk = rows["Walking / standing / sitting / falling"]
    assert walk["status"] == "not supported"
    assert "no pose or action model" not in walk["how"]
    assert rows["Running (activity model, experimental)"]["status"] == "experimental"
    assert rows["Boxing / punching (activity model, experimental)"]["status"] == "experimental"
    for r in rows.values():
        if any(w in r["capability"].lower() for w in ("walking", "standing", "sitting", "falling")):
            assert r["status"] == "not supported", r["capability"]
