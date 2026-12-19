"""Tests for the on-demand experimental motion-pattern check (app/motion_lane.py).

Synthetic clips only. The check must never write result.json, alerts or the decision.
"""
import json
import uuid
from pathlib import Path

import numpy as np
import pytest

from app import motion_lane
from experiments.motion_pattern import motion_patterns as mp

EN_DASH = "–"
FLAG_TEXT = "POTENTIAL ANOMALY DETECTED " + EN_DASH + " REVIEW REQUIRED"


@pytest.fixture(autouse=True)
def _clear_active():
    motion_lane._active.clear()
    yield
    motion_lane._active.clear()


def _static_clip(path):
    import cv2
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    for _ in range(150):
        wr.write(frame)
    wr.release()
    return path


def _canned(outcome=mp.OUTCOME_FLAG, flagged=None, reason=""):
    windows = [{"t_start_s": float(i), "t_end_s": float(i + 1), "mean_motion": 1.0, "sudden_change": 0.1,
                "regions": 1.0, "camera_shift": 0.0} for i in range(6)]
    if flagged is None:
        flagged = [{"t_start_s": 2.0, "t_end_s": 4.0, "features": ["sudden_change"],
                    "reason": "sudden_change z=5.0 (value 2.50)"}]
    return {"outcome": outcome, "reason": reason, "flagged": flagged, "windows": windows,
            "repeat": {"value": 0.42, "note": "peak autocorrelation"}, "clip": "v.avi",
            "not_measured": ["facial expressions", "shouting or other audio", "physical contact"]}


def _run_with(out_dir, monkeypatch, result=None, exc=None, aid="a1", video=None):
    if exc is not None:
        def boom(_path):
            raise exc
        monkeypatch.setattr(mp, "analyse_clip", boom)
    else:
        monkeypatch.setattr(mp, "analyse_clip", lambda _path: result)
    run_id = uuid.uuid4().hex[:12]
    motion_lane._active[aid] = run_id
    motion_lane._run(aid, run_id, video or out_dir / "v.avi", out_dir)
    return run_id


def test_outcome_wording_uses_en_dash_as_approved():
    assert mp.OUTCOME_FLAG == FLAG_TEXT


def test_real_run_on_static_clip_writes_measured_result(tmp_path):
    out = tmp_path / "a1"
    out.mkdir()
    video = _static_clip(out / "v.avi")
    run_id = uuid.uuid4().hex[:12]
    motion_lane._active["a1"] = run_id
    motion_lane._run("a1", run_id, video, out)

    data = json.loads((out / motion_lane.RESULT_FILE).read_text(encoding="utf-8"))
    assert data["schema"] == motion_lane.SCHEMA
    assert data["experimental"] is True and data["validated"] is False
    assert data["label"] == motion_lane.LABEL
    assert "NOT VALIDATED" in data["disclaimer"]
    assert data["run_id"] == run_id
    assert data["outcome"] == mp.OUTCOME_INSUFFICIENT  # a static clip has no visible motion
    assert not (out / motion_lane.ERROR_FILE).exists()
    assert "a1" not in motion_lane._active  # run slot released


def test_payload_has_no_alert_or_decision_fields(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    _run_with(out, monkeypatch, result=_canned())
    data = json.loads((out / motion_lane.RESULT_FILE).read_text(encoding="utf-8"))
    banned = {"alerts", "alert_count", "alerts_created", "decision", "status", "status_label", "events",
              "anomaly", "stats", "level", "category", "review_status"}
    assert banned.isdisjoint(data.keys())


def test_flagged_windows_keep_timestamps_and_measured_reason(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    _run_with(out, monkeypatch, result=_canned())
    data = json.loads((out / motion_lane.RESULT_FILE).read_text(encoding="utf-8"))
    assert data["outcome"] == FLAG_TEXT
    f = data["flagged"][0]
    assert (f["t_start_s"], f["t_end_s"]) == (2.0, 4.0)
    assert f["features"] == ["sudden_change"]
    assert "z=5.0" in f["reason"]
    assert data["windows_total"] == 6


def test_ordinary_outcome_is_not_flagged_wording(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    _run_with(out, monkeypatch, result=_canned(outcome=mp.OUTCOME_ORDINARY, flagged=[]))
    data = json.loads((out / motion_lane.RESULT_FILE).read_text(encoding="utf-8"))
    assert data["outcome"] == mp.OUTCOME_ORDINARY
    assert data["flagged"] == []


def test_camera_dominated_clip_reports_insufficient_with_reason(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    res = _canned(outcome=mp.OUTCOME_INSUFFICIENT, flagged=[],
                  reason="camera motion in 100% of windows; motion patterns cannot be separated from camera movement")
    _run_with(out, monkeypatch, result=res)
    data = json.loads((out / motion_lane.RESULT_FILE).read_text(encoding="utf-8"))
    assert data["outcome"] == mp.OUTCOME_INSUFFICIENT
    assert "camera" in data["reason"]
    assert data["camera_windows_share"] == 0.0  # canned windows carry no camera shift


def test_failed_run_keeps_earlier_result_and_reports_error(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    first = _run_with(out, monkeypatch, result=_canned())
    second_exc = RuntimeError("decoder failed")
    _run_with(out, monkeypatch, exc=second_exc)

    s = motion_lane.status("a1", out)
    assert s["state"] == "error"
    assert s["showing"] == "earlier"
    assert s["result"]["run_id"] == first
    assert "decoder failed" in s["error"]["message"]

    # a later successful run clears the error and shows the latest result
    _run_with(out, monkeypatch, result=_canned(outcome=mp.OUTCOME_ORDINARY, flagged=[]))
    s = motion_lane.status("a1", out)
    assert s["state"] == "done" and s["showing"] == "latest"
    assert s["error"] is None
    assert not (out / motion_lane.ERROR_FILE).exists()


def test_status_while_running_shows_earlier_result(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    first = _run_with(out, monkeypatch, result=_canned())
    motion_lane._active["a1"] = "newrun"
    s = motion_lane.status("a1", out)
    assert s["state"] == "running" and s["running"] is True
    assert s["showing"] == "earlier"
    assert s["result"]["run_id"] == first


def test_second_start_is_refused_while_a_run_is_active(tmp_path):
    motion_lane._active["a1"] = "busy"
    with pytest.raises(RuntimeError, match="already running"):
        motion_lane.start("a1", tmp_path / "v.avi", tmp_path)


def test_status_before_any_run(tmp_path):
    s = motion_lane.status("a1", tmp_path)
    assert s["state"] == "not_run" and s["showing"] == "none" and s["result"] is None


def test_run_does_not_recreate_a_deleted_analysis_folder(tmp_path, monkeypatch):
    gone = tmp_path / "deleted"
    _run_with(gone, monkeypatch, result=_canned())  # must not raise
    assert not gone.exists()
    assert "a1" not in motion_lane._active


def test_result_json_and_other_analysis_files_are_untouched(tmp_path, monkeypatch):
    out = tmp_path / "a1"
    out.mkdir()
    sentinel = b'{"sentinel": true, "alerts": []}'
    (out / "result.json").write_bytes(sentinel)
    (out / "frame.jpg").write_bytes(b"jpg-bytes")
    _run_with(out, monkeypatch, result=_canned())
    _run_with(out, monkeypatch, exc=RuntimeError("x"))
    assert (out / "result.json").read_bytes() == sentinel
    assert (out / "frame.jpg").read_bytes() == b"jpg-bytes"


def test_motion_lane_has_no_import_of_alert_or_decision_code():
    src = Path(motion_lane.__file__).read_text(encoding="utf-8")
    for module in ("app.storage", "app.decision", "app.anomaly", "app.pipeline", "app.server", "app.detection"):
        assert f"from {module}" not in src and f"import {module}" not in src
