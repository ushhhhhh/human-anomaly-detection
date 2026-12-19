"""Integration tests: the real pose worker (in the pose environment), the real model file and
real video frames, and the video pipeline end to end.

These are skipped automatically when the pose environment or the model file is not set up
(see app/README.md). They check that the machinery runs; they do NOT measure
sitting / standing / walking accuracy, which needs labelled clips."""
import inspect
from pathlib import Path

import cv2
import pytest
import yaml

from app import pose_bridge as pb
from app.pipeline import analyze_video

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "app_data/results/be17504e9a62/clip_avenue02.mp4"


def _cfg():
    return yaml.safe_load((ROOT / "configs/app.yaml").read_text(encoding="utf-8"))


def _ready():
    cfg = _cfg()
    return pb.pose_python(cfg["posture"]).is_file() and pb.pose_model(cfg["posture"]).is_file()


needs_pose = pytest.mark.skipif(not _ready(), reason="pose environment or model not set up (see app/README.md)")
needs_clip = pytest.mark.skipif(not CLIP.is_file(), reason="sample clip not present")


@needs_pose
def test_worker_check_reports_versions_and_model_hash():
    info = pb.worker_check(_cfg()["posture"])
    assert info["ok"] is True
    assert info["mediapipe"]
    assert info["model_sha256"].startswith("59929e1d")   # the model file recorded in the setup notes


@needs_pose
@needs_clip
def test_worker_returns_landmarks_for_real_frames(tmp_path):
    frames = [(i, round(i / 25, 2)) for i in (0, 13, 26, 39)]
    out = pb.run_worker(CLIP, frames, _cfg()["posture"], tmp_path)
    assert [f["frame"] for f in out["frames"]] == [0, 13, 26, 39]
    poses = [p for f in out["frames"] for p in f["poses"]]
    assert poses, "the worker found no people on four frames of a clip that has people"
    lm = poses[0]["lm"]
    assert set(lm) == {"0", "11", "12", "23", "24", "25", "26", "27", "28"}
    x, y, vis = lm["23"]
    assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= vis <= 1.0
    assert out["stats"]["frames_processed"] == 4
    assert out["stats"]["peak_rss_mb"] is None or out["stats"]["peak_rss_mb"] > 0


@needs_pose
def test_worker_reports_an_unreadable_video_as_an_error(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"not a video" * 100)
    with pytest.raises(pb.PoseError):
        pb.run_worker(bad, [(0, 0.0)], _cfg()["posture"], tmp_path / "w")


@needs_pose
@needs_clip
def test_pipeline_runs_the_posture_lane_on_a_real_clip(tmp_path):
    # a 5-second cut of a real clip keeps the test short
    cut = tmp_path / "cut.mp4"
    cap = cv2.VideoCapture(str(CLIP))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(cut), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(5 * fps)):
        ok, fr = cap.read()
        if not ok:
            break
        writer.write(fr)
    cap.release()
    writer.release()

    cfg = _cfg()
    cfg["activity"]["enabled"] = False
    res = analyze_video(cut, tmp_path / "out", cfg)
    p = res["posture"]
    assert p["status"] in ("ok", "no_observations"), p
    assert p["validated"] is False
    assert p["diagnostics"]["frames"] > 0 and p["diagnostics"]["poses"] > 0
    assert p["worker_stats"]["frames_processed"] == p["diagnostics"]["frames"]
    assert res["decision"]["status_label"]           # the anomaly decision still exists


def test_posture_is_not_passed_to_the_decision_engine():
    """Normal activity must never reach the anomaly decision: decide_video gets no posture input."""
    src = inspect.getsource(analyze_video)
    start = src.index("decide_video(")
    call = src[start:start + 300]                  # the call spans two lines
    assert "posture" not in call and "activity" not in call and "pose" not in call


def test_pipeline_result_keys_separate_the_lanes():
    src = inspect.getsource(analyze_video)
    for key in ('"people_counting"', '"posture"', '"activity"', '"camera_motion"', '"gesture_activity"'):
        assert key in src
