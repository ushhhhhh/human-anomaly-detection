"""Unit tests for the pose bridge (app/pose_bridge.py): configuration, status messages,
landmark-to-feature conversion and linking poses to tracked people. Synthetic inputs only;
the real worker and the real video pipeline are covered in test_pose_integration.py."""
from pathlib import Path

import pytest

from app import pose_bridge as pb


def _lm(**pts):
    """pts: name -> (x, y, vis). Builds the worker's landmark dict for the indices used."""
    idx = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_hip": 23, "r_hip": 24,
           "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28}
    base = {k: (0.5, 0.5, 0.99) for k in idx}
    base.update(pts)
    return {str(idx[k]): list(v) for k, v in base.items()}


def _standing_pose(vis_knee=0.95, vis_ankle=0.95):
    # image 100x200: shoulders at y=40, hips at y=100, knees at y=140, ankles at y=190
    return {"lm": _lm(l_shoulder=(0.45, 0.2, 0.99), r_shoulder=(0.55, 0.2, 0.99),
                      l_hip=(0.46, 0.5, 0.99), r_hip=(0.54, 0.5, 0.99),
                      l_knee=(0.46, 0.7, vis_knee), r_knee=(0.54, 0.7, vis_knee),
                      l_ankle=(0.46, 0.95, vis_ankle), r_ankle=(0.54, 0.95, vis_ankle))}


# ---------------------------------------------------------------- configuration
def test_python_path_is_configurable_and_relative_to_the_project(monkeypatch):
    monkeypatch.delenv("HAD_POSE_PYTHON", raising=False)
    cfg = {"python": ".pose-venv/Scripts/python.exe"}
    assert pb.pose_python(cfg) == pb.PROJECT_ROOT / ".pose-venv/Scripts/python.exe"


def test_environment_variable_overrides_the_config(monkeypatch, tmp_path):
    fake = tmp_path / "python.exe"
    monkeypatch.setenv("HAD_POSE_PYTHON", str(fake))
    assert pb.pose_python({"python": ".pose-venv/Scripts/python.exe"}) == fake


def test_model_path_is_configurable(monkeypatch, tmp_path):
    monkeypatch.delenv("HAD_POSE_MODEL", raising=False)
    assert pb.pose_model({"model_path": "models/pose/pose_landmarker_lite.task"}).name == "pose_landmarker_lite.task"
    monkeypatch.setenv("HAD_POSE_MODEL", str(tmp_path / "other.task"))
    assert pb.pose_model({}).name == "other.task"


def test_no_absolute_path_to_the_developer_machine_is_hard_coded():
    src = Path(pb.__file__).read_text(encoding="utf-8")
    assert "C:/Users" not in src and "C:\\Users" not in src and "pose_bench" not in src


def test_disabled_posture_says_so(monkeypatch):
    st = pb.backend_status({"enabled": False})
    assert st["status"] == "disabled" and st["validated"] is False


def test_missing_environment_gives_a_setup_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("HAD_POSE_PYTHON", str(tmp_path / "missing" / "python.exe"))
    st = pb.backend_status({"enabled": True, "model_path": "models/pose/pose_landmarker_lite.task"})
    assert st["status"] == "unavailable"
    assert "Pose environment not found" in st["summary"] and "README" in st["summary"]


def test_missing_model_gives_a_setup_hint(monkeypatch, tmp_path):
    py = tmp_path / "python.exe"
    py.write_bytes(b"")
    monkeypatch.setenv("HAD_POSE_PYTHON", str(py))
    monkeypatch.setenv("HAD_POSE_MODEL", str(tmp_path / "none.task"))
    st = pb.backend_status({"enabled": True})
    assert st["status"] == "unavailable" and "Pose model file not found" in st["summary"]


def test_a_broken_environment_is_reported_not_crashed(monkeypatch, tmp_path):
    py = tmp_path / "python.exe"
    py.write_bytes(b"")   # exists but is not a working interpreter
    model = tmp_path / "m.task"
    model.write_bytes(b"x")
    monkeypatch.setenv("HAD_POSE_PYTHON", str(py))
    monkeypatch.setenv("HAD_POSE_MODEL", str(model))
    st = pb.backend_status({"enabled": True})
    assert st["status"] == "unavailable"


def test_analyse_posture_without_environment_does_not_run_anything(monkeypatch, tmp_path):
    monkeypatch.setenv("HAD_POSE_PYTHON", str(tmp_path / "nope.exe"))
    st = pb.analyse_posture(Path("x.mp4"), [], {"enabled": True}, tmp_path / "pose")
    assert st["status"] == "unavailable" and st["people"] == []
    assert not (tmp_path / "pose").exists()


# ---------------------------------------------------------------- landmarks to features
def test_standing_person_features_in_pixels():
    f = pb._pose_features(_standing_pose(), w=100, h=200)
    assert f["knee_visible"] and f["ankle_visible"]
    assert f["torso_px"] == pytest.approx(60.0, abs=0.5)       # shoulders y=40 to hips y=100
    assert f["knee_ratio"] == pytest.approx((140 - 100) / 60, abs=0.05)
    assert f["hip_x"] == pytest.approx(50.0, abs=0.5)


def test_hidden_knees_are_marked_not_visible_and_have_no_ratio():
    f = pb._pose_features(_standing_pose(vis_knee=0.1), w=100, h=200)
    assert f["knee_visible"] is False and f["knee_ratio"] is None


def test_a_pose_without_hips_or_shoulders_is_not_measured():
    p = _standing_pose()
    p["lm"]["23"][2] = 0.1
    assert pb._pose_features(p, w=100, h=200) is None


def test_a_tiny_torso_is_not_measured():
    p = {"lm": _lm(l_shoulder=(0.5, 0.5, 0.99), r_shoulder=(0.5, 0.5, 0.99),
                   l_hip=(0.5, 0.5, 0.99), r_hip=(0.5, 0.5, 0.99))}
    assert pb._pose_features(p, w=100, h=200) is None


# ---------------------------------------------------------------- linking poses to tracked people
def _det_sample(frame, t, boxes_ids):
    dets = [{"label": "person", "score": 0.9, "box": list(b)} for b, _ in boxes_ids]
    return {"t": t, "frame": frame, "people": len(boxes_ids), "dets": dets,
            "ids": [i for _, i in boxes_ids]}


def test_poses_are_linked_to_the_person_box_that_contains_them():
    worker = {"frames": [{"frame": 10, "t": 0.4, "w": 100, "h": 200,
                          "poses": [_standing_pose()]}]}
    samples = [_det_sample(10, 0.4, [((0, 0, 100, 200), 7)])]
    feats, diag = pb.features_by_track(worker, samples)
    assert list(feats) == [7]
    assert feats[7][0]["knee_visible"] is True
    assert diag["poses_linked"] == 1 and diag["poses_lower_body_visible"] == 1


def test_a_pose_outside_every_box_is_counted_but_not_assigned():
    worker = {"frames": [{"frame": 10, "t": 0.4, "w": 100, "h": 200, "poses": [_standing_pose()]}]}
    samples = [_det_sample(10, 0.4, [((80, 80, 100, 100), 7)])]
    feats, diag = pb.features_by_track(worker, samples)
    assert feats == {} and diag["poses_not_linked"] == 1


def test_frames_without_a_matching_detector_sample_produce_no_links():
    worker = {"frames": [{"frame": 11, "t": 0.44, "w": 100, "h": 200, "poses": [_standing_pose()]}]}
    samples = [_det_sample(10, 0.4, [((0, 0, 100, 200), 7)])]
    feats, _ = pb.features_by_track(worker, samples)
    assert feats == {}


def test_worker_error_is_raised_as_pose_error(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "pose_python", lambda cfg: Path(__file__))   # any existing file
    import subprocess

    class _Done:
        returncode = 2
        stdout = ""
        stderr = "boom"

    def fake_run(cmd, **kw):
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_text('{"ok": false, "error": "pose model not found: x.task"}', encoding="utf-8")
        return _Done()

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(pb.PoseError, match="pose model not found"):
        pb.run_worker(Path("v.mp4"), [(0, 0.0)], {}, tmp_path)
