"""Tests for the exploratory motion-pattern module. Synthetic clips only."""
import numpy as np
import pytest

from experiments.motion_pattern import motion_patterns as mp


def _write(path, frames, fps=30.0):
    import cv2
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()
    return path


def _texture(seed=0, h=120, w=160):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _square(bg, x, y, size=24):
    f = bg.copy()
    f[y:y + size, x:x + size] = (255, 255, 255)
    return f


def test_static_clip_is_insufficient_evidence_not_an_alert(tmp_path):
    bg = _texture()
    p = _write(tmp_path / "static.avi", [bg.copy() for _ in range(150)])
    r = mp.analyse_clip(p)
    assert r["outcome"] == "INSUFFICIENT EVIDENCE"
    assert r["flagged"] == []


def test_fast_burst_among_slow_motion_is_flagged_at_the_burst(tmp_path):
    bg = _texture(1)
    frames = []
    x = 10
    for t in range(360):                     # 12 s at 30 fps
        if 180 <= t < 210:                   # 1 s burst of fast movement at 6-8 s
            x = (x + 6) % 110
            step = 6
        else:
            step = 0.5
            x = (x + step) % 110 if t < 180 or t >= 210 else x
        frames.append(_square(bg, int(x), 40))
    p = _write(tmp_path / "burst.avi", frames)
    r = mp.analyse_clip(p)
    assert r["outcome"] == "POTENTIAL ANOMALY DETECTED – REVIEW REQUIRED"
    starts = [e["t_start_s"] for e in r["flagged"]]
    assert any(5.0 <= s <= 8.0 for s in starts), starts
    assert all("camera" not in e["reason"] for e in r["flagged"])


def test_camera_pan_is_insufficient_evidence_not_a_motion_pattern(tmp_path):
    base = _texture(2, h=120, w=1100)
    frames = [np.ascontiguousarray(base[:, 3 * t:3 * t + 160]) for t in range(300)]  # 10 s, panning
    p = _write(tmp_path / "pan.avi", frames)
    r = mp.analyse_clip(p)
    assert r["outcome"] == "INSUFFICIENT EVIDENCE"
    assert "camera" in r["reason"]
    assert r["flagged"] == []


def test_window_aggregation_and_sudden_change():
    series = [{"time_s": t / 5, "mean_motion": 1.0 if t < 5 else 4.0, "regions": 1, "camera_shift": 0.0}
              for t in range(10)]
    w = mp.aggregate_windows(series)
    assert len(w) == 2
    assert w[0]["mean_motion"] == pytest.approx(1.0)
    assert w[1]["mean_motion"] == pytest.approx(4.0)
    assert w[1]["sudden_change"] == pytest.approx(3.0)   # jump from 1.0 to 4.0 at the window boundary


def test_camera_windows_are_never_flagged():
    wins = [{"t_start_s": float(i), "t_end_s": float(i + 1), "mean_motion": 1.0, "sudden_change": 0.1,
             "regions": 1.0, "camera_shift": 0.0} for i in range(10)]
    wins[6] = dict(wins[6], mean_motion=50.0, sudden_change=50.0, regions=20.0, camera_shift=5.0)
    r = mp.analyse_windows(wins)
    assert all(not (e["t_start_s"] == 6.0) for e in r["flagged"])


def test_flag_requires_standing_out_and_reports_the_reason():
    wins = [{"t_start_s": float(i), "t_end_s": float(i + 1), "mean_motion": 1.0 + 0.01 * (i % 3),
             "sudden_change": 0.05, "regions": 1.0, "camera_shift": 0.0} for i in range(12)]
    wins[8] = dict(wins[8], mean_motion=8.0, sudden_change=6.0)
    r = mp.analyse_windows(wins)
    assert r["outcome"] == "POTENTIAL ANOMALY DETECTED – REVIEW REQUIRED"
    assert r["flagged"][0]["t_start_s"] == 8.0
    assert "mean_motion z=" in r["flagged"][0]["reason"]


def test_uniform_motion_is_ordinary_not_flagged():
    wins = [{"t_start_s": float(i), "t_end_s": float(i + 1), "mean_motion": 1.0 + 0.02 * (i % 4),
             "sudden_change": 0.05, "regions": 1.0, "camera_shift": 0.0} for i in range(12)]
    r = mp.analyse_windows(wins)
    assert r["outcome"] == "ORDINARY MOTION"


def test_too_few_windows_is_insufficient_evidence():
    r = mp.analyse_windows([{"t_start_s": 0.0, "t_end_s": 1.0, "mean_motion": 5.0, "sudden_change": 5.0,
                             "regions": 3.0, "camera_shift": 0.0}])
    assert r["outcome"] == "INSUFFICIENT EVIDENCE"
