"""Tests for the moving-camera WARNING (app/camera.py). Synthetic footage with
known camera behaviour; no detector or model download needed."""
import cv2
import numpy as np

from app.camera import CameraMotionMonitor, camera_shift, settings, summarize

S = settings({})
RNG = np.random.default_rng(0)
# a large textured "world" the camera looks at (blurred noise = many ORB corners)
WORLD = cv2.GaussianBlur(RNG.integers(0, 255, (900, 1400, 3)).astype(np.uint8), (3, 3), 0)
H, W = 360, 640


def view(x=300, y=200, zoom=1.0):
    """Camera view of WORLD: top-left (x, y), zoom > 1 = zoomed in."""
    w, h = int(W / zoom), int(H / zoom)
    return cv2.resize(WORLD[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_LINEAR)


def person(img, t, box=(280, 80, 340, 330)):
    """A 'person' moving its arms inside its box (should never count as camera motion)."""
    img = img.copy()
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 70
    a = int(x1 + (x2 - x1) * (0.1 + 0.6 * ((t * 5) % 1.0)))
    img[y1 + 40:y1 + 80, a:a + 15] = 240
    return img


def run(frame_at, seconds=10, fps=2.0, boxes=((280, 80, 340, 330),), dt=0.1):
    mon = CameraMotionMonitor({})
    for k in range(int(seconds * fps)):
        t = k / fps
        mon.add(t, frame_at(t - dt), frame_at(t), list(boxes), dt)
    return mon.summarize()


def test_fixed_camera_with_moving_person_gives_no_warning():
    c = run(lambda t: person(view(), t))
    assert c["status"] == "fixed" and c["warning"] is False
    assert c["moving_share"] == 0.0 and c["median_shift_rate"] < 0.002


def test_fixed_camera_person_not_masked_is_still_fixed():
    # the detector missed the person: RANSAC must still follow the background
    c = run(lambda t: person(view(), t), boxes=())
    assert c["status"] == "fixed" and not c["warning"]


def test_lighting_flicker_on_a_fixed_camera_is_not_camera_motion():
    c = run(lambda t: np.clip(view().astype(int) + int(30 * np.sin(t * 9)), 0, 255).astype(np.uint8))
    assert c["status"] == "fixed" and not c["warning"]


def test_panning_camera_gives_warning():
    # pans 120 px/s on a 640x360 frame = 0.16 frame diagonals per second
    c = run(lambda t: person(view(x=int(200 + 120 * t)), t))
    assert c["status"] == "moving" and c["warning"] is True
    assert c["moving_share"] == 1.0
    assert "fixed-camera" in c["message"] and "not suspicious" in c["message"]


def test_zooming_camera_gives_warning():
    c = run(lambda t: view(x=150, y=100, zoom=1.0 + 0.08 * max(t, 0)), boxes=())
    assert c["status"] == "moving" and c["warning"]


def test_brief_shake_below_the_share_gives_no_warning():
    # camera jumps only during 1 s of a 10 s video (10 % of samples)
    c = run(lambda t: view(x=300 + (12 if 4.0 <= t < 5.0 and int(t * 10) % 2 else 0)))
    assert c["status"] == "fixed" and not c["warning"]
    assert 0 < c["moving_share"] < S["min_moving_share"]


def test_textureless_scene_cannot_be_assessed_and_does_not_warn():
    c = run(lambda t: np.full((H, W, 3), 128, np.uint8), boxes=())
    assert c["status"] == "unknown" and c["warning"] is False


def test_shift_rate_is_resolution_independent():
    a = camera_shift(view(x=300), view(x=312), [], 0.1, S)["shift_rate"]
    big = lambda x: cv2.resize(view(x=x), (1280, 720))
    b = camera_shift(big(300), big(312), [], 0.1, S)["shift_rate"]
    assert abs(a - b) / a < 0.1 and abs(a - 12 / np.hypot(W, H) / 0.1) / a < 0.1


def test_warning_is_never_an_alert_or_suspicious_classification():
    c = run(lambda t: view(x=int(200 + 120 * t)))
    assert not {"level", "category", "alert", "alerts"} & set(c)
    assert "not suspicious" in c["message"] and "does not create alerts" in c["message"]


def test_disabled_and_empty():
    assert summarize([], settings({"enabled": False}))["status"] == "disabled"
    assert summarize([], S)["status"] == "unknown"


def test_decision_engine_has_no_camera_input():
    import inspect
    from app.decision import decide_video
    assert "camera" not in inspect.signature(decide_video).parameters
