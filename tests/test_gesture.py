"""Tests for the EXPERIMENTAL upper-body movement observation (app/gesture.py).

Synthetic frames with known motion; no detector or model download needed."""
import numpy as np
import pytest

from app.detection import Detection, SimpleTracker
from app.gesture import GestureObserver, measure_people, settings, summarize, upper_region

S = settings({})
FORBIDDEN = ("argu", "fight", "aggress", "suspicious", "violen", "threat")


def frame(h=360, w=640, value=100):
    return np.full((h, w, 3), value, np.uint8)


def gray(img):
    return img[..., 0].astype(np.float32) / 255.0


def waving(t: float, box, h=360, w=640):
    """A static 'person' box with a bright square that moves in the upper body
    (like a hand) - position depends on t."""
    img = frame(h, w)
    x1, y1, x2, y2 = box
    img[int(y1):int(y2), int(x1):int(x2)] = 60                         # body
    bx = int(x1 + (x2 - x1) * (0.1 + 0.6 * ((t * 7) % 1.0)))             # hand position
    img[int(y1 + 0.2 * (y2 - y1)):int(y1 + 0.35 * (y2 - y1)), bx:bx + 14] = 230
    return img


def test_upper_region_is_top_part_widened_and_clipped():
    x1, y1, x2, y2 = upper_region((100, 50, 140, 150), (360, 640), 0.6, 0.2)
    assert (x1, y1, x2, y2) == (92, 50, 148, 110)
    assert upper_region((0, 0, 40, 100), (360, 640), 0.6, 0.2)[0] == 0   # clipped at the frame edge


def test_measure_moving_hand_vs_still_person_and_background():
    box = (200, 60, 260, 300)
    a, b = waving(0.0, box), waving(0.05, box)
    m = measure_people(gray(a), gray(b), 1.0, [box], S)
    assert m["background_moving"] == 0.0
    assert m["people"][0]["moving"] > S["active_moving_fraction"]
    still = measure_people(gray(a), gray(a), 1.0, [box], S)
    assert still["people"][0]["moving"] == 0.0


def test_small_and_overlapped_people_are_not_measured():
    m = measure_people(gray(frame()), gray(frame()), 1.0, [(10, 10, 30, 40)], S)
    assert m["people"][0]["reason"] == "too_small" and m["people"][0]["moving"] is None
    big, inner = (100, 20, 300, 340), (180, 20, 220, 300)    # inner box almost inside the big one's region
    m = measure_people(gray(frame()), gray(frame()), 1.0, [inner, big], S)
    assert m["people"][0]["reason"] == "overlapped"      # standing in front of / inside another box
    assert m["people"][1]["moving"] is not None


def test_other_peoples_hands_are_not_credited_to_a_neighbour():
    # person A is still; person B's hand moves inside B's box, which overlaps A's widened region
    a_box, b_box = (100, 40, 180, 330), (190, 40, 270, 330)
    prev, cur = frame(), frame()
    prev[60:120, 192:206] = 230
    cur[60:120, 230:244] = 230
    m = measure_people(gray(prev), gray(cur), 1.0, [a_box, b_box], S)
    assert m["people"][0]["moving"] == 0.0
    assert m["people"][1]["moving"] > 0


TEXTURE = np.random.default_rng(0).integers(40, 200, (360, 640, 1)).astype(np.uint8).repeat(3, 2)


def _run(seconds, boxes_at, hand=True, camera_shake=False, cfg=None, fps=2.0):
    """Feed the observer like the pipeline does: detect samples at `fps`,
    previous frame 0.1 s earlier, tracker ids from SimpleTracker.
    `hand`: True/False or a function t -> bool (is the hand moving at t)."""
    obs, trk = GestureObserver(cfg or {}), SimpleTracker()
    moving = hand if callable(hand) else (lambda t: hand)
    for k in range(int(seconds * fps)):
        t = k / fps
        boxes = boxes_at(t)
        prev, cur = frame(), frame()
        if camera_shake:   # textured scene that shifts by 4 px between the two frames
            prev, cur = TEXTURE.copy(), np.roll(TEXTURE, 4, axis=1)
        for b in boxes:   # compose all people into one frame
            pa, ca = waving(t - 0.1 if moving(t) else t, b), waving(t, b)
            x1, y1, x2, y2 = (int(v) for v in b)
            prev[y1:y2, max(0, x1 - 20):x2 + 20] = pa[y1:y2, max(0, x1 - 20):x2 + 20]
            cur[y1:y2, max(0, x1 - 20):x2 + 20] = ca[y1:y2, max(0, x1 - 20):x2 + 20]
        people = [Detection("person", 0.95, b) for b in boxes]
        obs.add(t, prev, cur, people, trk.update(t, people))
    return obs.summarize(trk.confirmed(2), seconds, 4.0)


def test_two_standing_people_moving_hands_give_one_observation_each():
    g = _run(8, lambda t: [(80, 40, 160, 330), (420, 40, 500, 330)])
    assert g["status"] == "ok" and g["experimental"] is True
    assert g["people_with_movement"] == 2
    assert g["summary"].startswith("Sustained upper-body movement detected for 2 people")
    assert len(g["observations"]) == 1 and g["observations"][0]["duration_s"] >= 2.0
    assert {e["track_id"] for e in g["per_person"]} == {1, 2}


def test_still_people_give_no_observation():
    g = _run(8, lambda t: [(80, 40, 160, 330)], hand=False)
    assert g["status"] == "ok" and g["observations"] == [] and g["people_measured"] == 1
    assert g["summary"].startswith("No sustained upper-body movement")


def test_walking_person_is_not_counted_even_though_arms_move():
    # moves 1 body-height (150 px) per second sideways -> walking
    g = _run(4, lambda t: [(20 + 150 * t, 100, 60 + 150 * t, 250)])
    assert g["observations"] == []
    assert g["reasons"]["walking"] > 0


def test_short_burst_below_min_duration_is_ignored():
    # hand moves only between 3.0 and 4.0 s (1 s < min_duration_s 2 s)
    g = _run(8, lambda t: [(80, 40, 160, 330)], hand=lambda t: 3.0 <= t <= 4.0)
    assert g["status"] == "ok" and g["observations"] == []
    # the same burst for 4 s is reported
    g = _run(8, lambda t: [(80, 40, 160, 330)], hand=lambda t: 2.0 <= t <= 6.0)
    assert len(g["observations"]) == 1 and 3.5 <= g["observations"][0]["duration_s"] <= 4.0


def test_moving_camera_makes_people_not_measurable():
    g = _run(8, lambda t: [(80, 40, 160, 330)], camera_shake=True)
    assert g["status"] == "not_measurable"
    assert "camera or lighting" in g["summary"]


def test_tiny_people_are_reported_not_measurable_not_guessed():
    g = _run(8, lambda t: [(80, 40, 95, 70)])
    assert g["status"] == "not_measurable" and g["observations"] == []
    assert "too small" in g["summary"]


def test_short_video_and_disabled():
    assert summarize([], [], 3.0, 4.0, S)["status"] == "insufficient_evidence"
    assert summarize([], [], 10.0, 4.0, settings({"enabled": False}))["status"] == "disabled"


def test_wording_never_interprets_and_never_alerts():
    g = _run(8, lambda t: [(80, 40, 160, 330), (420, 40, 500, 330)])
    texts = [g["summary"], g["label"]] + [o["text"] for o in g["observations"]]
    for t in texts:
        assert not any(w in t.lower() for w in FORBIDDEN), t
    for o in g["observations"] + g["per_person"]:
        assert "level" not in o and "alert" not in o and "category" not in o


def test_decision_engine_is_unchanged_by_gesture_observations():
    from app.decision import decide_video
    d = decide_video(12.5, 4, [], [], [], 2, 3)
    assert d["status"] == "normal" and d["alerts"] == [] and d["events"] == []


def test_walking_towards_camera_is_excluded_by_moving_legs():
    """Box hardly moves sideways (speed gate passes) but the legs move: walking."""
    obs, trk = GestureObserver({}), SimpleTracker()
    box = (280, 40, 360, 330)
    for k in range(16):
        t = k / 2
        prev, cur = waving(t - 0.1, box), waving(t, box)
        y = int(40 + 0.8 * 290)                        # legs: alternate stripes, like striding
        prev[y:330, 290 + (k % 2) * 30:320 + (k % 2) * 30] = 230
        cur[y:330, 320 - (k % 2) * 30:350 - (k % 2) * 30] = 230
        people = [Detection("person", 0.95, box)]
        obs.add(t, prev, cur, people, trk.update(t, people))
    g = obs.summarize(trk.confirmed(2), 8.0, 4.0)
    assert g["observations"] == [] and g["reasons"]["walking"] > 0


def test_legs_still_while_hands_move_is_reported():
    g = _run(8, lambda t: [(80, 40, 160, 330)])
    assert g["people_with_movement"] == 1


# ---------------------------------------------------------------- Option A: lower-body visibility
from app.gesture import lower_body_visible  # noqa: E402


@pytest.mark.parametrize("box, others, occl, expected", [
    ((200, 40, 260, 300), [], [], (True, None)),                         # full body, free
    ((0, 40, 60, 300), [], [], (False, "cut_off")),                       # touches the left edge
    ((200, 40, 260, 360), [], [], (False, "cut_off")),                    # legs below the frame
    ((150, 40, 300, 300), [], [], (False, "partial_body")),               # seated / cropped shape
    ((200, 40, 260, 300), [(190, 180, 280, 320)], [], (False, "obstructed")),   # another person in front
    ((200, 40, 260, 300), [], [(180, 200, 300, 330)], (False, "obstructed")),   # desk / laptop / car
])
def test_lower_body_visibility_rules(box, others, occl, expected):
    assert lower_body_visible(box, (360, 640), others, occl, S) == expected


def test_people_cut_off_by_the_frame_are_not_measurable_not_reported_as_still():
    """Close-up like the uploaded argument video: hands move, but the people are
    cut off at the frame edges, so walking cannot be ruled out -> not measurable."""
    g = _run(8, lambda t: [(0, 40, 90, 330), (550, 40, 640, 330)])
    assert g["status"] == "not_measurable"
    assert g["observations"] == []
    assert "lower body obstructed" in g["summary"]
    texts = [p["text"] for p in g["not_measurable_people"]]
    assert texts == ["Not measurable – lower body obstructed (cut off at the frame edge)"] * 2


def test_occluding_furniture_from_the_detector_blocks_measurement():
    obs, trk = GestureObserver({}), SimpleTracker()
    box = (280, 40, 360, 330)
    for k in range(16):
        t = k / 2
        people = [Detection("person", 0.95, box)]
        objs = [Detection("dining table", 0.9, (200, 230, 450, 359)), Detection("handbag", 0.9, (300, 250, 330, 300))]
        obs.add(t, waving(t - 0.1, box), waving(t, box), people, trk.update(t, people), objs)
    g = obs.summarize(trk.confirmed(2), 8.0, 4.0)
    assert g["status"] == "not_measurable"
    assert g["not_measurable_people"][0]["detail"] == "obstructed"
    # a carried handbag alone is not an obstruction
    obs, trk = GestureObserver({}), SimpleTracker()
    for k in range(16):
        t = k / 2
        people = [Detection("person", 0.95, box)]
        obs.add(t, waving(t - 0.1, box), waving(t, box), people, trk.update(t, people),
                [Detection("handbag", 0.9, (300, 250, 330, 300))])
    assert obs.summarize(trk.confirmed(2), 8.0, 4.0)["people_with_movement"] == 1
