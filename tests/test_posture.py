"""Posture rules (app/posture.py). Synthetic landmark-derived features only: these
check the decision logic, not real-world sitting / standing / walking accuracy."""
from app.posture import (analyse_people, analyse_track, assign_poses_to_people,
                         classify_window, hip_speeds, DEFAULTS)

C = dict(DEFAULTS)


def _s(t, ratio=None, knee=True, ankle=True, hip=(100.0, 100.0), torso=100.0):
    return {"t": t, "hip_x": hip[0], "hip_y": hip[1], "torso_px": torso,
            "knee_visible": knee, "ankle_visible": ankle, "knee_ratio": ratio}


def _moving(t, speed_torso_per_s, ratio=1.3, dt=0.5, k=0):
    """Hip moving at the given speed (torso lengths per second), knees and ankles visible."""
    x = 100.0 + speed_torso_per_s * 100.0 * dt * k
    return {"t": t, "hip_x": x, "hip_y": 100.0, "torso_px": 100.0,
            "knee_visible": True, "ankle_visible": True, "knee_ratio": ratio}


def test_hidden_lower_body_is_not_measurable_never_standing():
    samples = [_s(k * 0.5, ratio=None, knee=False, ankle=False) for k in range(8)]
    segs = analyse_track(samples)
    assert [s["label"] for s in segs] == ["not_measurable"]


def test_standing_needs_the_knee_ratio_and_is_not_inferred_from_stillness_alone():
    still_no_knees = [_s(k * 0.5, knee=False) for k in range(8)]
    still_with_knees = [_s(k * 0.5, ratio=1.4) for k in range(8)]
    assert classify_window(still_no_knees, C) == "not_measurable"
    assert classify_window(still_with_knees, C) == "standing"


def test_sitting_is_only_from_a_low_knee_ratio():
    seated = [_s(k * 0.5, ratio=0.2) for k in range(8)]
    assert classify_window(seated, C) == "sitting"


def test_a_stationary_person_with_mid_ratio_is_uncertain_not_sitting():
    mid = [_s(k * 0.5, ratio=0.75) for k in range(8)]
    assert classify_window(mid, C) == "uncertain"


def test_walking_needs_sustained_hip_movement_and_visible_ankles():
    walker = [_moving(k * 0.5, speed_torso_per_s=1.0, k=k) for k in range(8)]
    segs = analyse_track(walker)
    assert segs and segs[0]["label"] == "walking"


def test_a_stationary_person_is_never_labelled_walking():
    still = [_moving(k * 0.5, speed_torso_per_s=0.0, ratio=1.3, k=0) for k in range(8)]
    labels = {s["label"] for s in analyse_track(still)}
    assert "walking" not in labels


def test_walking_without_visible_ankles_is_not_called_walking():
    walker = []
    for k in range(8):
        s = _moving(k * 0.5, speed_torso_per_s=1.0, k=k)
        s["ankle_visible"] = False
        walker.append(s)
    assert classify_window(walker, C) != "walking"


def test_alternating_frame_labels_do_not_flicker_into_segments():
    # standing and sitting evidence alternate every sample: no 60% majority, so no segment
    flip = [_s(k * 0.5, ratio=(1.4 if k % 2 else 0.2)) for k in range(12)]
    segs = analyse_track(flip)
    assert all(s["label"] == "uncertain" for s in segs)


def test_short_runs_below_the_minimum_segment_length_are_dropped():
    samples = [_s(k * 0.5, ratio=1.4) for k in range(3)]     # 1.5 s of standing only
    assert analyse_track(samples, {"min_segment_s": 2.0}) == []


def test_speed_is_not_computed_across_a_long_gap():
    a = {"t": 0.0, "hip_x": 0.0, "hip_y": 0.0, "torso_px": 100.0}
    b = {"t": 5.0, "hip_x": 500.0, "hip_y": 0.0, "torso_px": 100.0}
    assert hip_speeds([a, b], max_gap_s=1.0) == [None, None]


def test_pose_is_assigned_to_the_person_box_that_contains_it():
    boxes = [((0, 0, 100, 200), 1), ((90, 0, 300, 200), 2)]
    assert assign_poses_to_people([(50, 100), (250, 100), (500, 500)], boxes) == [1, 2, None]


def test_where_boxes_overlap_the_nearest_centre_wins():
    boxes = [((0, 0, 200, 200), 1), ((80, 0, 280, 200), 2)]
    assert assign_poses_to_people([(150, 100)], boxes) == [2]


def test_result_states_it_is_not_validated():
    out = analyse_people({1: [_s(k * 0.5, ratio=0.2) for k in range(8)]})
    assert out["validated"] is False
    assert "no accuracy is claimed" in out["not_validated"]
