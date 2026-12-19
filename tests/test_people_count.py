"""People counting rules (app/people_count.py). Synthetic inputs: these test the
logic only and say nothing about real-world counting accuracy."""
from app.detection import Track
from app.people_count import summarise_people


def _samples(n_frames, dt=0.5, people_per_frame=None, ids=None, scores=None):
    """Detector-like samples. people_per_frame: list of int; ids: list of id lists."""
    out = []
    for k in range(n_frames):
        t = round(k * dt, 2)
        n = people_per_frame[k] if people_per_frame else 0
        frame_ids = ids[k] if ids else list(range(n))
        dets = [{"label": "person", "score": (scores[k] if scores else 0.9), "box": [0, 0, 10, 10]}
                for _ in range(n)]
        out.append({"t": t, "frame": k, "people": n, "dets": dets, "ids": frame_ids})
    return out


def _track(tid, t_first, t_last, step=0.5):
    tr = Track(tid)
    t = t_first
    while t <= t_last + 1e-9:
        tr.points.append((round(t, 2), 0.0, 0.0, 100.0, 0.9))
        t += step
    return tr


def test_no_samples_is_insufficient_and_counts_nothing():
    out = summarise_people([], [])
    assert out["status"] == "insufficient"
    assert out["unique_estimate"] == 0 and out["approximate"] is True


def test_four_people_visible_at_once_are_four_unique_people():
    samples = _samples(10, people_per_frame=[4] * 10, ids=[[1, 2, 3, 4]] * 10)
    tracks = [_track(i, 0.0, 4.5) for i in (1, 2, 3, 4)]
    out = summarise_people(samples, tracks)
    assert out["visible_max"] == 4
    assert out["unique_estimate"] == 4
    assert out["duplicate_ids_in_frame"] == 0


def test_same_person_is_not_counted_twice_in_one_frame():
    samples = _samples(4, people_per_frame=[1] * 4, ids=[[7]] * 4)
    out = summarise_people(samples, [_track(7, 0.0, 1.5)])
    assert out["visible_max"] == 1
    assert out["unique_estimate"] == 1


def test_a_reused_id_inside_one_frame_is_reported_as_a_problem():
    samples = _samples(4, people_per_frame=[2] * 4, ids=[[3, 3]] * 4)
    out = summarise_people(samples, [_track(3, 0.0, 1.5)])
    assert out["duplicate_ids_in_frame"] > 0
    assert out["approximate"] is True
    assert any("reused an id" in r for r in out["approximate_reasons"])


def test_brief_flicker_tracks_are_excluded_from_the_unique_estimate():
    samples = _samples(10, people_per_frame=[1] * 10)
    tracks = [_track(1, 0.0, 4.5), _track(2, 1.0, 1.0)]          # id 2 is a single detection
    out = summarise_people(samples, tracks)
    assert out["unique_estimate"] == 1
    assert out["brief_tracks_excluded"] == 1


def test_person_arriving_after_the_start_is_recorded():
    samples = _samples(12, people_per_frame=[1] * 12)
    out = summarise_people(samples, [_track(1, 0.0, 5.5), _track(2, 3.0, 5.5)])
    assert out["entered_after_start"] == 1


def test_person_leaving_before_the_end_is_recorded():
    samples = _samples(12, people_per_frame=[1] * 12)
    out = summarise_people(samples, [_track(1, 0.0, 5.5), _track(2, 0.0, 2.0)])
    assert out["left_before_end"] == 1


def test_arrivals_near_the_video_edges_are_not_counted_as_entering():
    samples = _samples(12, people_per_frame=[1] * 12)
    out = summarise_people(samples, [_track(1, 0.0, 5.5), _track(2, 0.5, 5.0)])
    assert out["entered_after_start"] == 0


def test_low_confidence_detections_flag_the_count_as_approximate():
    samples = _samples(10, people_per_frame=[2] * 10, ids=[[1, 2]] * 10, scores=[0.65] * 10)
    out = summarise_people(samples, [_track(1, 0.0, 4.5), _track(2, 0.0, 4.5)])
    assert out["low_confidence_share"] == 1.0
    assert out["approximate"] is True
    assert any("below score" in r for r in out["approximate_reasons"])


def test_many_brief_tracks_flag_the_count_as_approximate():
    samples = _samples(10, people_per_frame=[1] * 10)
    tracks = [_track(1, 0.0, 4.5)] + [_track(k, 1.0 + k * 0.5, 1.0 + k * 0.5) for k in range(2, 8)]
    out = summarise_people(samples, tracks)
    assert out["approximate"] is True
    assert any("brief" in r for r in out["approximate_reasons"])


def test_no_people_detected_reports_no_people_not_an_invented_count():
    samples = _samples(10, people_per_frame=[0] * 10)
    out = summarise_people(samples, [])
    assert out["status"] == "no_people"
    assert out["visible_max"] == 0 and out["unique_estimate"] == 0
    assert out["approximate"] is True


def test_rule_text_is_stated_with_every_result():
    out = summarise_people(_samples(4, people_per_frame=[1] * 4), [_track(1, 0.0, 1.5)])
    assert "detections" in out["rule"]
    assert "accuracy not measured" in out["not_validated"]
