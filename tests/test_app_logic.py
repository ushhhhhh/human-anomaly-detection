"""Offline tests for the application's decision engine, tracker and storage
(no models, no network)."""
import numpy as np

from app.decision import decide_image, decide_video, group_object_hits
from app.detection import Detection, SimpleTracker, fast_movement_episodes
from app.storage import Store


def _anom(s, e, z=5.0):
    return {"start_s": s, "end_s": e, "peak_z": z, "peak_time_s": (s + e) / 2, "peak_raw": 1.0}


def test_no_evidence_is_normal_and_raises_no_alert():
    d = decide_video(30, 4, [], [], [], 2, people_max=3)
    assert d["status"] == "normal" and d["events"] == [] and d["alerts"] == []


def test_short_video_is_insufficient_evidence():
    d = decide_video(2.0, 4, [], [], [], 2, people_max=1)
    assert d["status"] == "insufficient_evidence"


def test_fast_movement_alone_is_informational_not_an_alert():
    fast = [{"track_id": 3, "start_s": 5.0, "end_s": 7.0, "peak_speed": 2.6}]
    d = decide_video(30, 4, [], fast, [], 2, people_max=2)
    assert d["status"] == "specific_activity"
    assert d["events"][0]["level"] == "info" and d["alerts"] == []


def test_anomaly_alone_is_unclassified_review():
    d = decide_video(30, 4, [_anom(10, 12)], [], [], 2, people_max=2)
    assert d["status"] == "unclassified_anomaly"
    assert [a["level"] for a in d["alerts"]] == ["review"]


def test_anomaly_plus_fast_movement_stays_a_review_item_not_an_alert():
    """Running is a normal activity: fast movement must not escalate an anomaly to an alert."""
    fast = [{"track_id": 1, "start_s": 11.0, "end_s": 13.0, "peak_speed": 3.1}]
    d = decide_video(30, 4, [_anom(10, 12, 6.5)], fast, [], 2, people_max=2)
    ev = d["events"][0]
    assert d["status"] == "unclassified_anomaly" and ev["level"] == "review"
    assert d["alert_count"] == 0 and d["review_count"] == 1
    assert ev["anomaly_peak_z"] == 6.5 and ev["speed_peak"] == 3.1     # kept separate
    assert len(d["events"]) == 1                                         # fast episode consumed
    assert any("running is normal" in e for e in ev["evidence"])


def test_object_of_concern_overlapping_an_anomaly_is_an_alert():
    hits = [{"t": 10.5, "label": "knife", "score": 0.8}, {"t": 11.0, "label": "knife", "score": 0.9}]
    d = decide_video(30, 4, [_anom(10, 12, 6.5)], [], group_object_hits(hits), 2, people_max=2)
    assert d["status"] == "potentially_suspicious" and d["alert_count"] == 1


def test_object_of_concern_needs_repeated_detections():
    hits = [{"t": 3.0, "label": "knife", "score": 0.8}]
    d = decide_video(30, 4, [], [], group_object_hits(hits), 2, people_max=1)
    assert d["status"] == "normal"
    hits.append({"t": 3.5, "label": "knife", "score": 0.9})
    d = decide_video(30, 4, [], [], group_object_hits(hits), 2, people_max=1)
    assert d["status"] == "potentially_suspicious" and d["alerts"][0]["level"] == "review"
    assert d["alerts"][0]["detector_confidence"] == 0.9


def test_image_decision():
    assert decide_image(3, [])["status"] == "normal"
    # Image wording changed; the status key, level and the shared video label did not.
    from app.decision import LABEL, IMAGE_NORMAL_LABEL
    img = decide_image(3, [])
    assert img["status_label"] == IMAGE_NORMAL_LABEL == "No supported objects of concern detected"
    assert img["level"] == "none"
    assert LABEL["normal"] == "Normal activity"
    assert decide_image(1, [{"label": "knife", "score": 0.7}])["status_label"] == LABEL["potentially_suspicious"]
    assert decide_image(1, [{"label": "knife", "score": 0.7}])["status"] == "potentially_suspicious"


def _person(x, y, h=100, s=0.95):
    return Detection("person", s, (x - h / 4, y - h / 2, x + h / 4, y + h / 2))


def test_tracker_keeps_identity_and_measures_running():
    tr = SimpleTracker(max_gap_s=1.5, max_speed=4.0)
    # person A walks slowly, person B runs (2.5 body-heights per second) at 2 samples/s
    for k in range(8):
        t = k * 0.5
        ids = tr.update(t, [_person(100 + 40 * t, 300), _person(600 + 250 * t, 300)])
        assert ids == [1, 2]
    eps = fast_movement_episodes(tr.confirmed(), fast_speed=2.0, fast_min_s=1.0, min_box_height=40)
    assert [e["track_id"] for e in eps] == [2]
    assert abs(eps[0]["peak_speed"] - 2.5) < 0.01


def test_fast_movement_ignores_low_confidence_and_size_jumps():
    tr = SimpleTracker()
    for k in range(6):          # big jumps, but low confidence -> ignored
        tr.update(k * 0.5, [_person(100 + 200 * k, 300, s=0.65)])
    assert fast_movement_episodes(tr.confirmed(), 2.0, 1.0, 40) == []


def test_store_roundtrip_and_review(tmp_path):
    st = Store(tmp_path)
    st.create("abc123abc123", "video", "v.mp4", {})
    res = {"kind": "video", "people_max": 2, "decision": decide_video(
        30, 4, [_anom(10, 12)], [], [], 2, people_max=2)}
    st.result_dir("abc123abc123").mkdir(parents=True)
    st.finish("abc123abc123", res)
    a = st.alerts()
    assert len(a) == 1 and a[0]["review_status"] == "new"
    assert st.review(a[0]["id"], "dismissed")
    assert st.stats()["alerts_open"] == 0 and st.stats()["videos"] == 1
    st.delete("abc123abc123")
    assert st.list() == [] and st.alerts() == []
