"""Human review of flagged items (app/reviews.py and its endpoints). Temporary folders only:
HAD_APP_DATA_DIR points app.server at a temporary data folder, so app_data/ is never opened."""
import itertools
import os
import sqlite3
import sys
import threading

import pytest

from app import reviews

_n = itertools.count(1)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    old = os.environ.get("HAD_APP_DATA_DIR")
    os.environ["HAD_APP_DATA_DIR"] = str(tmp_path_factory.mktemp("review_app_data"))
    sys.modules.pop("app.server", None)
    try:
        import app.server as server
        yield server
    finally:
        sys.modules.pop("app.server", None)
        if old is None:
            os.environ.pop("HAD_APP_DATA_DIR", None)
        else:
            os.environ["HAD_APP_DATA_DIR"] = old


def _event(eid, **extra):
    return {"id": eid, "start_s": 3.0, "end_s": 5.0, "frame_time_s": 4.0, "category": "unclassified_anomaly",
            "level": "review", "label": "Potential anomaly", "title": "Potential anomaly (type not recognised)",
            "frame_image": f"frames/event_{eid:02d}.jpg", "evidence": ["anomaly model: robust z peaked at 6.8"],
            "anomaly_peak_z": 6.8, **extra}


def _video(srv, events, objects=(), with_frames=True):
    """A finished video analysis with the given flagged events. Returns (analysis id, its alerts)."""
    aid = f"{next(_n):012x}"
    folder = srv.STORE.result_dir(aid)
    (folder / "frames").mkdir(parents=True)
    srv.STORE.create(aid, "video", "clip.mp4", {})
    if with_frames:
        for e in events:
            (folder / e["frame_image"]).write_bytes(b"jpg")
    srv.STORE.finish(aid, {"kind": "video", "people_max": 2, "objects_of_concern": list(objects),
                           "decision": {"status": events[0]["category"], "level": "review",
                                        "events": events, "alerts": events}})
    return aid, srv.STORE.alerts(aid)


def _submit(srv, alert_id, decision="correct", observation="", previous_id=None, submission_id=None):
    return srv.submit_human_review(alert_id, srv.HumanReview(
        decision=decision, observation=observation, previous_id=previous_id,
        submission_id=submission_id or f"submission-{next(_n)}"))


def _rows(srv, aid):
    return srv.REVIEWS.history(aid, 1)


# ---------------------------------------------------------------- opening the panel
def test_the_panel_shows_the_evidence_and_only_values_the_ai_produced(srv):
    aid, (alert,) = _video(srv, [_event(1)])
    d = srv.human_review_item(alert["id"])
    assert d["alert"]["filename"] == "clip.mp4"
    assert (d["alert"]["start_s"], d["alert"]["end_s"], d["frame_time_s"]) == (3.0, 5.0, 4.0)
    assert d["evidence_available"] is True and d["history"] == []
    assert d["alert"]["evidence"] == ["anomaly model: robust z peaked at 6.8"]
    assert d["alert"]["detector_confidence"] is None and d["objects"] == []   # no confidence is invented


def test_the_panel_names_the_detected_object_only_when_the_event_used_it(srv):
    objects = [{"label": "knife", "start_s": 3.5, "end_s": 4.5, "n": 3, "max_score": 0.81},
               {"label": "scissors", "start_s": 3.5, "end_s": 4.5, "n": 1, "max_score": 0.55}]   # too few hits: not used
    _, (alert,) = _video(srv, [_event(1, category="potentially_suspicious", title="Object of concern: knife",
                                      detector_confidence=0.81, evidence=["knife detected 3 times"])], objects)
    d = srv.human_review_item(alert["id"])
    assert d["objects"] == [{"label": "knife", "score": 0.81}]
    assert d["alert"]["detector_confidence"] == 0.81


def test_an_image_with_an_object_of_concern_can_be_reviewed(srv):
    aid = f"{next(_n):012x}"
    srv.STORE.create(aid, "image", "knife.jpg", {})
    srv.STORE.result_dir(aid).mkdir(parents=True)
    srv.STORE.finish(aid, {"kind": "image", "people_count": 1, "annotated": "annotated.jpg",
                           "concern_objects": [{"label": "knife", "score": 0.7, "box": [0, 0, 1, 1]}],
                           "decision": {"status": "potentially_suspicious", "level": "review", "reason": "knife 0.70"}})
    (alert,) = srv.STORE.alerts(aid)
    d = srv.human_review_item(alert["id"])
    assert d["objects"] == [{"label": "knife", "score": 0.7}] and d["alert"]["start_s"] is None
    assert _submit(srv, alert["id"], "normal")["status"] == "incorrect"


def test_missing_evidence_is_reported_and_recorded(srv):
    aid, (alert,) = _video(srv, [_event(1)], with_frames=False)
    assert srv.human_review_item(alert["id"])["evidence_available"] is False
    assert _submit(srv, alert["id"], "uncertain")["evidence_available"] == 0
    (srv.STORE.result_dir(aid) / "result.json").write_text("{broken", encoding="utf-8")
    d = srv.human_review_item(alert["id"])              # a damaged result file does not block the panel
    assert d["frame_time_s"] is None and d["alert"]["title"].startswith("Potential anomaly")


def test_an_unknown_item_is_not_found(srv):
    for call in (lambda: srv.human_review_item(10**9), lambda: _submit(srv, 10**9)):
        with pytest.raises(srv.HTTPException) as err:
            call()
        assert err.value.status_code == 404


# ---------------------------------------------------------------- submitting
@pytest.mark.parametrize("decision, status, alert_status", [
    ("correct", "confirmed", "confirmed"), ("unusual", "confirmed", "confirmed"),
    ("incorrect", "incorrect", "dismissed"), ("normal", "incorrect", "dismissed"),
    ("uncertain", "uncertain", "escalated"), ("other", "uncertain", "escalated")])
def test_each_decision_is_saved_and_read_back(srv, decision, status, alert_status):
    aid, (alert,) = _video(srv, [_event(1)])
    before = (srv.STORE.result_dir(aid) / "result.json").read_bytes()
    saved = _submit(srv, alert["id"], decision, "  Two people <talking>\nnear the gate  ")
    assert saved["status"] == status and saved["reviewed_at"]
    a = srv.get_analysis(aid)                            # a fresh read, as after a page refresh
    r = a["alerts"][0]["human_review"]
    assert (r["analysis_id"], r["event_id"], r["decision"]) == (aid, 1, decision)
    assert r["observation"] == "Two people <talking>\nnear the gate"
    assert a["alerts"][0]["human_status"] == status and a["alerts"][0]["review_status"] == alert_status
    # the AI result is not touched by the human decision
    assert (srv.STORE.result_dir(aid) / "result.json").read_bytes() == before
    assert a["decision"] == "unclassified_anomaly" and a["alerts"][0]["category"] == "unclassified_anomaly"


def test_reviews_survive_a_restart(srv):
    aid, (alert,) = _video(srv, [_event(1)])
    _submit(srv, alert["id"], "incorrect", "a shadow")
    reopened = reviews.ReviewStore(srv.REVIEWS.path)
    assert reopened.latest()[(aid, 1)]["observation"] == "a shadow"


@pytest.mark.parametrize("fields", [
    {"decision": ""}, {"decision": "fight"}, {"decision": "other"}, {"decision": "other", "observation": "   "},
    {"observation": "x" * 2001}, {"submission_id": "short"}, {"submission_id": "bad id with spaces"}])
def test_invalid_submissions_are_rejected_and_nothing_is_saved(srv, fields):
    aid, (alert,) = _video(srv, [_event(1)])
    with pytest.raises(srv.HTTPException) as err:
        _submit(srv, alert["id"], **fields)
    assert err.value.status_code == 400 and err.value.detail
    assert _rows(srv, aid) == [] and srv.STORE.alerts(aid)[0]["review_status"] == "new"


# ---------------------------------------------------------------- duplicates and reviewing again
def test_the_same_submission_sent_twice_is_stored_once(srv):
    aid, (alert,) = _video(srv, [_event(1)])
    first = _submit(srv, alert["id"], submission_id="same-submission-1")
    assert _submit(srv, alert["id"], submission_id="same-submission-1") == first
    assert len(_rows(srv, aid)) == 1


def test_a_submission_id_cannot_be_reused_for_another_item(srv):
    aid, alerts = _video(srv, [_event(1), _event(2)])
    _submit(srv, alerts[0]["id"], submission_id="one-item-only-1")
    with pytest.raises(srv.HTTPException) as err:
        _submit(srv, alerts[1]["id"], submission_id="one-item-only-1")
    assert err.value.status_code == 400


def test_simultaneous_submissions_store_one_review(srv):
    aid, (alert,) = _video(srv, [_event(1)])
    results = []

    def send(i):
        try:
            _submit(srv, alert["id"], submission_id=f"{aid}-parallel-{i}")
            results.append("saved")
        except srv.HTTPException as exc:
            results.append(exc.status_code)
    threads = [threading.Thread(target=send, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results, key=str) == [409] * 5 + ["saved"]
    assert len(_rows(srv, aid)) == 1


def test_reviewing_again_keeps_the_earlier_review(srv):
    aid, (alert,) = _video(srv, [_event(1)])
    first = _submit(srv, alert["id"], "uncertain", "too dark")
    with pytest.raises(srv.HTTPException) as err:        # an old form that has not seen the first review
        _submit(srv, alert["id"], "correct")
    assert err.value.status_code == 409
    _submit(srv, alert["id"], "correct", "clear on the second look", previous_id=first["id"])
    history = srv.human_review_item(alert["id"])["history"]
    assert [h["decision"] for h in history] == ["correct", "uncertain"]
    assert history[1] == first
    assert srv.get_analysis(aid)["alerts"][0]["human_status"] == "confirmed"


# ---------------------------------------------------------------- statistics and deletion
def test_statistics_count_each_item_once_and_follow_deletion(srv):
    base = srv.human_review_stats()
    aid, al = _video(srv, [_event(i) for i in (1, 2, 3, 4)])
    by_event = {a["event_id"]: a["id"] for a in al}
    first = _submit(srv, by_event[1], "incorrect")
    _submit(srv, by_event[1], "correct", previous_id=first["id"])     # changed: counts as confirmed only
    _submit(srv, by_event[2], "normal")
    _submit(srv, by_event[3], "uncertain")
    now = srv.human_review_stats()
    assert {k: now[k] - base[k] for k in now} == {"total": 4, "pending": 1, "confirmed": 1, "incorrect": 1,
                                                  "uncertain": 1, "completed": 3}
    srv.delete_analysis(aid)
    assert srv.human_review_stats() == base
    assert _rows(srv, aid) == []


# ---------------------------------------------------------------- database errors
def test_a_locked_review_database_gives_a_clear_error_and_a_retry_works(srv, monkeypatch):
    aid, (alert,) = _video(srv, [_event(1)])
    monkeypatch.setattr(srv.REVIEWS, "timeout_s", 0.1)
    other = sqlite3.connect(str(srv.REVIEWS.path), isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(srv.HTTPException) as err:
            _submit(srv, alert["id"], submission_id="retry-after-lock-1")
        assert err.value.status_code == 503
        row = next(a for a in srv.alerts() if a["id"] == alert["id"])     # the alert list still loads
        assert row["human_status"] == "unavailable"                       # and does not claim "pending"
        with pytest.raises(srv.HTTPException):
            srv.human_review_stats()
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert _submit(srv, alert["id"], submission_id="retry-after-lock-1")["status"] == "confirmed"


def test_a_failed_alert_update_does_not_lose_the_review(srv, monkeypatch):
    aid, (alert,) = _video(srv, [_event(1)])

    def fail(*_):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(srv.STORE, "review", fail)
    assert _submit(srv, alert["id"])["status"] == "confirmed"
    assert len(_rows(srv, aid)) == 1


def test_app_db_keeps_its_schema(srv):
    """Reviews must not add tables or columns to app.db (it would then need a migration)."""
    tables = {r[0] for r in srv.STORE.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables - {"sqlite_sequence"} == {"analyses", "alerts", "media"}
    assert srv.STORE.db.execute("PRAGMA user_version").fetchone()[0] == 2
