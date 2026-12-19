"""Job queue, cancellation and queue information (app/jobs.py). Temporary folders and fake analyses only;
the web server and the live database are not used."""
import pytest

from app import jobs
from app.storage import Store


def _store(tmp_path):
    return Store(tmp_path / "data")


def _queued(store, aid):
    store.create(aid, "video", "clip.mp4", {"speed": "balanced"})
    return aid


def _ok_result():
    return {"kind": "video", "decision": {"status": "normal", "events": [], "alerts": []}, "people_max": 0}


def test_queue_keeps_arrival_order_and_reports_positions():
    q = jobs.JobQueue()
    for aid in ("a", "b", "c"):
        q.put(aid, (f"{aid}.mp4", {}))
    assert (q.position("a"), q.position("b"), q.position("c")) == (1, 2, 3)
    assert q.get()[0] == "a"
    assert q.position("b") == 1 and q.qsize() == 2
    assert q.remove("c") is True and q.remove("c") is False
    assert q.position("c") is None and q.qsize() == 1


def test_a_finished_job_is_saved_with_its_result(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "done1")
    seen = []

    def analyze(path, out_dir, cfg, progress):
        out_dir.mkdir(parents=True, exist_ok=True)      # the real pipeline creates its folder
        progress(0.5, "half way")
        seen.append(path)
        return _ok_result()

    assert jobs.run_job(store, q, aid, "clip.mp4", {}, analyze, lambda o: {}) == "done"
    row = store.get(aid)
    assert row["status"] == "done" and row["progress"] == 1.0
    assert (store.result_dir(aid) / "result.json").is_file()
    assert seen == ["clip.mp4"] and q.running is None


def test_a_queued_job_cancelled_before_it_starts_never_runs(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "waiting")
    q.put(aid, ("clip.mp4", {}))
    assert jobs.request_cancel_job(store, q, aid) == "cancelled"
    assert q.qsize() == 0 and store.get(aid)["status"] == "cancelled"


def test_a_running_job_stops_at_its_next_progress_update(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "running1")
    reached_end = []

    def analyze(path, out_dir, cfg, progress):
        progress(0.1, "working")
        assert jobs.request_cancel_job(store, q, aid) == "cancelling"   # it is no longer waiting
        try:
            progress(0.2, "still working")   # raises Cancelled, which the Exception guard cannot catch
        except Exception:  # noqa: BLE001 - this guard must not swallow the cancellation
            pass
        progress(0.3, "must not be reached")
        reached_end.append(True)
        return _ok_result()

    assert jobs.run_job(store, q, aid, "clip.mp4", {}, analyze, lambda o: {}) == "cancelled"
    assert reached_end == []
    row = store.get(aid)
    assert row["status"] == "cancelled" and row["error"] is None
    assert not (store.result_dir(aid) / "result.json").exists()
    assert not q.cancel_requested(aid)                    # the flag is cleared afterwards


def test_a_cancel_during_the_last_stage_keeps_no_result(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "late")

    def analyze(path, out_dir, cfg, progress):
        q.request_cancel(aid)          # cancel arrives after the analysis has finished its work
        return _ok_result()

    assert jobs.run_job(store, q, aid, "clip.mp4", {}, analyze, lambda o: {}) == "cancelled"
    assert store.get(aid)["status"] == "cancelled"
    assert not (store.result_dir(aid) / "result.json").exists()


def test_a_failure_is_recorded_with_its_message(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "broken")

    def analyze(path, out_dir, cfg, progress):
        raise RuntimeError("decoder failed")

    assert jobs.run_job(store, q, aid, "clip.mp4", {}, analyze, lambda o: {}) == "failed"
    row = store.get(aid)
    assert row["status"] == "failed" and row["error"] == "decoder failed"


def test_only_queued_or_running_analyses_can_be_cancelled(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "finished")
    store.update(aid, status="done")
    with pytest.raises(ValueError):
        jobs.request_cancel_job(store, q, aid)
    with pytest.raises(LookupError):
        jobs.request_cancel_job(store, q, "no-such-id")


def test_a_cancelled_analysis_can_be_deleted(tmp_path):
    store, q = _store(tmp_path), jobs.JobQueue()
    aid = _queued(store, "gone")
    jobs.request_cancel_job(store, q, aid)
    store.delete(aid)
    assert store.get(aid) is None


def test_time_left_is_only_estimated_after_five_percent():
    assert jobs.estimate_remaining_s(10.0, 0.04) is None
    assert jobs.estimate_remaining_s(None, 0.5) is None
    assert jobs.estimate_remaining_s(10.0, 0.5) == 10.0
    assert jobs.estimate_remaining_s(30.0, 0.25) == 90.0


def test_live_fields_describe_the_queue_and_the_running_job():
    q = jobs.JobQueue()
    q.put("x", ("x.mp4", {}))
    q.put("y", ("y.mp4", {}))
    assert jobs.live_fields(q, {"id": "y", "status": "queued"}) == {"queue_position": 2}
    q.get()                                   # x starts
    q.mark_started("x")
    q._started["x"] -= 10.0                   # pretend x has been running for 10 s (clock resolution)
    fields = jobs.live_fields(q, {"id": "x", "status": "running", "progress": 0.5})
    assert isinstance(fields["eta_s"], float) and fields["eta_s"] >= 0
    assert jobs.live_fields(q, {"id": "x", "status": "running", "progress": 0.01}) == {"eta_s": None}
    assert jobs.live_fields(q, {"id": "x", "status": "done"}) == {}
