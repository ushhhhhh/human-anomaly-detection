"""Regression tests for four backend faults found in review:

1. a database error while a job starts used to escape run_job and kill the worker thread;
2. the worker loop must go on after a job it cannot run;
3. a rejected image upload (too large or empty) must not leave an empty result folder;
4. the analyses list limit must be clamped to 1..1000.

Temporary folders only. HAD_APP_DATA_DIR points app.server at a temporary data folder, so the
live app_data/app.db is never opened."""
import asyncio
import io
import os
import sys

import pytest
from starlette.datastructures import UploadFile

from app import jobs
from app.storage import Store


class _FailOnFirstRunningWrite:
    """Wraps a real Store. The first write that sets status "running" raises, the way a locked
    or unavailable database would. Every other call goes straight to the real store."""

    def __init__(self, store):
        self._store = store
        self.failures = 0

    def update(self, aid, **fields):
        if fields.get("status") == "running" and self.failures == 0:
            self.failures += 1
            raise OSError("database is locked")
        return self._store.update(aid, **fields)

    def __getattr__(self, name):
        return getattr(self._store, name)


def _ok_result():
    return {"kind": "video", "decision": {"status": "normal", "events": [], "alerts": []}, "people_max": 0}


def _analyze_ok(path, out_dir, cfg, progress):
    out_dir.mkdir(parents=True, exist_ok=True)
    return _ok_result()


# ---------------------------------------------------------------- 1. run_job survives a store error
def test_a_store_error_while_starting_marks_the_job_failed_and_returns(tmp_path):
    store, q = Store(tmp_path / "data"), jobs.JobQueue()
    flaky = _FailOnFirstRunningWrite(store)
    store.create("first", "video", "a.mp4", {})
    assert jobs.run_job(flaky, q, "first", "a.mp4", {}, _analyze_ok, lambda o: {}) == "failed"
    row = store.get("first")
    assert row["status"] == "failed"
    assert "Could not record the analysis" in row["error"]
    assert q.running is None                      # the queue is released for the next job


def test_the_queue_keeps_working_after_a_store_error(tmp_path):
    store, q = Store(tmp_path / "data"), jobs.JobQueue()
    flaky = _FailOnFirstRunningWrite(store)
    store.create("first", "video", "a.mp4", {})
    store.create("second", "video", "b.mp4", {})
    assert jobs.run_job(flaky, q, "first", "a.mp4", {}, _analyze_ok, lambda o: {}) == "failed"
    assert jobs.run_job(flaky, q, "second", "b.mp4", {}, _analyze_ok, lambda o: {}) == "done"
    assert store.get("second")["status"] == "done"


# ---------------------------------------------------------------- 2. the worker loop goes on
class _StopWorker(BaseException):
    """Ends the otherwise endless worker loop in the test."""


class _ScriptedQueue:
    """Hands out the given jobs in order, then stops the worker loop."""

    def __init__(self, jobs_to_give):
        self._jobs = list(jobs_to_give)
        self.finished = []

    def get(self):
        if not self._jobs:
            raise _StopWorker()
        return self._jobs.pop(0)

    def finish(self, aid):
        self.finished.append(aid)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("hardening_app_data")
    old = os.environ.get("HAD_APP_DATA_DIR")
    os.environ["HAD_APP_DATA_DIR"] = str(data_dir)
    sys.modules.pop("app.server", None)
    try:
        import app.server as srv
        yield srv
    finally:
        sys.modules.pop("app.server", None)
        if old is None:
            os.environ.pop("HAD_APP_DATA_DIR", None)
        else:
            os.environ["HAD_APP_DATA_DIR"] = old


def test_the_worker_loop_continues_after_a_job_raises(server, monkeypatch):
    srv = server
    store = srv.STORE
    store.create("bad1", "video", "bad.mp4", {})
    store.create("good2", "video", "good.mp4", {})
    scripted = _ScriptedQueue([("bad1", ("bad.mp4", {})), ("good2", ("good.mp4", {}))])
    calls = []

    def fake_run_job(st, q, aid, path, options, analyze, make_cfg):
        calls.append(aid)
        if aid == "bad1":
            raise RuntimeError("unexpected failure outside the analysis")
        return "done"

    monkeypatch.setattr(srv.jobs, "run_job", fake_run_job)
    with pytest.raises(_StopWorker):
        srv._worker(scripted)                          # the real background worker keeps the real queue
    assert calls == ["bad1", "good2"]                  # the second job was still taken
    assert store.get("bad1")["status"] == "failed"
    assert scripted.finished == ["bad1", "good2"]      # every job is released from the queue


# ---------------------------------------------------------------- 3. rejected upload leaves no folder
def _upload(data: bytes, name: str = "frame.png") -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=name)


def _result_folders(store) -> set[str]:
    root = store.result_dir("probe").parent
    return {p.name for p in root.iterdir()} if root.exists() else set()


def test_an_empty_image_upload_is_rejected_without_leaving_a_folder(server):
    srv = server
    before = _result_folders(srv.STORE)
    with pytest.raises(srv.HTTPException) as err:
        asyncio.run(srv.analyze_image_ep(file=_upload(b"")))
    assert err.value.status_code == 400
    assert _result_folders(srv.STORE) == before


def test_an_oversized_image_upload_is_rejected_without_leaving_a_folder(server, monkeypatch):
    srv = server
    monkeypatch.setitem(srv.CFG["server"], "max_upload_mb", 0)   # any byte is too large
    before = _result_folders(srv.STORE)
    with pytest.raises(srv.HTTPException) as err:
        asyncio.run(srv.analyze_image_ep(file=_upload(b"\x89PNG-not-really-a-png")))
    assert err.value.status_code == 413
    assert _result_folders(srv.STORE) == before


# ---------------------------------------------------------------- 4. list limit is clamped
class _RecordingStore:
    def __init__(self):
        self.asked = []

    def list(self, limit):
        self.asked.append(limit)
        return []


@pytest.mark.parametrize("requested, used", [(20, 20), (0, 1), (-5, 1), (10**9, 1000), (1000, 1000)])
def test_the_list_limit_is_kept_between_1_and_1000(server, monkeypatch, requested, used):
    rec = _RecordingStore()
    monkeypatch.setattr(server, "STORE", rec)
    assert server.list_analyses(limit=requested) == []
    assert rec.asked == [used]
