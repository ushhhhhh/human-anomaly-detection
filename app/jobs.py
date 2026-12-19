"""Analysis job queue: one worker, queue information and cancellation.

The web server puts each uploaded video on a queue. One worker thread runs the jobs one at a
time, because the detector and tracker already use the laptop CPU fully.

Cancellation
  * queued job: removed from the queue; it never starts and is marked "cancelled".
  * running job: the analysis stops at its next progress update, which the pipeline sends about
    every 0.5 s of processing and at the start of each later stage. A pose or activity step that
    is already running is not interrupted; the cancel takes effect when that step returns.
    The partial folder is kept with status "cancelled" and can be deleted like any other analysis.

This module does not import the web server, so it can be tested with a temporary database.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque


class Cancelled(BaseException):
    """Raised inside a running analysis when cancellation was requested.

    It derives from BaseException so that the `except Exception` guards inside the pipeline
    (for example around the experimental lanes) cannot swallow it."""


class JobQueue:
    def __init__(self):
        self._cond = threading.Condition()
        self._pending: deque = deque()     # (analysis_id, payload) in arrival order
        self._cancel: set[str] = set()
        self._started: dict[str, float] = {}
        self.running: str | None = None

    # ---- queue ---------------------------------------------------------------
    def put(self, aid: str, payload) -> None:
        with self._cond:
            self._pending.append((aid, payload))
            self._cond.notify()

    def get(self) -> tuple[str, object]:
        with self._cond:
            while not self._pending:
                self._cond.wait()
            aid, payload = self._pending.popleft()
            self.running = aid
            return aid, payload

    def remove(self, aid: str) -> bool:
        """Take a job out of the queue. False if it is not waiting (already taken or never queued)."""
        with self._cond:
            for i, (a, _) in enumerate(self._pending):
                if a == aid:
                    del self._pending[i]
                    return True
            return False

    def qsize(self) -> int:
        with self._cond:
            return len(self._pending)

    def position(self, aid: str) -> int | None:
        """1 = next to start. None when the job is not waiting."""
        with self._cond:
            for i, (a, _) in enumerate(self._pending):
                if a == aid:
                    return i + 1
            return None

    # ---- cancellation and timing ---------------------------------------------
    def request_cancel(self, aid: str) -> None:
        with self._cond:
            self._cancel.add(aid)

    def cancel_requested(self, aid: str) -> bool:
        with self._cond:
            return aid in self._cancel

    def mark_started(self, aid: str) -> None:
        with self._cond:
            self._started[aid] = time.monotonic()

    def elapsed(self, aid: str) -> float | None:
        with self._cond:
            t0 = self._started.get(aid)
        return None if t0 is None else time.monotonic() - t0

    def finish(self, aid: str) -> None:
        with self._cond:
            self.running = None
            self._cancel.discard(aid)
            self._started.pop(aid, None)


def estimate_remaining_s(elapsed_s: float | None, progress: float | None) -> float | None:
    """Rough time left, from the share of work done so far. None until 5 % is done, because the
    first seconds of a video are not a reliable guide."""
    if elapsed_s is None or progress is None or progress < 0.05 or elapsed_s <= 0:
        return None
    return round(elapsed_s * (1 - progress) / progress, 1)


def live_fields(queue: JobQueue, row: dict) -> dict:
    """Extra fields for the status endpoint. Not stored; they describe this moment."""
    out: dict = {}
    if row.get("status") == "queued":
        out["queue_position"] = queue.position(row["id"])
    if row.get("status") == "running":
        out["eta_s"] = estimate_remaining_s(queue.elapsed(row["id"]), row.get("progress"))
    return out


def request_cancel_job(store, queue: JobQueue, aid: str) -> str:
    """Cancel a queued or running analysis. Returns "cancelled" (it was waiting) or
    "cancelling" (it is running and will stop at its next progress update).
    Raises LookupError when the analysis does not exist and ValueError when it is not active."""
    row = store.get(aid)
    if row is None:
        raise LookupError("Analysis not found")
    if row["status"] not in ("queued", "running"):
        raise ValueError("Only queued or running analyses can be cancelled")
    if queue.remove(aid):
        store.update(aid, status="cancelled", message="Cancelled before it started", progress=0.0)
        return "cancelled"
    # Already taken by the worker (or about to be): run_job checks this flag before starting.
    queue.request_cancel(aid)
    return "cancelling"


def run_job(store, queue: JobQueue, aid: str, path, options: dict, analyze, make_cfg) -> str:
    """Run one analysis and record its outcome. Returns "done", "cancelled" or "failed".

    Nothing that goes wrong here may escape: an exception would end the worker thread and every
    later job would wait forever. A failure while writing the status is logged and reported as
    "failed" so the worker can take the next job."""
    try:
        if queue.cancel_requested(aid):
            store.update(aid, status="cancelled", message="Cancelled before it started", progress=0.0)
            return "cancelled"
        queue.mark_started(aid)
        store.update(aid, status="running", message="Starting")

        def progress(p: float, msg: str) -> None:
            if queue.cancel_requested(aid):
                raise Cancelled()
            store.update(aid, progress=round(p, 3), message=msg)

        try:
            res = analyze(path, store.result_dir(aid), make_cfg(options), progress)
            if queue.cancel_requested(aid):   # cancelled during the last stage: keep nothing
                raise Cancelled()
            res["options"] = options
            store.finish(aid, res)
            return "done"
        except Cancelled:
            store.update(aid, status="cancelled", message="Cancelled", error=None)
            return "cancelled"
        except Exception as exc:  # noqa: BLE001 - every failure is reported to the user
            traceback.print_exc()
            store.update(aid, status="failed", error=str(exc), message="Failed")
            return "failed"
    except Exception as exc:  # noqa: BLE001 - the job could not even start or record its outcome
        traceback.print_exc()
        try:
            store.update(aid, status="failed", error=f"Could not record the analysis ({exc})", message="Failed")
        except Exception:  # noqa: BLE001 - the database itself is unavailable; the log has the cause
            traceback.print_exc()
        return "failed"
    finally:
        queue.finish(aid)
