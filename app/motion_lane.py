"""On-demand, experimental motion-pattern check for one uploaded video.

Runs ``experiments/motion_pattern`` on the video of a finished analysis and stores the
output only in ``motion.json`` (or ``motion_error.json`` after a failed run) inside that
analysis folder.

This module deliberately does NOT import the storage, decision, anomaly or pipeline code.
It never reads or writes ``result.json``, alerts, statistics or the event list, so a motion
result cannot create, change or remove an alert. It is not part of the printable report or
the CSV exports.

Outcomes describe measured visible motion only. They are not a classification of
fighting, violence, aggression, arguments, shouting, facial expressions or physical contact.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
import uuid
from pathlib import Path

from experiments.motion_pattern import motion_patterns as mp

RESULT_FILE = "motion.json"
ERROR_FILE = "motion_error.json"
SCHEMA = "motion_pattern_check/1"
LABEL = "Motion-pattern check · EXPERIMENTAL – NOT VALIDATED"
DISCLAIMER = (
    "EXPERIMENTAL – NOT VALIDATED. Measures visible motion in 1-second windows (optical flow). "
    "It does not identify fighting, violence, aggression, arguments, shouting, facial expressions "
    "or physical contact, and it has not been evaluated on labelled data. It does not create, "
    "change or remove any alert, and it is not included in the report or CSV exports."
)

_lock = threading.Lock()
_active: dict[str, str] = {}  # analysis id -> run id, only while a run is in progress


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, obj: dict) -> None:
    """Atomic write. Refuses to create a missing analysis folder, so a deleted analysis stays deleted."""
    if not path.parent.is_dir():
        raise FileNotFoundError("analysis folder no longer exists")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _payload(res: dict, run_id: str, started: str, finished: str) -> dict:
    wins = res.get("windows", [])
    cam_share = (sum(1 for w in wins if w["camera_shift"] > mp.CAMERA_LIMIT_PX) / len(wins)) if wins else None
    return {
        "schema": SCHEMA,
        "label": LABEL,
        "experimental": True,
        "validated": False,
        "disclaimer": DISCLAIMER,
        "run_id": run_id,
        "started": started,
        "finished": finished,
        "finished_ts": time.time(),  # orders runs; the ISO string has only 1 s resolution
        "outcome": res["outcome"],
        "reason": res.get("reason", ""),
        "flagged": res.get("flagged", []),  # each: t_start_s, t_end_s, reason (measured values), features
        "windows_total": len(wins),
        "camera_windows_share": round(cam_share, 3) if cam_share is not None else None,
        "camera_limit_px": mp.CAMERA_LIMIT_PX,
        "repeat": res.get("repeat"),
        "measured_features": list(mp.FEATURES),
        "not_measured": res.get("not_measured", []),
        "settings": {"sample_fps": mp.SAMPLE_FPS, "window_s": mp.WINDOW_S, "z_threshold": mp.Z_THRESHOLD,
                     "move_px": mp.MOVE_PX, "min_windows": mp.MIN_WINDOWS,
                     "camera_share_max": mp.CAMERA_SHARE_MAX},
    }


def is_running(aid: str) -> bool:
    with _lock:
        return aid in _active


def start(aid: str, video_path: Path, out_dir: Path) -> str:
    """Start one run in a background thread and return its run id.

    Raises RuntimeError if a run is already in progress for this analysis.
    """
    with _lock:
        if aid in _active:
            raise RuntimeError("A motion-pattern check is already running for this video.")
        run_id = uuid.uuid4().hex[:12]
        _active[aid] = run_id
    try:
        threading.Thread(target=_run, args=(aid, run_id, Path(video_path), Path(out_dir)),
                         daemon=True, name=f"motion-{aid}").start()
    except Exception:
        with _lock:
            _active.pop(aid, None)
        raise
    return run_id


def _run(aid: str, run_id: str, video: Path, out_dir: Path) -> None:
    started = _now()
    try:
        res = mp.analyse_clip(video)
        _write_json(out_dir / RESULT_FILE, _payload(res, run_id, started, _now()))
        (out_dir / ERROR_FILE).unlink(missing_ok=True)
    except Exception as exc:  # the run is isolated: a failure must not affect the analysis
        try:
            _write_json(out_dir / ERROR_FILE, {"run_id": run_id, "started": started, "finished": _now(),
                                               "finished_ts": time.time(),
                                               "message": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass  # folder gone (analysis deleted) or unwritable: nothing to record
    finally:
        with _lock:
            _active.pop(aid, None)


def status(aid: str, out_dir: Path) -> dict:
    """Current state for the dashboard.

    ``showing`` says whether ``result`` is the latest completed run ("latest"), an earlier
    completed run while a newer run is running or has failed ("earlier"), or nothing ("none").
    """
    running = is_running(aid)
    result = _read_json(Path(out_dir) / RESULT_FILE)
    error = _read_json(Path(out_dir) / ERROR_FILE)
    error_is_newer = bool(error) and (result is None or error.get("finished_ts", 0) > result.get("finished_ts", 0))
    if running:
        state = "running"
    elif error_is_newer:
        state = "error"
    elif result:
        state = "done"
    else:
        state = "not_run"
    if result is None:
        showing = "none"
    elif state == "done":
        showing = "latest"
    else:
        showing = "earlier"
    return {"state": state, "running": running, "result": result, "showing": showing,
            "error": error if error_is_newer else None, "label": LABEL, "disclaimer": DISCLAIMER}
