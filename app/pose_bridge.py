"""Bridge between the main application and the pose worker (app/pose_worker.py).

The worker runs in a separate Python environment (default `.pose-venv` inside the
project). Paths are configurable and never hard-coded to one computer:
  - environment variable HAD_POSE_PYTHON, else configs/app.yaml `posture.python`
  - environment variable HAD_POSE_MODEL,  else configs/app.yaml `posture.model_path`
Relative paths are resolved against the project folder.

Nothing here downloads anything. The model file must already be present (see app/README.md).
Posture results are independent of the anomaly decision: they are never passed to
decide_video and never create an alert.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from app.posture import analyse_people, assign_poses_to_people

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parent / "pose_worker.py"
DEFAULT_PYTHON = ".pose-venv/Scripts/python.exe" if sys.platform.startswith("win") else ".pose-venv/bin/python"
DEFAULT_MODEL = "models/pose/pose_landmarker_lite.task"
SETUP_HINT = "See app/README.md, section 'Pose environment (sitting / standing / walking)'."
LABEL = "Sitting / standing / walking (experimental)"


class PoseError(RuntimeError):
    """The pose worker could not run or returned an error."""


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def pose_python(cfg: dict | None) -> Path:
    return _resolve(os.environ.get("HAD_POSE_PYTHON") or (cfg or {}).get("python") or DEFAULT_PYTHON)


def pose_model(cfg: dict | None) -> Path:
    return _resolve(os.environ.get("HAD_POSE_MODEL") or (cfg or {}).get("model_path") or DEFAULT_MODEL)


def _base(status: str, summary: str, cfg: dict | None) -> dict:
    return {"experimental": True, "validated": False, "label": LABEL, "status": status,
            "summary": summary, "people": [],
            "pose_python": str(pose_python(cfg)), "model": pose_model(cfg).name}


def worker_check(cfg: dict | None, timeout: float = 120) -> dict:
    """Run the worker's --check mode in the pose environment. Never imports MediaPipe here."""
    py = pose_python(cfg)
    if not py.is_file():
        raise PoseError(f"pose environment not found at {py}")
    try:
        proc = subprocess.run([str(py), str(WORKER), "--check", "--model", str(pose_model(cfg))],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise PoseError("pose environment check timed out") from exc
    except OSError as exc:   # e.g. the file exists but is not a working interpreter
        raise PoseError(f"pose environment cannot be started: {exc}") from exc
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise PoseError(f"pose environment check failed: {proc.stderr.strip()[:300]}") from exc
    if not info.get("ok"):
        raise PoseError("pose environment is incomplete: " + json.dumps(
            {k: v for k, v in info.items() if k.endswith("error") or k in ("model_present", "mediapipe", "opencv")}))
    return info


def backend_status(cfg: dict | None) -> dict:
    """What the posture lane can do right now. Runs the environment check (a subprocess), not inference."""
    cfg = cfg or {}
    if not cfg.get("enabled", False):
        return _base("disabled", "Posture rules are disabled in configs/app.yaml.", cfg)
    py, model = pose_python(cfg), pose_model(cfg)
    if not py.is_file():
        return _base("unavailable", f"Pose environment not found ({py.name}). {SETUP_HINT}", cfg)
    if not model.is_file():
        return _base("unavailable", f"Pose model file not found ({model.name}). {SETUP_HINT}", cfg)
    try:
        info = worker_check(cfg)
    except PoseError as exc:
        return _base("unavailable", f"{exc}. {SETUP_HINT}", cfg)
    return _base("ready", f"Pose environment ready (MediaPipe {info.get('mediapipe')}). "
                          "Labels appear only where the lower body is visible.", cfg)


def run_worker(video: Path, frames: list[tuple[int, float]], cfg: dict | None, work_dir: Path) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    req = work_dir / "pose_request.json"
    out = work_dir / "pose_result.json"
    req.write_text(json.dumps({"video": str(video), "frames": [[f, t] for f, t in frames],
                               "model": str(pose_model(cfg)), "num_poses": int((cfg or {}).get("num_poses", 4))}),
                   encoding="utf-8")
    timeout = float((cfg or {}).get("worker_timeout_s", 900))
    try:
        proc = subprocess.run([str(pose_python(cfg)), str(WORKER), "--request", str(req), "--output", str(out)],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise PoseError(f"pose worker exceeded {timeout:.0f} s") from exc
    except OSError as exc:
        raise PoseError(f"pose environment cannot be started: {exc}") from exc
    if not out.is_file():
        raise PoseError(f"pose worker produced no output: {proc.stderr.strip()[-300:]}")
    result = json.loads(out.read_text(encoding="utf-8"))
    if not result.get("ok"):
        raise PoseError(result.get("error", "unknown pose worker error"))
    return result


def _pose_features(pose: dict, w: int, h: int) -> dict | None:
    """Pixel-space hip centre, torso length and knee ratio of one pose. None if not measurable at all."""
    lm = {int(k): v for k, v in pose["lm"].items()}

    def pt(i):
        x, y, v = lm[i]
        return (x * w, y * h, v)

    l_hip, r_hip = pt(23), pt(24)
    l_sh, r_sh = pt(11), pt(12)
    if min(l_hip[2], r_hip[2]) < 0.5 or min(l_sh[2], r_sh[2]) < 0.5:
        return None
    hip = ((l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2)
    sh = ((l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2)
    torso = ((sh[0] - hip[0]) ** 2 + (sh[1] - hip[1]) ** 2) ** 0.5
    if torso < 20:
        return None
    knee_ok = min(pt(25)[2], pt(26)[2]) >= 0.5
    ankle_ok = min(pt(27)[2], pt(28)[2]) >= 0.5
    knee_ratio = None
    if knee_ok:
        knee_y = (pt(25)[1] + pt(26)[1]) / 2
        knee_ratio = (knee_y - hip[1]) / torso
    return {"hip_x": hip[0], "hip_y": hip[1], "torso_px": torso,
            "knee_visible": knee_ok, "ankle_visible": ankle_ok, "knee_ratio": knee_ratio}


def features_by_track(worker: dict, det_samples: list[dict]) -> tuple[dict, dict]:
    """Link each measured pose to a tracked person at the same frame, using the detector's boxes.
    Returns (features per track id, diagnostics)."""
    persons_at = {}
    for s in det_samples:
        persons = [d for d in s["dets"] if d["label"] == "person"]
        boxes = [(tuple(d["box"]), tid) for d, tid in zip(persons, s["ids"])]
        persons_at[s["frame"]] = boxes
    feats: dict[int, list[dict]] = {}
    diag = {"frames": 0, "poses": 0, "poses_measured": 0, "poses_linked": 0,
            "poses_lower_body_visible": 0, "poses_not_linked": 0}
    for fr in worker.get("frames", []):
        diag["frames"] += 1
        boxes = persons_at.get(fr["frame"], [])
        measured = []
        for pose in fr["poses"]:
            diag["poses"] += 1
            f = _pose_features(pose, fr["w"], fr["h"])
            if f is None:
                continue
            diag["poses_measured"] += 1
            measured.append(f)
        if not measured:
            continue
        ids = assign_poses_to_people([(f["hip_x"], f["hip_y"]) for f in measured], boxes)
        for f, tid in zip(measured, ids):
            if tid is None:
                diag["poses_not_linked"] += 1
                continue
            diag["poses_linked"] += 1
            if f["knee_visible"]:
                diag["poses_lower_body_visible"] += 1
            feats.setdefault(tid, []).append({"t": fr["t"], **f})
    return feats, diag


def analyse_posture(video: Path, det_samples: list[dict], cfg: dict | None, work_dir: Path,
                    posture_cfg_thresholds: dict | None = None) -> dict:
    """Full posture lane for one video: check the environment, run the worker on the detector's
    sampled frames, link poses to tracked people, and apply the posture rules."""
    status = backend_status(cfg)
    if status["status"] != "ready":
        return status
    frames = [(s["frame"], s["t"]) for s in det_samples]
    try:
        worker = run_worker(video, frames, cfg, work_dir)
    except PoseError as exc:
        return {**_base("error", f"Pose extraction failed: {exc}", cfg)}
    feats, diag = features_by_track(worker, det_samples)
    result = analyse_people(feats, posture_cfg_thresholds)
    labels = {}
    for p in result["people"]:
        for s in p["segments"]:
            labels[s["label"]] = labels.get(s["label"], 0) + 1
    reportable = sum(n for lab, n in labels.items() if lab in ("standing", "sitting", "walking"))
    result["status"] = "ok" if reportable else "no_observations"
    result.update({
        "label": LABEL, "pose_python": str(pose_python(cfg)), "model": pose_model(cfg).name,
        "diagnostics": diag, "worker_stats": worker.get("stats", {}),
        "segment_counts": labels,
    })
    if result["status"] == "ok":
        result["summary"] = (f"Sitting / standing / walking observations for {len(result['people'])} tracked "
                             f"person(s). Labels are experimental and not validated.")
    else:
        result["summary"] = (f"Pose landmarks were found in {diag['poses_measured']} of {diag['poses']} poses. "
                             f"No standing, sitting or walking segment met the rules; uncertain and "
                             f"not-measurable segments are shown but not reported as a posture.")
    return result
