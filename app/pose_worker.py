"""Pose worker: MediaPipe Pose Landmarker (lite) on selected video frames.

Runs in its OWN Python environment (`.pose-venv`, see README), because MediaPipe
pulls in an OpenCV build that conflicts with the main project environment. It
imports nothing from the `app` package, so it works with only mediapipe and
opencv installed.

Usage (normally started by app/pose_bridge.py):
    python app/pose_worker.py --request req.json --output out.json
    python app/pose_worker.py --check --model models/pose/pose_landmarker_lite.task

Request JSON:
    {"video": "<path>", "frames": [[frame_index, time_s], ...],
     "model": "<path to pose_landmarker_lite.task>", "num_poses": 4}

Output JSON: {"ok": true, "frames": [{"frame", "t", "poses": [{"lm": {idx: [x, y, vis]}}]}],
              "stats": {...}}   or   {"ok": false, "error": "..."}
Landmark x, y are normalised to the image (0..1); vis is MediaPipe's visibility.
Only the landmarks used by the posture rules are written.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

USED_LANDMARKS = {0: "nose", 11: "l_shoulder", 12: "r_shoulder", 23: "l_hip", 24: "r_hip",
                  25: "l_knee", 26: "r_knee", 27: "l_ankle", 28: "r_ankle"}


class _ProcMem(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _peak_rss_mb() -> float | None:
    """Peak working set of this process in MB (Windows); None elsewhere."""
    if not sys.platform.startswith("win"):
        return None
    try:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcMem), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pm = _ProcMem()
        pm.cb = ctypes.sizeof(_ProcMem)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pm), pm.cb):
            return round(pm.PeakWorkingSetSize / 2**20, 1)
    except OSError:
        return None
    return None


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(model: Path) -> dict:
    """Environment and model check. Does not run inference."""
    out: dict = {"python": sys.version.split()[0], "model_present": model.is_file()}
    try:
        import mediapipe as mp
        out["mediapipe"] = mp.__version__
    except Exception as exc:  # noqa: BLE001
        out["mediapipe_error"] = str(exc)
    try:
        import cv2
        out["opencv"] = cv2.__version__
    except Exception as exc:  # noqa: BLE001
        out["opencv_error"] = str(exc)
    if model.is_file():
        out["model_bytes"] = model.stat().st_size
        out["model_sha256"] = _sha256_prefix(model)
    out["ok"] = "mediapipe" in out and "opencv" in out and out["model_present"]
    return out


def run(request: dict) -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    model = Path(request["model"])
    if not model.is_file():
        raise FileNotFoundError(f"pose model not found: {model.name}")
    video = Path(request["video"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("the video could not be opened for pose extraction")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    wanted = sorted((int(f), float(t)) for f, t in request["frames"])
    want_index = {f: t for f, t in wanted}
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=int(request.get("num_poses", 4)),
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    t0 = time.perf_counter()
    landmarker = vision.PoseLandmarker.create_from_options(opts)
    load_s = time.perf_counter() - t0

    frames_out, pose_ms, read = [], [], 0
    last_ts = -1
    try:
        idx = 0
        last_wanted = wanted[-1][0] if wanted else -1
        while idx <= last_wanted:
            if idx in want_index:
                ok, frame = cap.read()
            else:
                ok = cap.grab()
                frame = None
            if not ok:
                break
            if idx in want_index:
                read += 1
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # MediaPipe needs strictly increasing timestamps (milliseconds)
                ts_ms = max(last_ts + 1, int(round(idx / fps * 1000)))
                last_ts = ts_ms
                t1 = time.perf_counter()
                res = landmarker.detect_for_video(img, ts_ms)
                pose_ms.append((time.perf_counter() - t1) * 1000)
                poses = []
                for lms in res.pose_landmarks:
                    lm = {}
                    for k in USED_LANDMARKS:
                        p = lms[k]
                        lm[str(k)] = [round(p.x, 4), round(p.y, 4), round(p.visibility, 3)]
                    poses.append({"lm": lm})
                frames_out.append({"frame": idx, "t": want_index[idx], "w": w, "h": h, "poses": poses})
            idx += 1
    finally:
        cap.release()
        landmarker.close()

    stats = {
        "load_s": round(load_s, 3),
        "frames_requested": len(wanted),
        "frames_processed": read,
        "pose_ms_mean": round(sum(pose_ms) / len(pose_ms), 1) if pose_ms else None,
        "pose_ms_max": round(max(pose_ms), 1) if pose_ms else None,
        "peak_rss_mb": _peak_rss_mb(),
        "mediapipe": mp.__version__,
        "opencv": cv2.__version__,
    }
    return {"ok": True, "frames": frames_out, "stats": stats}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--request", help="JSON request file")
    ap.add_argument("--output", help="JSON result file")
    ap.add_argument("--check", action="store_true", help="check the environment and model only")
    ap.add_argument("--model", help="model path for --check")
    args = ap.parse_args(argv)
    if args.check:
        info = check(Path(args.model or "models/pose/pose_landmarker_lite.task"))
        print(json.dumps(info, indent=1))
        return 0 if info["ok"] else 1
    if not args.request or not args.output:
        ap.error("--request and --output are required (or use --check)")
    try:
        result = run(json.loads(Path(args.request).read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - the bridge needs a clear error, not a traceback
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    Path(args.output).write_text(json.dumps(result), encoding="utf-8")
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
