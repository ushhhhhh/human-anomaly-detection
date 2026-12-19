"""Image and video analysis pipelines (CPU).

Video: one sequential decode pass. On every `anomaly` sample the research
model's features are computed (ResNet-18 + frame difference over 0.1 s); on
every `detect` sample the COCO detector and tracker run. Afterwards the
anomaly scores are calibrated within the video, fast-movement episodes and
objects of concern are collected, the decision engine builds events, and a
representative annotated frame is saved for each event.

EXPERIMENTAL: on every detect sample the per-person upper-body movement is
measured as well (app/gesture.py). It is reported as a descriptive observation
only: it is not passed to the decision engine and never creates an alert.

EXPERIMENTAL activity recognition (app/activity.py, pretrained S3D Kinetics-400)
runs after the anomaly pass and is reported separately. It never feeds the decision
engine and never creates an alert.

WARNING ONLY: camera movement is measured on the same samples (app/camera.py).
When the camera moves during much of the video a warning is shown, because the
anomaly model assumes a fixed camera. It changes no threshold, event, decision
or alert.
"""
from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path

import logging

import cv2
import numpy as np

from app.anomaly import AnomalyScorer
from app.decision import decide_image, decide_video, group_object_hits
from app.detection import ObjectDetector, SimpleTracker, draw_detections, fast_movement_episodes
from app.camera import CameraMotionMonitor
from app.gesture import GestureObserver
from app.people_count import summarise_people
from app.pose_bridge import analyse_posture

log = logging.getLogger("app.pipeline")
BROWSER_CODECS = {"avc1", "h264", "H264", "vp80", "VP80", "vp90", "VP90", "av01", "AV01", "vp08", "vp09"}


class AnalysisError(Exception):
    pass


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise AnalysisError("The file is not a readable image (JPEG, PNG, BMP, WebP or TIFF).")
    return img


def _save_jpg(path: Path, img: np.ndarray, max_w: int = 1280) -> str:
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise AnalysisError("Could not encode output image")
    path.write_bytes(buf.tobytes())
    return path.name


def _object_summary(dets) -> list[dict]:
    c = collections.Counter(d.label for d in dets if d.label != "person")
    return [{"label": k, "count": v,
             "max_score": round(max(d.score for d in dets if d.label == k), 3)} for k, v in c.most_common()]


# ======================================================================
def analyze_image(path: Path, out_dir: Path, cfg: dict) -> dict:
    t0 = time.time()
    img = _read_image(path)
    det_cfg = cfg["detector"]
    dets = ObjectDetector(det_cfg)(img)
    people = [d for d in dets if d.label == "person"]
    concern_names = set(det_cfg["concern_objects"])
    concern = [d.to_dict() for d in dets if d.label in concern_names and d.score >= det_cfg["concern_score"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = _save_jpg(out_dir / "annotated.jpg", draw_detections(img, dets, None, concern_names))
    try:
        ref = AnomalyScorer(cfg["anomaly"]).single_image_distance(img)
    except Exception as exc:  # noqa: BLE001 - reference value only
        ref = {"error": str(exc)}
    decision = decide_image(len(people), concern)
    return {
        "kind": "image", "width": int(img.shape[1]), "height": int(img.shape[0]),
        "people_count": len(people), "people": [d.to_dict() for d in people],
        "objects": _object_summary(dets), "detections": [d.to_dict() for d in dets],
        "concern_objects": concern, "annotated": annotated,
        "activities": {"status": "not supported",
                       "reason": "Activities such as fighting, snatching or running are temporal and cannot "
                                 "be established from a single image."},
        "anomaly": {"status": "not applicable",
                    "reason": "The anomaly model needs a video: Objective 3 showed its scores are only "
                              "meaningful relative to the same scene, and one image has no scene reference.",
                    "reference": ref},
        "decision": decision, "processing_s": round(time.time() - t0, 2),
    }


# ======================================================================
def probe_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AnalysisError("The file could not be opened as a video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise AnalysisError("No frames could be decoded from the video.")
    if not fps or math.isnan(fps) or fps <= 0 or fps > 240:
        fps = 25.0
    return {"fps": float(fps), "frames": n, "codec": codec, "width": int(frame.shape[1]),
            "height": int(frame.shape[0]), "duration_s": round(n / fps, 2) if n else None}


def analyze_video(path: Path, out_dir: Path, cfg: dict, progress=lambda p, msg: None) -> dict:
    t0 = time.time()
    v, det_cfg, trk = cfg["video"], cfg["detector"], cfg["tracking"]
    meta = probe_video(path)
    fps = meta["fps"]
    max_frames = int(v["max_duration_s"] * fps)
    total = min(meta["frames"] or max_frames, max_frames)
    det_step = max(1, round(fps / float(v["detect_fps"])))
    an_step = max(1, round(fps / float(v["anomaly_fps"])))
    mo_off = max(1, round(fps * float(v["motion_offset_s"])))
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    # browser preview: keep the original if the codec plays in browsers, else VP8 WebM
    ext = path.suffix.lower()
    need_preview = not (ext in (".mp4", ".webm", ".m4v") and meta["codec"] in BROWSER_CODECS)
    writer, preview_name, size = None, path.name, None
    if need_preview:
        scale = min(1.0, float(v["preview_max_width"]) / meta["width"])
        size = (int(meta["width"] * scale) // 2 * 2, int(meta["height"] * scale) // 2 * 2)
        preview_name = "preview.webm"
        writer = cv2.VideoWriter(str(out_dir / preview_name), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
        if not writer.isOpened():
            writer, preview_name = None, None

    detector = ObjectDetector(det_cfg)
    scorer = AnomalyScorer(cfg["anomaly"])
    tracker = SimpleTracker(trk["max_gap_s"], trk["max_speed"])
    gesture = GestureObserver(cfg.get("gesture"))
    gesture_error = None
    camera = CameraMotionMonitor(cfg.get("camera"))
    camera_error = None
    concern_names = set(det_cfg["concern_objects"])
    buf: collections.deque = collections.deque(maxlen=mo_off + 1)
    det_samples, obj_hits, object_counts = [], [], collections.Counter()
    a_times, a_raw, pend_chw, pend_mot, pend_t = [], [], [], [], []

    def flush():
        if pend_chw:
            a_raw.extend(scorer.score_batch(pend_chw, pend_mot).tolist())
            a_times.extend(pend_t)
            pend_chw.clear(); pend_mot.clear(); pend_t.clear()

    cap = cv2.VideoCapture(str(path))
    i = 0
    last_report = 0.0
    decode_stop = None   # frame index where decoding failed before the container's declared end
    try:
        while i < max_frames:
            ok, frame = cap.read()
            if not ok:
                if meta["frames"] and i < min(meta["frames"], max_frames):
                    decode_stop = i
                break
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            buf.append(frame)
            t = i / fps
            if writer is not None:
                same = (frame.shape[1], frame.shape[0]) == size
                writer.write(frame if same else cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
            if i % an_step == 0:
                prev = buf[0] if len(buf) > mo_off else None
                f = scorer.frame_features(frame, prev)
                pend_chw.append(f["chw"]); pend_mot.append(f["motion"]); pend_t.append(t)
                if len(pend_chw) >= 32:
                    flush()
            if i % det_step == 0:
                dets = detector(frame)
                people = [d for d in dets if d.label == "person"]
                ids = tracker.update(t, people)
                if gesture_error is None:
                    try:  # experimental: must never break the main analysis
                        gesture.add(t, buf[0] if len(buf) > mo_off else None, frame, people, ids,
                                    [d for d in dets if d.label != "person"])
                    except Exception as exc:  # noqa: BLE001
                        gesture_error = str(exc)
                if camera_error is None:
                    try:  # warning only: must never break the main analysis
                        camera.add(t, buf[0] if len(buf) > mo_off else None, frame, [p.box for p in people],
                                   mo_off / fps)
                    except Exception as exc:  # noqa: BLE001
                        camera_error = str(exc)
                for d in dets:
                    if d.label != "person":
                        object_counts[d.label] += 1
                    if d.label in concern_names and d.score >= det_cfg["concern_score"]:
                        obj_hits.append({"t": round(t, 2), "label": d.label, "score": round(d.score, 3)})
                det_samples.append({"t": round(t, 2), "frame": i, "people": len(people),
                                    "dets": [d.to_dict() for d in dets], "ids": ids})
            i += 1
            now = time.time()
            if now - last_report > 0.5:
                progress(min(0.97, i / max(total, 1)), f"Analysing frame {i} of ~{total}")
                last_report = now
        flush()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if i == 0:
        raise AnalysisError("No frames could be decoded from the video.")
    decode_warning = None
    if decode_stop is not None:
        decode_warning = (f"Decoding stopped at frame {decode_stop} of about {meta['frames']} declared in the file "
                          f"(the file may be damaged or truncated). The analysis covers the {decode_stop} frames before it.")
        log.warning("%s: %s", path.name, decode_warning)
    duration = i / fps
    progress(0.97, "Calibrating anomaly scores and building events")

    # ---- anomaly calibration (within this video) -------------------------------
    a_times, a_raw = np.asarray(a_times), np.asarray(a_raw)
    anomaly = {"status": "insufficient_evidence", "events": [], "series": []}
    if duration >= v["min_duration_s"] and len(a_raw) >= 10:
        cal = scorer.calibrate(a_times, a_raw, fps / an_step)
        stride = max(1, len(a_times) // 600)
        anomaly = {"status": "ok", "events": cal["events"], "median_raw": round(cal["median"], 3),
                   "ratio_to_ped2_normal": cal["ratio_to_ped2_normal"],
                   "z_threshold": cfg["anomaly"]["z_threshold"],
                   "series": [[round(float(t), 2), round(float(z), 2)]
                              for t, z in zip(a_times[::stride], cal["z"][::stride])]}

    # ---- tracking evidence ---------------------------------------------------------
    tracks = tracker.confirmed(2)
    fast = fast_movement_episodes(tracks, trk["fast_speed"], trk["fast_min_s"], trk["min_box_height"])
    obj_iv = group_object_hits(obj_hits)
    try:
        if camera_error:
            raise RuntimeError(camera_error)
        camera_motion = camera.summarize()
    except Exception as exc:  # noqa: BLE001
        camera_motion = {"status": "error", "warning": False, "message": f"Camera check failed: {exc}"}
    try:
        if gesture_error:
            raise RuntimeError(gesture_error)
        gesture_activity = gesture.summarize(tracks, duration, v["min_duration_s"])
    except Exception as exc:  # noqa: BLE001
        gesture_activity = {"experimental": True, "status": "error", "observations": [], "per_person": [],
                            "label": "Sustained upper-body movement (experimental)",
                            "summary": f"Gesture observation failed: {exc}"}
    people_series = [[s["t"], s["people"]] for s in det_samples]
    people_max = max((s["people"] for s in det_samples), default=0)
    # counting: visible per frame (exact for that frame) vs unique estimate (approximate)
    people_counting = summarise_people(det_samples, tracker.tracks, cfg.get("people"))
    decision = decide_video(duration, v["min_duration_s"], anomaly["events"], fast, obj_iv,
                            int(det_cfg["concern_min_detections"]), people_max,
                            camera_warning=bool(camera_motion.get("warning")))

    # ---- representative frames -------------------------------------------------------
    cap = cv2.VideoCapture(str(path))

    def grab(t_s: float):
        if not det_samples:
            return None, None
        s = min(det_samples, key=lambda d: abs(d["t"] - t_s))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s["frame"])
        ok, fr = cap.read()
        if not ok:
            return None, s
        if fr.ndim == 2:
            fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
        from app.detection import Detection
        dets = [Detection(d["label"], d["score"], tuple(d["box"])) for d in s["dets"]]
        return draw_detections(fr, dets, s["ids"], concern_names), s

    try:
        for k, ev in enumerate(decision["events"]):
            img, s = grab(ev["peak_time_s"])
            if img is not None:
                ev["frame_image"] = "frames/" + _save_jpg(frames_dir / f"event_{k + 1:02d}.jpg", img, 960)
                ev["frame_time_s"] = s["t"]
                ev["people_in_frame"] = s["people"]
            ev["id"] = k + 1
        busiest = max(det_samples, key=lambda d: d["people"], default=None)
        thumb_t = busiest["t"] if busiest and busiest["people"] else duration / 2
        img, _ = grab(thumb_t)
        thumb = "frames/" + _save_jpg(frames_dir / "thumbnail.jpg", img, 640) if img is not None else None
    finally:
        cap.release()

    # ---- EXPERIMENTAL activity recognition: separate from the anomaly decision -------------
    activity = {"status": "disabled", "summary": "Activity recognition is disabled in configs/app.yaml."}
    if cfg.get("activity", {}).get("enabled", False):
        from app.activity import WeightsUnavailable, analyse_activity
        progress(0.985, "Recognising activity (experimental)")
        try:
            activity = analyse_activity(path, fps, i, cfg["activity"])
        except WeightsUnavailable as exc:
            activity = {"status": "unavailable", "summary": str(exc), "windows": [], "segments": []}
        except Exception as exc:  # noqa: BLE001 - activity must never break the main analysis
            activity = {"status": "error", "summary": f"Activity recognition failed: {exc}",
                        "windows": [], "segments": []}
    from app.activity import combined_reading
    combined = combined_reading(activity, anomaly["status"], anomaly["events"])
    # EXPERIMENTAL posture lane (separate pose environment, see app/pose_bridge.py).
    # Runs after the anomaly decision; its output never reaches decide_video and never alerts.
    progress(0.99, "Estimating body pose (experimental)")
    try:
        posture = analyse_posture(path, det_samples, cfg.get("posture"), out_dir / "pose")
    except Exception as exc:  # noqa: BLE001 - posture must never break the main analysis
        posture = {"experimental": True, "validated": False, "status": "error", "people": [],
                   "summary": f"Posture analysis failed: {exc}"}

    result = {
        "kind": "video", "fps": round(fps, 3), "codec": meta["codec"], "width": meta["width"],
        "height": meta["height"], "frames_analysed": i, "duration_s": round(duration, 2),
        "truncated": bool(meta["frames"] and meta["frames"] > max_frames),
        "decode_warning": decode_warning,
        "preview": preview_name, "thumbnail": thumb,
        "sampling": {"detect_fps": round(fps / det_step, 2), "anomaly_fps": round(fps / an_step, 2),
                     "motion_offset_s": round(mo_off / fps, 3)},
        "people_max": people_max,
        "people_distinct": len([tr for tr in tracks if len(tr.points) >= 3]),
        "people_counting": people_counting, "posture": posture,
        "people_series": people_series, "objects": [
            {"label": k, "detections": n} for k, n in object_counts.most_common()],
        "fast_movement": fast, "objects_of_concern": obj_iv, "anomaly": anomaly,
        "gesture_activity": gesture_activity, "camera_motion": camera_motion,
        "activity": activity, "combined": combined,
        "decision": decision, "processing_s": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
