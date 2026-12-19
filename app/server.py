"""FastAPI backend + static dashboard.

    python -m app            -> http://127.0.0.1:8000
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import logging
import os
import re
import sqlite3
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import jobs
from app.activity import activity_info
from app import dataset_context, motion_lane, reviews
from app.decision import SUPPORTED
from app.storage import Store, StorageBusy
from src.utils import PROJECT_ROOT, load_config, resolve_path

log = logging.getLogger("app.server")
CFG = load_config(PROJECT_ROOT / "configs" / "app.yaml")
GUNS_MANIFEST = resolve_path(load_config(PROJECT_ROOT / "configs" / "video_datasets.yaml")["manifest"])
DATASET_LABELS = dataset_context.labels_enabled(CFG)   # research-only, off by default (configs/app.yaml)
# HAD_APP_DATA_DIR points the server at another data folder (used by the integration tests).
# HAD_DB_MIGRATE=apply lets the server upgrade an older database (with a verified backup first).
# The default "refuse" never changes an existing database: an older schema stops the start with a message.
_DATA = os.environ.get("HAD_APP_DATA_DIR") or CFG["server"]["data_dir"]
_MEDIA = CFG["server"].get("media_dir")
STORE = Store(resolve_path(_DATA), resolve_path(_MEDIA) if _MEDIA and not os.environ.get("HAD_APP_DATA_DIR") else None,
              migrate=os.environ.get("HAD_DB_MIGRATE", "refuse"))
REVIEWS = reviews.ReviewStore(STORE.dir / "reviews.db")   # human decisions, separate from the AI results
STATIC = Path(__file__).resolve().parent / "static"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
SPEED = {"fast": 1.0, "balanced": 2.0, "detailed": 4.0}            # detector frames per second
SENSITIVITY = {"high": 3.0, "default": 3.5, "low": 4.5}            # robust z threshold

app = FastAPI(title="Human Anomaly Detection", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
JOBS = jobs.JobQueue()   # one worker runs the analyses one at a time


def _safe_name(name: str) -> str:
    base = Path(name or "upload").name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "upload"
    return base[-80:]


def _video_cfg(options: dict) -> dict:
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["video"]["detect_fps"] = SPEED.get(options.get("speed"), cfg["video"]["detect_fps"])
    cfg["anomaly"]["z_threshold"] = SENSITIVITY.get(options.get("sensitivity"), cfg["anomaly"]["z_threshold"])
    return cfg


def _worker(queue=None):
    """Take jobs one at a time, forever. Any error here is logged and the loop goes on, so one bad
    job cannot stop the queue for everyone else. `queue` is injectable for tests; the server uses JOBS."""
    from app.pipeline import analyze_video
    q = JOBS if queue is None else queue
    while True:
        aid, payload = q.get()
        try:
            path, options = payload
            jobs.run_job(STORE, q, aid, path, options, analyze_video, _video_cfg)
        except Exception:  # noqa: BLE001 - last-resort guard; run_job already handles analysis errors
            log.exception("Worker could not run analysis %s", aid)
            try:
                STORE.update(aid, status="failed", error="The worker could not run this analysis", message="Failed")
            except Exception:  # noqa: BLE001
                log.exception("Could not record the failure of analysis %s", aid)
        finally:
            q.finish(aid)


threading.Thread(target=_worker, daemon=True, name="video-worker").start()


async def _save_upload(file: UploadFile, dest: Path) -> int:
    limit = int(CFG["server"]["max_upload_mb"]) * 1024 * 1024
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {CFG['server']['max_upload_mb']} MB")
            fh.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "The uploaded file is empty")
    return size


async def _stage_upload(file: UploadFile, dest: Path) -> tuple[int, str]:
    """Stream an upload to a staging file while hashing it. Returns (size, sha256).

    The staged file is removed on any failure, including a client that disconnects mid-upload,
    so an interrupted upload leaves nothing behind.
    """
    limit = int(CFG["server"]["max_upload_mb"]) * 1024 * 1024
    h = hashlib.sha256()
    size = 0
    done = False
    try:
        with open(dest, "wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File larger than {CFG['server']['max_upload_mb']} MB")
                h.update(chunk)
                fh.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty")
        done = True
        return size, h.hexdigest()
    finally:
        if not done:
            dest.unlink(missing_ok=True)


def _video_file(a: dict) -> Path | None:
    """The video of a video analysis: the shared file for new analyses, the analysis folder's copy
    for earlier ones (unchanged)."""
    if a.get("media_sha256"):
        return STORE.blob_for(a["id"])
    return STORE.result_dir(a["id"]) / Path(a["filename"]).name


# ---------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


# ---------------------------------------------------------------- analysis
@app.post("/api/analyze/image")
async def analyze_image_ep(file: UploadFile = File(...)):
    name = _safe_name(file.filename)
    if Path(name).suffix.lower() not in IMAGE_EXT:
        raise HTTPException(415, "Unsupported image type. Use JPEG, PNG, BMP, WebP or TIFF.")
    aid = uuid.uuid4().hex[:12]
    d = STORE.result_dir(aid)
    d.mkdir(parents=True, exist_ok=True)
    path = d / ("upload" + Path(name).suffix.lower())
    try:
        await _save_upload(file, path)
    except HTTPException:                   # rejected (too large or empty): leave no folder behind
        try:
            d.rmdir()
        except OSError:
            pass
        raise
    STORE.create(aid, "image", name, {})
    from starlette.concurrency import run_in_threadpool
    from app.pipeline import AnalysisError, analyze_image
    try:
        STORE.update(aid, status="running")
        res = await run_in_threadpool(analyze_image, path, d, CFG)
        res["original"] = path.name
        STORE.finish(aid, res)
    except AnalysisError as exc:           # the file is not a usable image: a known, user-facing failure
        STORE.update(aid, status="failed", error=str(exc), message="Failed")
        raise HTTPException(422, str(exc))
    except Exception as exc:  # noqa: BLE001 - every other failure must still end in a visible final status
        log.exception("Image analysis %s failed unexpectedly", aid)
        msg = f"Unexpected error while analysing the image ({type(exc).__name__}: {exc})"
        STORE.update(aid, status="failed", error=msg, message="Failed")
        raise HTTPException(500, msg)
    row = STORE.get(aid)
    row.pop("media_sha256", None)
    return {"id": aid, **row, "result": res, "alerts": _with_reviews(STORE.alerts(aid))}


@app.post("/api/analyze/video")
async def analyze_video_ep(file: UploadFile = File(...), speed: str = Form("balanced"),
                           sensitivity: str = Form("default")):
    name = _safe_name(file.filename)
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise HTTPException(415, "Unsupported video type. Use MP4, AVI, MOV, MKV, WebM or MPEG.")
    aid = uuid.uuid4().hex[:12]
    staged = STORE.tmp_dir / f"{aid}.part{Path(name).suffix.lower()}"
    size, sha = await _stage_upload(file, staged)
    from app.pipeline import AnalysisError, probe_video
    try:
        meta = probe_video(staged)
    except AnalysisError as exc:
        staged.unlink(missing_ok=True)
        raise HTTPException(422, str(exc))
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    options = {"speed": speed if speed in SPEED else "balanced",
               "sensitivity": sensitivity if sensitivity in SENSITIVITY else "default"}
    try:
        blob = STORE.commit_video(aid, name, options, staged, sha, Path(name).suffix.lower(), size)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    STORE.update(aid, message=f"Queued ({JOBS.qsize()} ahead)")
    JOBS.put(aid, (blob, options))
    return {"id": aid, "status": "queued", "video": meta}


@app.get("/api/analyses")
def list_analyses(limit: int = 100):
    limit = max(1, min(int(limit), 1000))   # keep one request from loading the whole history
    rows = STORE.list(limit)
    for r in rows:
        r.pop("media_sha256", None)
    return rows


@app.get("/api/analyses/{aid}")
def get_analysis(aid: str):
    a = STORE.get(aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    if a["status"] == "done":
        a["result"] = STORE.result(aid)
        a["alerts"] = _with_reviews(STORE.alerts(aid))
    if a["kind"] == "video" and a["status"] == "done" and DATASET_LABELS:
        # research-only dataset label (see app/dataset_context.py); not a detection result
        a["dataset_context"] = dataset_context.for_analysis(STORE.result_dir(aid), a["filename"], GUNS_MANIFEST,
                                                            a.get("media_sha256"))
    a.pop("media_sha256", None)
    a.update(jobs.live_fields(JOBS, a))   # queue position / time left: live values, not stored
    return a


@app.post("/api/analyses/{aid}/cancel", status_code=202)
def cancel_analysis(aid: str):
    try:
        outcome = jobs.request_cancel_job(STORE, JOBS, aid)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return {"id": aid, "status": outcome}


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: str):
    a = STORE.get(aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    if a["status"] in ("queued", "running"):
        raise HTTPException(409, "Analysis is still running")
    try:
        STORE.delete(aid)
    except StorageBusy as exc:
        raise HTTPException(409, str(exc))
    try:
        REVIEWS.delete_analysis(aid)
    except sqlite3.Error:                   # the analysis is gone, so these rows are never shown or counted
        log.exception("Could not remove the human reviews of analysis %s", aid)
    return {"deleted": aid}


# ---------------------------------------------------------------- experimental motion-pattern check
# Runs only when requested. Its output is kept in motion.json and never touches result.json,
# alerts, statistics or the report.
@app.get("/api/analyses/{aid}/motion")
def motion_status(aid: str):
    if not STORE.get(aid):
        raise HTTPException(404, "Analysis not found")
    return motion_lane.status(aid, STORE.result_dir(aid))


@app.post("/api/analyses/{aid}/motion", status_code=202)
def motion_start(aid: str):
    a = STORE.get(aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    if a["kind"] != "video":
        raise HTTPException(400, "The motion-pattern check applies to uploaded videos only.")
    if a["status"] != "done":
        raise HTTPException(409, "Wait until the analysis has finished.")
    d = STORE.result_dir(aid)
    video = _video_file(a)
    if video is None or not video.is_file():
        raise HTTPException(404, "Video file not found for this analysis.")
    try:
        motion_lane.start(aid, video, d)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return motion_lane.status(aid, d)


@app.get("/media/{aid}/{path:path}")
def media(aid: str, path: str):
    if not re.fullmatch(r"[0-9a-f]{12}", aid):
        raise HTTPException(404)
    base = STORE.result_dir(aid).resolve()
    f = (base / path).resolve()
    if base in f.parents and f.is_file():
        return FileResponse(f)
    # shared video file, requested under its stored name (for example the browser preview of an upload)
    blob = STORE.blob_for(aid)
    if blob is not None and blob.name == path and blob.is_file():
        return FileResponse(blob)
    raise HTTPException(404)


# ---------------------------------------------------------------- dashboard / alerts
@app.get("/api/stats")
def stats():
    return {**STORE.stats(), "queue": JOBS.qsize()}


def _dataset_category(aid: str) -> str | None:
    """Dataset category of a video analysis (SHA-256 manifest match). A label, not a detection.
    Returns nothing unless the research-only switch is on."""
    if not DATASET_LABELS:
        return None
    a = STORE.get(aid)
    if not a or a["kind"] != "video" or a["status"] != "done":
        return None
    ctx = dataset_context.for_analysis(STORE.result_dir(aid), a["filename"], GUNS_MANIFEST, a.get("media_sha256"))
    return (ctx or {}).get("category")


def _with_reviews(rows: list[dict]) -> list[dict]:
    """Add the human review to alert rows. Alerts still load if the review file cannot be read."""
    try:
        latest = REVIEWS.latest()
    except sqlite3.Error:
        log.exception("Human reviews could not be read")
        latest = None
    return reviews.attach(rows, latest)


@app.get("/api/alerts")
def alerts():
    rows = _with_reviews(STORE.alerts())
    cats: dict = {}
    for r in rows:
        if r["analysis_id"] not in cats:
            cats[r["analysis_id"]] = _dataset_category(r["analysis_id"])
        r["dataset_category"] = cats[r["analysis_id"]]
    return rows


class Review(BaseModel):
    status: str
    note: str = ""


@app.post("/api/alerts/{alert_id}/review")
def review(alert_id: int, body: Review):
    try:
        ok = STORE.review(alert_id, body.status, body.note[:500])
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not ok:
        raise HTTPException(404, "Alert not found")
    return {"id": alert_id, "review_status": body.status}


# ---------------------------------------------------------------- human review of flagged items
class HumanReview(BaseModel):
    decision: str = ""
    observation: str = ""
    submission_id: str = ""
    previous_id: int | None = None


def _alert(alert_id: int) -> dict:
    a = next((x for x in STORE.alerts() if x["id"] == alert_id), None)
    if a is None:
        raise HTTPException(404, "This flagged item no longer exists.")
    return a


def _evidence_file(a: dict) -> bool:
    return bool(a["frame_image"]) and (STORE.result_dir(a["analysis_id"]) / a["frame_image"]).is_file()


@app.get("/api/human-reviews/stats")
def human_review_stats():
    rows = _with_reviews(STORE.alerts())
    if any(r["human_status"] == "unavailable" for r in rows):
        raise HTTPException(503, "Human reviews could not be read.")
    return reviews.summarize(rows)


@app.get("/api/alerts/{alert_id}/human-review")
def human_review_item(alert_id: int):
    """Everything the review panel shows. Values the AI did not produce are null, never filled in."""
    a = _alert(alert_id)
    try:
        history = REVIEWS.history(a["analysis_id"], a["event_id"])
    except sqlite3.Error:
        log.exception("Human reviews could not be read")
        raise HTTPException(503, "Human reviews could not be read. Try again in a moment.")
    try:
        res = STORE.result(a["analysis_id"]) or {}
    except (OSError, ValueError):               # result file damaged: show what the alert row holds
        res = {}
    frame_time, objects = None, []
    if a["kind"] == "image":
        objects = [{"label": o["label"], "score": o["score"]} for o in res.get("concern_objects", [])]
    else:
        events = (res.get("decision") or {}).get("events", [])
        frame_time = next((e.get("frame_time_s") for e in events if e.get("id") == a["event_id"]), None)
        if a["detector_confidence"] is not None:    # only events that used an object detection
            said = " ".join([a["title"], *a["evidence"]])
            objects = [{"label": o["label"], "score": o["max_score"]} for o in res.get("objects_of_concern", [])
                       if o["label"] in said and o["start_s"] <= a["end_s"] + 1 and a["start_s"] <= o["end_s"] + 1]
    return {"alert": a, "frame_time_s": frame_time, "objects": objects,
            "evidence_available": _evidence_file(a), "history": history}


@app.post("/api/alerts/{alert_id}/human-review")
def submit_human_review(alert_id: int, body: HumanReview):
    a = _alert(alert_id)
    try:
        saved = REVIEWS.add(a, body.decision, body.observation, body.submission_id, body.previous_id,
                            _evidence_file(a))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except reviews.ReviewConflict as exc:
        raise HTTPException(409, str(exc))
    except sqlite3.Error:
        log.exception("Human review of alert %s was not saved", alert_id)
        raise HTTPException(503, "The review database could not be used. Try again in a moment.")
    try:                                        # keep the existing alert status in step; the review is already safe
        STORE.review(alert_id, reviews.ALERT_STATUS[saved["status"]], a["note"] or "")
    except sqlite3.Error:
        log.exception("Alert %s: the review was saved but the alert status was not updated", alert_id)
    return saved


@app.get("/api/models")
def models():
    from app.anomaly import AnomalyScorer
    from app.detection import ObjectDetector
    try:
        anomaly = AnomalyScorer(CFG["anomaly"]).info()
    except Exception as exc:  # noqa: BLE001
        anomaly = {"name": "unavailable", "error": str(exc)}
    return {"detector": ObjectDetector.info(CFG["detector"]), "anomaly": anomaly,
            "tracker": {"name": "Greedy centre-distance tracker (project code)",
                        "limitations": "no re-identification; distinct-person counts are approximate"},
            "decision": {"name": "Rule-based evidence fusion (app/decision.py)",
                         "rule": "alerts need agreeing evidence; context-dependent cues alone are review/info"},
            "activity": activity_info(CFG["activity"]),
            "capabilities": SUPPORTED, "settings": {
                "speed_presets_detect_fps": SPEED, "sensitivity_presets_z": SENSITIVITY,
                "anomaly_fps": CFG["video"]["anomaly_fps"], "max_duration_s": CFG["video"]["max_duration_s"]}}


# ---------------------------------------------------------------- reports
def _fmt_t(s):
    if s is None:
        return ""
    m, sec = divmod(float(s), 60)
    return f"{int(m):02d}:{sec:05.2f}"


@app.get("/api/analyses/{aid}/report.csv")
def report_csv(aid: str):
    a, res = STORE.get(aid), STORE.result(aid)
    if not a or not res:
        raise HTTPException(404, "No completed analysis")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["analysis_id", "file", "kind", "overall_status"])
    w.writerow([aid, a["filename"], a["kind"], res["decision"]["status_label"]])
    w.writerow([])
    if res["kind"] == "video":
        w.writerow(["event_id", "category", "level", "title", "start", "end", "start_s", "end_s",
                    "anomaly_peak_z", "detector_confidence", "speed_peak_body_heights_per_s",
                    "people_in_frame", "evidence"])
        for e in res["decision"]["events"]:
            w.writerow([e.get("id"), e["label"], e["level"], e["title"], _fmt_t(e["start_s"]), _fmt_t(e["end_s"]),
                        e["start_s"], e["end_s"], e.get("anomaly_peak_z", ""), e.get("detector_confidence", ""),
                        e.get("speed_peak", ""), e.get("people_in_frame", ""), " | ".join(e["evidence"])])
        c = res.get("camera_motion")
        if c:
            w.writerow([])
            w.writerow(["camera_check", c.get("status"), c.get("summary", c.get("message", "")),
                        "warning" if c.get("warning") else "no warning", c.get("message", "") if c.get("warning") else ""])
        pc = res.get("people_counting")
        if pc:
            w.writerow([])
            w.writerow(["people_counting", pc.get("status"), "visible_max", pc.get("visible_max"),
                        "visible_median", pc.get("visible_median"), "unique_estimate_APPROX", pc.get("unique_estimate"),
                        "approximate", pc.get("approximate"), " | ".join(pc.get("approximate_reasons", []))])
            w.writerow(["people_counting_rule", pc.get("rule", ""), pc.get("not_validated", "")])
        po = res.get("posture")
        if po:
            w.writerow([])
            w.writerow(["EXPERIMENTAL sitting/standing/walking (not validated)", po.get("status"), po.get("summary", "")])
            w.writerow(["track_id", "label", "start", "end", "start_s", "end_s"])
            for p in po.get("people", []):
                for s in p["segments"]:
                    w.writerow([p["track_id"], s["label"], _fmt_t(s["start_s"]), _fmt_t(s["end_s"]),
                                s["start_s"], s["end_s"]])
        g = res.get("gesture_activity")
        if g:
            w.writerow([])
            w.writerow(["EXPERIMENTAL upper-body movement (descriptive only, not an alert)", g.get("status"),
                        g.get("summary", "")])
            w.writerow(["track_id", "start", "end", "start_s", "end_s", "duration_s", "active_share"])
            for e in g.get("per_person", []):
                w.writerow([e["track_id"], _fmt_t(e["start_s"]), _fmt_t(e["end_s"]), e["start_s"], e["end_s"],
                            e["duration_s"], e["active_share"]])
            if g.get("not_measurable_people"):
                w.writerow(["track_id", "not_measurable_reason"])
                for n in g["not_measurable_people"]:
                    w.writerow([n["track_id"], n["text"]])
    else:
        w.writerow(["label", "score", "x1", "y1", "x2", "y2"])
        for d in res["detections"]:
            w.writerow([d["label"], d["score"], *d["box"]])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="report_{aid}.csv"'})


@app.get("/api/reports/history.csv")
def history_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "kind", "file", "created", "status", "people", "events", "decision"])
    for a in STORE.list(10000):
        w.writerow([a["id"], a["kind"], a["filename"], a["created"], a["status"], a["people"], a["events"],
                    a["decision"]])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="analysis_history.csv"'})


@app.get("/reports/{aid}", response_class=HTMLResponse)
def report_page(aid: str):
    """Printable report (use the browser's Print -> Save as PDF)."""
    a, res = STORE.get(aid), STORE.result(aid)
    if not a or not res:
        raise HTTPException(404, "No completed analysis")
    m = models()
    e = html.escape
    rows, img = "", ""
    if res["kind"] == "video":
        for ev in res["decision"]["events"]:
            pic = f'<img src="/media/{aid}/{e(ev["frame_image"])}">' if ev.get("frame_image") else ""
            rows += (f"<tr><td>{ev.get('id')}</td><td>{e(ev['label'])}<br><small>{e(ev['title'])}</small></td>"
                     f"<td>{_fmt_t(ev['start_s'])} - {_fmt_t(ev['end_s'])}</td>"
                     f"<td>{ev.get('anomaly_peak_z', '-')}</td><td>{ev.get('detector_confidence', '-')}</td>"
                     f"<td>{ev.get('speed_peak', '-')}</td><td>{'<br>'.join(e(x) for x in ev['evidence'])}</td>"
                     f"<td class=pic>{pic}</td></tr>")
        facts = (f"Duration {res['duration_s']} s at {res['fps']} fps; detector {res['sampling']['detect_fps']} fps, "
                 f"anomaly model {res['sampling']['anomaly_fps']} fps. Max people visible in one sampled frame: "
                 f"{res['people_max']} (exact for each frame); unique people (approximate estimate): "
                 f"{(res.get('people_counting') or {}).get('unique_estimate', res['people_distinct'])}. "
                 f"Processing time {res['processing_s']} s.")
        po = res.get("posture") or {}
        facts += f" Sitting / standing / walking (experimental): {e(po.get('summary', 'not run'))}" 
    else:
        img = f'<img class="main" src="/media/{aid}/{e(res["annotated"])}">'
        facts = (f"{res['people_count']} people; objects: "
                 + (", ".join(f"{o['label']} x{o['count']}" for o in res["objects"]) or "none")
                 + f". {e(res['decision']['reason'])}")
    gest = ""
    c = res.get("camera_motion") if res["kind"] == "video" else None
    if c and c.get("warning"):
        gest += (f"<h2>Recording warning: moving camera</h2><p><b>{e(c.get('summary', ''))}</b> "
                 f"{e(c.get('message', ''))}</p>")
    g = res.get("gesture_activity") if res["kind"] == "video" else None
    if g:
        items = "".join(f"<li>{e(o['text'])}</li>" for o in g.get("observations", []))
        items += "".join(f"<li>Person #{n['track_id']}: {e(n['text'])}</li>" for n in g.get("not_measurable_people", []))
        gest = (f"<h2>Upper-body movement (EXPERIMENTAL)</h2><p>{e(g.get('summary', ''))}</p>"
                f"{'<ul>' + items + '</ul>' if items else ''}<p class=muted>{e(g.get('not_interpreted', ''))}</p>")
    caps = "".join(f"<tr><td>{e(c['capability'])}</td><td>{e(c['status'])}</td><td>{e(c['how'])}</td></tr>"
                   for c in m["capabilities"])
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>Report {aid}</title><style>
body{{font:13px/1.5 'Segoe UI',system-ui,sans-serif;color:#111;max-width:1000px;margin:24px auto;padding:0 16px}}
h1{{font-size:20px;margin:0}} h2{{font-size:15px;margin:22px 0 6px;border-bottom:1px solid #ccc}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:5px;vertical-align:top;text-align:left}}
th{{background:#f2f4f7}} .pic img{{width:180px}} img.main{{max-width:100%}} .muted{{color:#555}}
button{{margin:8px 0;padding:6px 12px}} @media print{{button{{display:none}}}}</style></head><body>
<button onclick="print()">Print / Save as PDF</button>
<h1>Analysis report - {e(a['filename'])}</h1>
<p class=muted>ID {aid} - {a['kind']} - analysed {e(a['finished'] or a['created'])}</p>
<h2>Summary</h2><p><b>Status: {e(res['decision']['status_label'])}</b>. {facts}</p>{img}
{'<h2>Events</h2><table><tr><th>#</th><th>Category</th><th>Time</th><th>Anomaly z</th><th>Detector conf.</th><th>Speed (bh/s)</th><th>Evidence</th><th>Frame</th></tr>' + rows + '</table>' if res['kind'] == 'video' else ''}
{gest}
<h2>Models</h2><p>Detector: {e(m['detector']['name'])} - {e(m['detector']['trained_on'])}.<br>
Anomaly: {e(m['anomaly'].get('name', ''))} - {e(m['anomaly'].get('trained_on', ''))}; {e(m['anomaly'].get('calibration', ''))}.</p>
<h2>Capabilities and limits</h2><table><tr><th>Capability</th><th>Status</th><th>Notes</th></tr>{caps}</table>
<p class=muted>Anomaly z-scores and detector confidences are different quantities and are reported separately.
Alerts are decision support for a human reviewer, not proof of a crime.</p></body></html>"""
    return HTMLResponse(page)
