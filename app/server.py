"""FastAPI backend + static dashboard.

    python -m app            -> http://127.0.0.1:8000
"""
from __future__ import annotations

import csv
import html
import io
import queue
import re
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.decision import SUPPORTED
from app.storage import Store
from src.utils import PROJECT_ROOT, load_config, resolve_path

CFG = load_config(PROJECT_ROOT / "configs" / "app.yaml")
STORE = Store(resolve_path(CFG["server"]["data_dir"]))
STATIC = Path(__file__).resolve().parent / "static"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
SPEED = {"fast": 1.0, "balanced": 2.0, "detailed": 4.0}            # detector frames per second
SENSITIVITY = {"high": 3.0, "default": 3.5, "low": 4.5}            # robust z threshold

app = FastAPI(title="Human Anomaly Detection", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
JOBS: queue.Queue = queue.Queue()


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


def _worker():
    from app.pipeline import analyze_video
    while True:
        aid, path, options = JOBS.get()
        try:
            STORE.update(aid, status="running", message="Starting")
            res = analyze_video(path, STORE.result_dir(aid), _video_cfg(options),
                                lambda p, msg: STORE.update(aid, progress=round(p, 3), message=msg))
            res["options"] = options
            STORE.finish(aid, res)
        except Exception as exc:  # noqa: BLE001 - report every failure to the user
            traceback.print_exc()
            STORE.update(aid, status="failed", error=str(exc), message="Failed")
        finally:
            JOBS.task_done()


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
    await _save_upload(file, path)
    STORE.create(aid, "image", name, {})
    from starlette.concurrency import run_in_threadpool
    from app.pipeline import AnalysisError, analyze_image
    try:
        STORE.update(aid, status="running")
        res = await run_in_threadpool(analyze_image, path, d, CFG)
        res["original"] = path.name
    except AnalysisError as exc:
        STORE.update(aid, status="failed", error=str(exc))
        raise HTTPException(422, str(exc))
    STORE.finish(aid, res)
    return {"id": aid, **STORE.get(aid), "result": res}


@app.post("/api/analyze/video")
async def analyze_video_ep(file: UploadFile = File(...), speed: str = Form("balanced"),
                           sensitivity: str = Form("default")):
    name = _safe_name(file.filename)
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise HTTPException(415, "Unsupported video type. Use MP4, AVI, MOV, MKV, WebM or MPEG.")
    aid = uuid.uuid4().hex[:12]
    d = STORE.result_dir(aid)
    d.mkdir(parents=True, exist_ok=True)
    path = d / name
    await _save_upload(file, path)
    from app.pipeline import AnalysisError, probe_video
    try:
        meta = probe_video(path)
    except AnalysisError as exc:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(422, str(exc))
    options = {"speed": speed if speed in SPEED else "balanced",
               "sensitivity": sensitivity if sensitivity in SENSITIVITY else "default"}
    STORE.create(aid, "video", name, options)
    STORE.update(aid, message=f"Queued ({JOBS.qsize()} ahead)")
    JOBS.put((aid, path, options))
    return {"id": aid, "status": "queued", "video": meta}


@app.get("/api/analyses")
def list_analyses(limit: int = 100):
    return STORE.list(limit)


@app.get("/api/analyses/{aid}")
def get_analysis(aid: str):
    a = STORE.get(aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    if a["status"] == "done":
        a["result"] = STORE.result(aid)
        a["alerts"] = STORE.alerts(aid)
    return a


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: str):
    a = STORE.get(aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    if a["status"] in ("queued", "running"):
        raise HTTPException(409, "Analysis is still running")
    STORE.delete(aid)
    return {"deleted": aid}


@app.get("/media/{aid}/{path:path}")
def media(aid: str, path: str):
    if not re.fullmatch(r"[0-9a-f]{12}", aid):
        raise HTTPException(404)
    base = STORE.result_dir(aid).resolve()
    f = (base / path).resolve()
    if base not in f.parents or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


# ---------------------------------------------------------------- dashboard / alerts
@app.get("/api/stats")
def stats():
    return {**STORE.stats(), "queue": JOBS.qsize()}


@app.get("/api/alerts")
def alerts():
    return STORE.alerts()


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
                 f"anomaly model {res['sampling']['anomaly_fps']} fps. Max people in one frame: {res['people_max']}; "
                 f"tracked people (approx.): {res['people_distinct']}. Processing time {res['processing_s']} s.")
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
