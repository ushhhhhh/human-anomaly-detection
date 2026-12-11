"""SQLite history of analyses and alerts (app_data/app.db, git-ignored)."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, filename TEXT NOT NULL, created TEXT NOT NULL,
  status TEXT NOT NULL, progress REAL DEFAULT 0, message TEXT DEFAULT '',
  people INTEGER, events INTEGER, decision TEXT, options TEXT, error TEXT, finished TEXT);
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL, event_id INTEGER,
  category TEXT, level TEXT, title TEXT, start_s REAL, end_s REAL, frame_image TEXT,
  evidence TEXT, anomaly_peak_z REAL, detector_confidence REAL, speed_peak REAL,
  created TEXT NOT NULL, review_status TEXT DEFAULT 'new', note TEXT DEFAULT '');
"""
REVIEW_STATES = ("new", "confirmed", "dismissed", "escalated")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        (self.dir / "results").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(self.dir / "app.db"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self._lock:
            self.db.executescript(SCHEMA)
            # analyses interrupted by a restart can never finish
            self.db.execute("UPDATE analyses SET status='failed', error='interrupted by server restart' "
                            "WHERE status IN ('queued','running')")
            self.db.commit()

    def result_dir(self, aid: str) -> Path:
        return self.dir / "results" / aid

    # ---- analyses ----------------------------------------------------------------
    def create(self, aid: str, kind: str, filename: str, options: dict) -> None:
        with self._lock:
            self.db.execute("INSERT INTO analyses (id, kind, filename, created, status, options) VALUES (?,?,?,?,?,?)",
                            (aid, kind, filename, _now(), "queued", json.dumps(options)))
            self.db.commit()

    def update(self, aid: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self.db.execute(f"UPDATE analyses SET {cols} WHERE id=?", (*fields.values(), aid))
            self.db.commit()

    def finish(self, aid: str, result: dict) -> None:
        d = result["decision"]
        people = result.get("people_count", result.get("people_max"))
        n_events = len(d.get("events", [])) if result["kind"] == "video" else (1 if d["level"] != "none" else 0)
        (self.result_dir(aid) / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        self.update(aid, status="done", progress=1.0, message="Completed", people=people, events=n_events,
                    decision=d["status"], finished=_now())
        alerts = []
        if result["kind"] == "video":
            for e in d.get("alerts", []):
                alerts.append((aid, e.get("id"), e["category"], e["level"], e["title"], e["start_s"], e["end_s"],
                               e.get("frame_image"), json.dumps(e["evidence"]), e.get("anomaly_peak_z"),
                               e.get("detector_confidence"), e.get("speed_peak"), _now()))
        elif d["level"] != "none":
            conf = max((c["score"] for c in result["concern_objects"]), default=None)
            alerts.append((aid, 0, d["status"], d["level"], "Object of concern in image", None, None,
                           result["annotated"], json.dumps([d["reason"]]), None, conf, None, _now()))
        with self._lock:
            self.db.executemany(
                "INSERT INTO alerts (analysis_id, event_id, category, level, title, start_s, end_s, frame_image, "
                "evidence, anomaly_peak_z, detector_confidence, speed_peak, created) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", alerts)
            self.db.commit()

    def get(self, aid: str) -> dict | None:
        with self._lock:
            r = self.db.execute("SELECT * FROM analyses WHERE id=?", (aid,)).fetchone()
        return dict(r) if r else None

    def result(self, aid: str) -> dict | None:
        f = self.result_dir(aid) / "result.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def list(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM analyses ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def delete(self, aid: str) -> None:
        import shutil
        with self._lock:
            self.db.execute("DELETE FROM alerts WHERE analysis_id=?", (aid,))
            self.db.execute("DELETE FROM analyses WHERE id=?", (aid,))
            self.db.commit()
        shutil.rmtree(self.result_dir(aid), ignore_errors=True)

    # ---- alerts ---------------------------------------------------------------------
    def alerts(self, analysis_id: str | None = None) -> list[dict]:
        q = ("SELECT al.*, an.filename, an.kind FROM alerts al JOIN analyses an ON an.id = al.analysis_id")
        args: tuple = ()
        if analysis_id:
            q += " WHERE al.analysis_id=?"
            args = (analysis_id,)
        with self._lock:
            rows = self.db.execute(q + " ORDER BY al.created DESC, al.start_s", args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["evidence"] = json.loads(d["evidence"] or "[]")
            out.append(d)
        return out

    def review(self, alert_id: int, status: str, note: str = "") -> bool:
        if status not in REVIEW_STATES:
            raise ValueError(f"status must be one of {REVIEW_STATES}")
        with self._lock:
            cur = self.db.execute("UPDATE alerts SET review_status=?, note=? WHERE id=?", (status, note, alert_id))
            self.db.commit()
        return cur.rowcount > 0

    def stats(self) -> dict:
        with self._lock:
            a = self.db.execute(
                "SELECT SUM(kind='video' AND status='done') v, SUM(kind='image' AND status='done') i, "
                "COALESCE(SUM(CASE WHEN status='done' THEN people END),0) p FROM analyses").fetchone()
            al = self.db.execute(
                "SELECT COUNT(*) n, SUM(level='alert') hi, SUM(review_status='new') open FROM alerts").fetchone()
        return {"videos": a["v"] or 0, "images": a["i"] or 0, "people": a["p"] or 0,
                "alerts": al["n"] or 0, "alerts_high": al["hi"] or 0, "alerts_open": al["open"] or 0}
