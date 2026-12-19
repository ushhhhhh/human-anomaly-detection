"""SQLite history of analyses and alerts (app_data/app.db, git-ignored)."""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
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
CREATE TABLE IF NOT EXISTS media (
  sha256 TEXT PRIMARY KEY, ext TEXT NOT NULL, size INTEGER NOT NULL, created TEXT NOT NULL);
"""
REVIEW_STATES = ("new", "confirmed", "dismissed", "escalated")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def migrate(db: sqlite3.Connection) -> list[str]:
    """Additive, idempotent schema change for shared video files.

    Adds analyses.media_sha256 (NULL for every existing analysis, whose video stays in its own
    analysis folder). Returns the names of the columns it added; empty on a repeated run.
    """
    cols = {r[1] for r in db.execute("PRAGMA table_info(analyses)")}
    added = []
    if "media_sha256" not in cols:
        db.execute("ALTER TABLE analyses ADD COLUMN media_sha256 TEXT")
        added.append("analyses.media_sha256")
    db.commit()
    return added


# ---------------------------------------------------------------- schema versions and upgrades
# Version 1: analyses + alerts (before the shared media store).
# Version 2: + media table and analyses.media_sha256. Stored in PRAGMA user_version.
SCHEMA_VERSION = 2
_TABLES = ("analyses", "alerts", "media")


class SchemaOutdated(Exception):
    """The database holds an older schema. It must be upgraded (with a backup) before the app uses it."""


def schema_status(db: sqlite3.Connection) -> dict:
    """Describe the schema without changing anything. Safe on a read-only connection."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    fresh = not (tables & set(_TABLES))
    missing_tables = [] if fresh else [t for t in _TABLES if t not in tables]
    missing_columns = []
    if "analyses" in tables:
        cols = {r[1] for r in db.execute("PRAGMA table_info(analyses)")}
        if "media_sha256" not in cols:
            missing_columns.append("analyses.media_sha256")
    return {"user_version": int(db.execute("PRAGMA user_version").fetchone()[0]),
            "fresh": fresh, "missing_tables": missing_tables, "missing_columns": missing_columns,
            "up_to_date": not fresh and not missing_tables and not missing_columns,
            "tables": sorted(tables - {"sqlite_sequence"})}


def describe_status(st: dict) -> str:
    if st["fresh"]:
        return "no application tables (a new database)"
    parts = []
    if st["missing_tables"]:
        parts.append("missing tables: " + ", ".join(st["missing_tables"]))
    if st["missing_columns"]:
        parts.append("missing columns: " + ", ".join(st["missing_columns"]))
    return "; ".join(parts) or "up to date"


def row_counts(db: sqlite3.Connection) -> dict[str, int]:
    names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                      "AND name NOT LIKE 'sqlite_%'")]
    return {n: int(db.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]) for n in names}


def backup_database(db_path: Path, backups_dir: Path) -> Path:
    """Copy a database with SQLite's backup API (consistent even if it is open) and verify the copy:
    integrity check plus the same row count for every table. Raises if the copy is not identical in
    row counts, so an upgrade never proceeds on an unverified backup."""
    db_path, backups_dir = Path(db_path), Path(backups_dir)
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = backups_dir / f"app_{stamp}_before_schema_v{SCHEMA_VERSION}.db"
    src = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    out = sqlite3.connect(str(dest))
    try:
        src.backup(out)
        check = out.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"Backup {dest} failed the integrity check: {check}")
        if row_counts(src) != row_counts(out):
            raise RuntimeError(f"Backup {dest} does not match the source row counts")
    except BaseException:
        out.close()
        src.close()
        dest.unlink(missing_ok=True)
        raise
    out.close()
    src.close()
    return dest


def upgrade_schema(db: sqlite3.Connection, db_path: Path, backups_dir: Path) -> dict:
    """Bring an older database to SCHEMA_VERSION. Additive only: no table or column is dropped,
    no row is changed. A verified backup is written first unless the database is new.
    Raises if any table lost rows."""
    st = schema_status(db)
    if st["up_to_date"]:
        return {"changed": False, "backup": None, "added": [], "status": st}
    backup = None if st["fresh"] else backup_database(db_path, backups_dir)
    before = row_counts(db)
    db.executescript(SCHEMA)                      # CREATE TABLE IF NOT EXISTS: additive
    added = migrate(db)
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    db.commit()
    after = row_counts(db)
    lost = {t: (n, after.get(t, 0)) for t, n in before.items() if after.get(t, 0) < n}
    if lost:
        raise RuntimeError(f"Upgrade removed rows, so it is not accepted: {lost}. Backup: {backup}")
    return {"changed": True, "backup": str(backup) if backup else None, "added": added,
            "rows_before": before, "rows_after": after, "status": schema_status(db)}


class StorageBusy(Exception):
    """A shared video file is still open (for example, being played) and cannot be removed yet."""


class Store:
    """migrate="apply" (default): an older schema is upgraded, with a verified backup first.
    migrate="refuse": an older schema raises SchemaOutdated and the file is not touched.
    The server uses "refuse" unless HAD_DB_MIGRATE=apply is set, so starting it on an existing
    database never changes that database by accident."""

    def __init__(self, data_dir: Path, media_dir: Path | None = None, migrate: str = "apply"):
        if migrate not in ("apply", "refuse"):
            raise ValueError("migrate must be 'apply' or 'refuse'")
        self.dir = Path(data_dir)
        self.media_dir = Path(media_dir) if media_dir else self.dir / "media"
        self.tmp_dir = self.dir / "tmp"
        self.backups_dir = self.dir / "backups"
        (self.dir / "results").mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db_path = self.dir / "app.db"
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self._lock:
            st = schema_status(self.db)
            if not st["fresh"] and not st["up_to_date"] and migrate == "refuse":
                self.db.close()
                raise SchemaOutdated(
                    f"{self.db_path} has an older schema ({describe_status(st)}). Nothing was changed. "
                    f"Preview with: python -m app.db_migrate --db {self.db_path}  "
                    f"Upgrade (writes a verified backup first) with: python -m app.db_migrate --db {self.db_path} --apply")
            upgrade_schema(self.db, self.db_path, self.backups_dir)
            # analyses interrupted by a restart can never finish
            self.db.execute("UPDATE analyses SET status='failed', error='interrupted by server restart' "
                            "WHERE status IN ('queued','running')")
            self.db.commit()
        # Staged uploads that never reached the database belong to no analysis.
        for f in self.tmp_dir.iterdir():
            if f.is_file():
                f.unlink(missing_ok=True)

    def result_dir(self, aid: str) -> Path:
        return self.dir / "results" / aid

    # ---- analyses ----------------------------------------------------------------
    def create(self, aid: str, kind: str, filename: str, options: dict,
               media_sha256: str | None = None) -> None:
        with self._lock:
            self.db.execute("INSERT INTO analyses (id, kind, filename, created, status, options, media_sha256) "
                            "VALUES (?,?,?,?,?,?,?)",
                            (aid, kind, filename, _now(), "queued", json.dumps(options), media_sha256))
            self.db.commit()

    def _refs(self, sha: str) -> int:
        """Number of analyses that use a shared file. Call with the lock held."""
        return self.db.execute("SELECT COUNT(*) FROM analyses WHERE media_sha256=?", (sha,)).fetchone()[0]

    def commit_video(self, aid: str, filename: str, options: dict, staged: Path,
                     sha: str, ext: str, size: int) -> Path:
        """Move a verified upload into the shared media store and create its queued analysis.

        The file move, the media row and the analysis row are written under one lock, so a
        concurrent delete cannot remove a file that this upload is about to reference. When the
        same content is already stored, the existing file is reused and the staged copy is
        discarded. Returns the path of the stored file.
        """
        with self._lock:
            row = self.db.execute("SELECT ext FROM media WHERE sha256=?", (sha,)).fetchone()
            use_ext = row["ext"] if row else ext
            blob = self.media_dir / (sha + use_ext)
            placed = False
            try:
                if blob.is_file():
                    staged.unlink(missing_ok=True)
                else:
                    os.replace(staged, blob)
                    placed = True
                if row is None:
                    self.db.execute("INSERT INTO media (sha256, ext, size, created) VALUES (?,?,?,?)",
                                    (sha, use_ext, size, _now()))
                self.db.execute("INSERT INTO analyses (id, kind, filename, created, status, options, media_sha256) "
                                "VALUES (?,?,?,?,?,?,?)",
                                (aid, "video", filename, _now(), "queued", json.dumps(options), sha))
                self.db.commit()
            except BaseException:
                self.db.rollback()
                if placed and self._refs(sha) == 0:
                    blob.unlink(missing_ok=True)   # do not leave an unreferenced file behind
                raise
        return blob

    def blob_for(self, aid: str) -> Path | None:
        """Shared video file of an analysis, or None for analyses that keep their own copy."""
        with self._lock:
            r = self.db.execute("SELECT m.sha256, m.ext FROM analyses a JOIN media m ON m.sha256 = a.media_sha256 "
                                "WHERE a.id=?", (aid,)).fetchone()
        return self.media_dir / (r["sha256"] + r["ext"]) if r else None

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
        """Remove an analysis, its alerts and its folder. A shared video file is removed only when
        no other analysis references it; legacy analyses (no shared file) are unaffected."""
        with self._lock:
            row = self.db.execute("SELECT media_sha256 FROM analyses WHERE id=?", (aid,)).fetchone()
            sha = row["media_sha256"] if row else None
            try:
                self.db.execute("DELETE FROM alerts WHERE analysis_id=?", (aid,))
                self.db.execute("DELETE FROM analyses WHERE id=?", (aid,))
                if sha and self._refs(sha) == 0:
                    m = self.db.execute("SELECT ext FROM media WHERE sha256=?", (sha,)).fetchone()
                    if m:
                        try:
                            (self.media_dir / (sha + m["ext"])).unlink(missing_ok=True)
                        except OSError as exc:
                            raise StorageBusy("The shared video file is in use. Try again in a moment.") from exc
                        self.db.execute("DELETE FROM media WHERE sha256=?", (sha,))
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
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
