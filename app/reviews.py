"""Human review records for flagged items, kept apart from the AI results.

A person's decision never changes a detection. Reviews live in their own SQLite file
(<data dir>/reviews.db), so app.db keeps its schema and the AI output stays exactly as produced.
Nothing here is used for training.

Every submission is a new row. Reviewing an item again adds a row: the newest one is the current
decision and the earlier ones stay as history.
"""
from __future__ import annotations

import datetime as dt
import re
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS human_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT NOT NULL UNIQUE,
  analysis_id TEXT NOT NULL, event_id INTEGER NOT NULL, alert_id INTEGER NOT NULL,
  decision TEXT NOT NULL, status TEXT NOT NULL, observation TEXT NOT NULL DEFAULT '',
  ai_category TEXT NOT NULL, ai_title TEXT NOT NULL, evidence_available INTEGER NOT NULL,
  reviewed_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS human_reviews_item ON human_reviews (analysis_id, event_id);
"""
PENDING = "pending"
# decision -> review status. "Normal activity" means the flag was not warranted. "Other" has no
# status of its own, so it counts as uncertain and needs a written explanation.
DECISIONS = {"correct": "confirmed", "incorrect": "incorrect", "normal": "incorrect",
             "unusual": "confirmed", "uncertain": "uncertain", "other": "uncertain"}
MAX_OBSERVATION = 2000
# Existing alert status that matches each review status, so the alert list and badge stay in step.
ALERT_STATUS = {"confirmed": "confirmed", "incorrect": "dismissed", "uncertain": "escalated"}


class ReviewConflict(Exception):
    """Someone reviewed the item after this form was opened."""


def validate(decision: str, observation: str, submission_id: str) -> str:
    """Return the cleaned observation, or raise ValueError with a message for the reviewer."""
    if decision not in DECISIONS:
        raise ValueError("Choose a decision before submitting.")
    text = observation.strip()
    if decision == "other" and not text:
        raise ValueError("Describe what you observed when the decision is “Other”.")
    if len(text) > MAX_OBSERVATION:
        raise ValueError(f"The explanation is too long (maximum {MAX_OBSERVATION} characters).")
    if not re.fullmatch(r"[0-9A-Za-z-]{8,64}", submission_id):
        raise ValueError("Invalid submission id. Close the review and open it again.")
    return text


class ReviewStore:
    """Opens the file for each call, so a locked or damaged file affects reviews only."""

    def __init__(self, path: Path, timeout_s: float = 5.0):
        self.path, self.timeout_s = Path(path), timeout_s

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.path), timeout=self.timeout_s, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.executescript(SCHEMA)
        except BaseException:
            db.close()
            raise
        return db

    def add(self, alert: dict, decision: str, observation: str, submission_id: str,
            previous_id: int | None, evidence_available: bool) -> dict:
        """Save one review. Sending the same submission_id again returns the saved row.
        `previous_id` is the newest review the reviewer saw; ReviewConflict if that has changed."""
        text = validate(decision, observation, submission_id)
        item = (alert["analysis_id"], alert["event_id"])
        with closing(self._open()) as db:
            db.execute("BEGIN IMMEDIATE")            # check and insert as one step
            try:
                row = db.execute("SELECT * FROM human_reviews WHERE submission_id=?", (submission_id,)).fetchone()
                if row:
                    if (row["analysis_id"], row["event_id"]) != item:
                        raise ValueError("This submission belongs to another item.")
                    db.execute("ROLLBACK")
                    return dict(row)
                last = db.execute("SELECT MAX(id) FROM human_reviews WHERE analysis_id=? AND event_id=?",
                                  item).fetchone()[0]
                if last != previous_id:
                    raise ReviewConflict("This item was reviewed after you opened it. "
                                         "Close this panel and open it again to see the latest review.")
                cur = db.execute(
                    "INSERT INTO human_reviews (submission_id, analysis_id, event_id, alert_id, decision, status, "
                    "observation, ai_category, ai_title, evidence_available, reviewed_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (submission_id, *item, alert["id"], decision, DECISIONS[decision], text, alert["category"],
                     alert["title"], int(evidence_available), dt.datetime.now().isoformat(timespec="seconds")))
                row = db.execute("SELECT * FROM human_reviews WHERE id=?", (cur.lastrowid,)).fetchone()
                db.execute("COMMIT")
                return dict(row)
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def history(self, analysis_id: str, event_id: int) -> list[dict]:
        """All reviews of one item, newest first."""
        with closing(self._open()) as db:
            return [dict(r) for r in db.execute("SELECT * FROM human_reviews WHERE analysis_id=? AND event_id=? "
                                                "ORDER BY id DESC", (analysis_id, event_id))]

    def latest(self) -> dict[tuple[str, int], dict]:
        """The current review of every reviewed item."""
        with closing(self._open()) as db:
            rows = db.execute("SELECT * FROM human_reviews WHERE id IN "
                              "(SELECT MAX(id) FROM human_reviews GROUP BY analysis_id, event_id)").fetchall()
        return {(r["analysis_id"], r["event_id"]): dict(r) for r in rows}

    def delete_analysis(self, analysis_id: str) -> None:
        with closing(self._open()) as db:
            db.execute("DELETE FROM human_reviews WHERE analysis_id=?", (analysis_id,))


def attach(alerts: list[dict], latest: dict | None) -> list[dict]:
    """Add human_status and human_review to alert rows. `latest` None = reviews could not be read:
    the status is then "unavailable", never a false "pending"."""
    for a in alerts:
        r = (latest or {}).get((a["analysis_id"], a["event_id"]))
        a["human_review"] = r
        a["human_status"] = "unavailable" if latest is None else (r["status"] if r else PENDING)
    return alerts


def summarize(alerts: list[dict]) -> dict:
    """Counts over the flagged items that exist now. Each item counts once, by its newest review."""
    n = {k: sum(a["human_status"] == k for a in alerts) for k in (PENDING, "confirmed", "incorrect", "uncertain")}
    return {"total": len(alerts), **n, "completed": n["confirmed"] + n["incorrect"] + n["uncertain"]}
