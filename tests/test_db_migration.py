"""Database schema upgrades: refusal, backup-first upgrade, row preservation, CLI.

Every database here is a temporary copy or a synthetic legacy file. The live app_data/app.db is only
read (its hash is compared before and after); it is never opened for writing by these tests.
"""
import hashlib
import shutil
import sqlite3
from pathlib import Path

import pytest

from app import db_migrate
from app import storage
from app.storage import SCHEMA_VERSION, SchemaOutdated, Store, row_counts, schema_status, upgrade_schema

ROOT = Path(__file__).resolve().parent.parent
LIVE_DB = ROOT / "app_data" / "app.db"

LEGACY_SCHEMA = """
CREATE TABLE analyses (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, filename TEXT NOT NULL, created TEXT NOT NULL,
  status TEXT NOT NULL, progress REAL DEFAULT 0, message TEXT DEFAULT '',
  people INTEGER, events INTEGER, decision TEXT, options TEXT, error TEXT, finished TEXT);
CREATE TABLE alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL, event_id INTEGER,
  category TEXT, level TEXT, title TEXT, start_s REAL, end_s REAL, frame_image TEXT,
  evidence TEXT, anomaly_peak_z REAL, detector_confidence REAL, speed_peak REAL,
  created TEXT NOT NULL, review_status TEXT DEFAULT 'new', note TEXT DEFAULT '');
INSERT INTO analyses (id, kind, filename, created, status, decision, options)
  VALUES ('000000000001', 'video', 'legacy.mp4', '2026-12-11T20:46:16', 'done', 'normal', '{}');
INSERT INTO analyses (id, kind, filename, created, status, decision, options)
  VALUES ('000000000002', 'image', 'legacy.jpg', '2026-12-12T09:00:00', 'done', 'normal', '{}');
INSERT INTO alerts (analysis_id, event_id, category, level, title, start_s, end_s, evidence, created)
  VALUES ('000000000001', 1, 'review', 'review', 'Unusual segment', 1.0, 2.5, '[]', '2026-12-11T20:47:00');
"""


def _legacy(path: Path) -> None:
    con = sqlite3.connect(str(path))
    con.executescript(LEGACY_SCHEMA)
    con.commit()
    con.close()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path, sql: str):
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        return [tuple(r) for r in con.execute(sql)]
    finally:
        con.close()


def test_refuse_mode_leaves_an_older_database_byte_for_byte_unchanged(tmp_path):
    db = tmp_path / "app.db"
    _legacy(db)
    before = _sha(db)
    with pytest.raises(SchemaOutdated, match="Nothing was changed"):
        Store(tmp_path, migrate="refuse")
    assert _sha(db) == before
    assert not (tmp_path / "backups").exists()


def test_status_describes_missing_tables_and_columns_without_writing(tmp_path):
    db = tmp_path / "app.db"
    _legacy(db)
    before = _sha(db)
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    st = schema_status(con)
    con.close()
    assert st["missing_tables"] == ["media"]
    assert st["missing_columns"] == ["analyses.media_sha256"]
    assert st["up_to_date"] is False and st["fresh"] is False
    assert _sha(db) == before


def test_apply_writes_a_verified_backup_then_keeps_every_row(tmp_path):
    db = tmp_path / "app.db"
    _legacy(db)
    rows_before = _rows(db, "SELECT * FROM analyses ORDER BY id")
    alerts_before = _rows(db, "SELECT * FROM alerts ORDER BY id")

    st = Store(tmp_path)                                   # default: apply, with a backup first
    backups = sorted((tmp_path / "backups").glob(f"app_*_before_schema_v{SCHEMA_VERSION}.db"))
    assert len(backups) == 1
    assert _rows(backups[0], "SELECT * FROM analyses ORDER BY id") == rows_before   # the backup is complete
    assert _rows(backups[0], "SELECT * FROM alerts ORDER BY id") == alerts_before

    assert _rows(db, "SELECT * FROM analyses ORDER BY id") == [r + (None,) for r in rows_before]
    assert _rows(db, "SELECT * FROM alerts ORDER BY id") == alerts_before
    assert st.db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert st.blob_for("000000000001") is None             # legacy analyses keep their own copy


def test_store_works_normally_after_an_upgrade(tmp_path):
    db = tmp_path / "app.db"
    _legacy(db)
    st = Store(tmp_path)
    st.create("aaaaaaaaaaaa", "video", "new.mp4", {"speed": "fast"}, media_sha256="ab" * 32)
    st.update("aaaaaaaaaaaa", status="done", progress=1.0)
    assert st.get("aaaaaaaaaaaa")["status"] == "done"
    assert st.get("aaaaaaaaaaaa")["media_sha256"] == "ab" * 32
    st.delete("aaaaaaaaaaaa")
    assert st.get("aaaaaaaaaaaa") is None
    assert st.get("000000000001") is not None              # the legacy row was not touched


def test_opening_an_up_to_date_database_makes_no_new_backup(tmp_path):
    _legacy(tmp_path / "app.db")
    Store(tmp_path)                                        # upgrade once (one backup)
    Store(tmp_path)                                        # up to date: nothing to do
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1


def test_fresh_database_is_created_without_any_backup(tmp_path):
    st = Store(tmp_path, migrate="refuse")                 # a new database is not an "older schema"
    assert schema_status(st.db)["up_to_date"] is True
    assert not (tmp_path / "backups").exists()


def test_upgrade_is_refused_if_it_would_lose_rows(tmp_path, monkeypatch):
    db = tmp_path / "app.db"
    _legacy(db)
    con = sqlite3.connect(str(db))

    def bad_migrate(conn):
        conn.execute("DELETE FROM alerts")                 # simulate a broken upgrade step
        conn.commit()
        return []

    monkeypatch.setattr(storage, "migrate", bad_migrate)
    with pytest.raises(RuntimeError, match="removed rows"):
        upgrade_schema(con, db, tmp_path / "backups")
    con.close()
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1   # the backup that allows recovery remains


def test_cli_preview_changes_nothing_and_apply_upgrades_once(tmp_path, capsys):
    db = tmp_path / "app.db"
    _legacy(db)
    before = _sha(db)
    assert db_migrate.main(["--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "Preview only" in out and "missing tables: media" in out
    assert _sha(db) == before

    assert db_migrate.main(["--db", str(db), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "Backup written and verified" in out and "Upgraded" in out
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1

    assert db_migrate.main(["--db", str(db), "--apply"]) == 0
    assert "up to date" in capsys.readouterr().out
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1


def test_cli_reports_a_missing_database(tmp_path, capsys):
    assert db_migrate.main(["--db", str(tmp_path / "nope.db")]) == 2
    assert "No database" in capsys.readouterr().out


@pytest.mark.skipif(not LIVE_DB.is_file(), reason="no live database on this machine")
def test_a_copy_of_the_live_database_upgrades_with_all_rows_kept(tmp_path):
    live_before = _sha(LIVE_DB)
    copy = tmp_path / "app.db"
    shutil.copy2(LIVE_DB, copy)
    probe = sqlite3.connect(str(copy))
    counts_before = row_counts(probe)
    probe.close()
    st = Store(tmp_path)                                   # on the copy only
    after = row_counts(st.db)
    assert {t: after[t] for t in counts_before} == counts_before   # every existing table keeps its rows
    assert after.get("media") == 0                          # the new table is present and empty
    assert schema_status(st.db)["up_to_date"] is True
    assert _sha(LIVE_DB) == live_before                    # the live file itself is untouched
