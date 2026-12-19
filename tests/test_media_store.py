"""Shared video store for new uploads (app/storage.py, app/dataset_context.py).

Uses temporary folders only. It does not import app.server, which opens app_data/app.db at import.
"""
import csv
import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app import dataset_context as dc
from app.storage import Store, StorageBusy, migrate


def _video(tag: bytes) -> bytes:
    return b"\x00\x00\x00\x18ftypmp42" + tag * 1000


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stage(st: Store, aid: str, data: bytes, name: str = "clip.mp4"):
    staged = st.tmp_dir / f"{aid}.part.mp4"
    staged.write_bytes(data)
    blob = st.commit_video(aid, name, {"speed": "balanced"}, staged, _sha(data), ".mp4", len(data))
    return _sha(data), blob


def _count(st: Store, table: str) -> int:
    return st.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_upload_is_stored_under_its_hash(tmp_path):
    st = Store(tmp_path)
    data = _video(b"a")
    sha, blob = _stage(st, "a00000000001", data)
    assert blob == st.media_dir / f"{sha}.mp4"
    assert blob.read_bytes() == data
    assert list(st.tmp_dir.iterdir()) == []            # staged copy was moved, not copied
    row = st.get("a00000000001")
    assert row["media_sha256"] == sha and row["status"] == "queued"
    assert st.blob_for("a00000000001") == blob


def test_identical_uploads_share_one_file_and_keep_their_names(tmp_path):
    st = Store(tmp_path)
    data = _video(b"b")
    sha1, b1 = _stage(st, "b00000000001", data, "first.mp4")
    sha2, b2 = _stage(st, "b00000000002", data, "second.mp4")
    assert sha1 == sha2 and b1 == b2
    assert len(list(st.media_dir.iterdir())) == 1
    assert _count(st, "media") == 1
    assert st.get("b00000000002")["filename"] == "second.mp4"


def test_concurrent_identical_uploads_store_one_file(tmp_path):
    st = Store(tmp_path)
    data = _video(b"c")

    def go(i):
        return _stage(st, f"c{i:011x}", data, f"copy{i}.mp4")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(go, range(8)))
    assert {r[1] for r in results} == {st.media_dir / f"{_sha(data)}.mp4"}
    assert len(list(st.media_dir.iterdir())) == 1
    assert _count(st, "media") == 1
    assert _count(st, "analyses") == 8
    assert list(st.tmp_dir.iterdir()) == []


def test_shared_file_is_kept_until_the_last_analysis_is_deleted(tmp_path):
    st = Store(tmp_path)
    data = _video(b"d")
    sha, blob = _stage(st, "d00000000001", data)
    _stage(st, "d00000000002", data)
    st.result_dir("d00000000001").mkdir(parents=True)
    st.result_dir("d00000000002").mkdir(parents=True)

    st.delete("d00000000001")
    assert blob.is_file()
    assert st.blob_for("d00000000002") == blob
    assert not st.result_dir("d00000000001").exists()
    assert st.get("d00000000001") is None

    st.delete("d00000000002")
    assert not blob.exists()
    assert _count(st, "media") == 0
    assert _count(st, "analyses") == 0


def test_busy_shared_file_keeps_the_record_and_can_be_retried(tmp_path, monkeypatch):
    st = Store(tmp_path)
    data = _video(b"e")
    _, blob = _stage(st, "e00000000001", data)
    st.result_dir("e00000000001").mkdir(parents=True)
    real_unlink = Path.unlink

    def busy(self, *args, **kwargs):
        if self == blob:
            raise PermissionError("file in use")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", busy)
    with pytest.raises(StorageBusy):
        st.delete("e00000000001")
    monkeypatch.setattr(Path, "unlink", real_unlink)

    assert st.get("e00000000001") is not None
    assert blob.is_file()
    assert _count(st, "media") == 1
    assert st.result_dir("e00000000001").exists()

    st.delete("e00000000001")
    assert not blob.exists()
    assert _count(st, "media") == 0


def test_failed_commit_leaves_no_row_and_no_file(tmp_path, monkeypatch):
    st = Store(tmp_path)
    data = _video(b"f")
    staged = st.tmp_dir / "f00000000001.part.mp4"
    staged.write_bytes(data)

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises(OSError):
        st.commit_video("f00000000001", "clip.mp4", {}, staged, _sha(data), ".mp4", len(data))
    monkeypatch.undo()
    assert st.get("f00000000001") is None
    assert _count(st, "media") == 0
    assert list(st.media_dir.iterdir()) == []


def test_legacy_analysis_is_unaffected_by_the_shared_store(tmp_path):
    st = Store(tmp_path)
    st.create("900000000001", "video", "old.mp4", {})
    folder = st.result_dir("900000000001")
    folder.mkdir(parents=True)
    (folder / "old.mp4").write_bytes(b"legacy copy")
    assert st.blob_for("900000000001") is None

    _, blob = _stage(st, "900000000002", _video(b"g"))
    st.delete("900000000001")
    assert not folder.exists()
    assert st.blob_for("900000000002") == blob and blob.is_file()


def test_existing_database_is_migrated_and_its_rows_are_kept(tmp_path):
    db_path = tmp_path / "app.db"
    old = sqlite3.connect(str(db_path))
    old.executescript("""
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
    """)
    old.commit()
    before = [tuple(r) for r in old.execute("SELECT * FROM analyses ORDER BY id")]
    old.close()

    st = Store(tmp_path)
    cols = [r[1] for r in st.db.execute("PRAGMA table_info(analyses)")]
    assert "media_sha256" in cols
    after = [tuple(r) for r in st.db.execute("SELECT * FROM analyses ORDER BY id")]
    assert after == [r + (None,) for r in before]         # legacy values unchanged, new column NULL
    assert st.blob_for("000000000001") is None
    assert migrate(st.db) == []                             # a repeated run changes nothing


def test_restart_removes_unfinished_staging_files_only(tmp_path):
    st = Store(tmp_path)
    sha, blob = _stage(st, "f10000000001", _video(b"h"))
    (st.tmp_dir / "interrupted.part.mp4").write_bytes(b"partial upload")

    again = Store(tmp_path)
    assert not (again.tmp_dir / "interrupted.part.mp4").exists()
    assert again.blob_for("f10000000001") == blob and blob.is_file()
    # the analysis was still queued when the server stopped, so the restart marks it failed (existing behaviour)
    assert again.get("f10000000001")["status"] == "failed"


def test_guns_category_uses_the_stored_hash_without_the_file(tmp_path):
    data = _video(b"i")
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "folder"])
        w.writerow([_sha(data), "guns"])
        w.writerow(["0" * 64, "fights"])
    result_dir = tmp_path / "results" / "123456789abc"
    result_dir.mkdir(parents=True)
    ctx = dc.for_analysis(result_dir, "clip.mp4", manifest, _sha(data))
    assert ctx["category"] == "guns" and ctx["sha256"] == _sha(data)
    assert dc.for_analysis(result_dir, "clip.mp4", tmp_path / "gone.csv")["category"] == "guns"   # cached
    other_dir = tmp_path / "results" / "other"
    other_dir.mkdir(parents=True)
    assert dc.for_analysis(other_dir, "clip.mp4", manifest, "1" * 64)["category"] is None
