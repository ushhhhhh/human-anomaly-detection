"""Inspect or upgrade the application database (app_data/app.db).

    python -m app.db_migrate --db app_data/app.db            # preview only (read-only, changes nothing)
    python -m app.db_migrate --db app_data/app.db --apply    # back up, verify the backup, then upgrade

The upgrade is additive: it creates missing tables and adds missing columns. It never drops a table,
never deletes or edits a row, and it refuses to finish if any table lost rows. Before it writes, it
copies the database to <data_dir>/backups/ with SQLite's backup API and checks the copy.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from app.storage import SCHEMA_VERSION, describe_status, row_counts, schema_status, upgrade_schema


def preview(db_path: Path) -> dict:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        st = schema_status(conn)
        counts = row_counts(conn)
    finally:
        conn.close()
    return {"status": st, "rows": counts}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Preview or upgrade the application database schema.")
    p.add_argument("--db", required=True, help="path to app.db")
    p.add_argument("--apply", action="store_true", help="upgrade (writes a verified backup first)")
    args = p.parse_args(argv)
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"No database at {db_path}. Nothing to do.")
        return 2

    info = preview(db_path)
    st = info["status"]
    print(f"Database: {db_path}")
    print(f"Schema version (PRAGMA user_version): {st['user_version']}; target version: {SCHEMA_VERSION}")
    print(f"Tables: {', '.join(st['tables']) or '(none)'}")
    print(f"Rows: {', '.join(f'{k}={v}' for k, v in sorted(info['rows'].items())) or '(none)'}")
    print(f"Status: {describe_status(st)}")

    if st["up_to_date"]:
        print("The schema is up to date. No change is needed.")
        return 0
    if not args.apply:
        print("Preview only: nothing was changed. Re-run with --apply to upgrade (a backup is written first).")
        return 0

    conn = sqlite3.connect(str(db_path))
    try:
        result = upgrade_schema(conn, db_path, db_path.parent / "backups")
    finally:
        conn.close()
    if result["backup"]:
        print(f"Backup written and verified: {result['backup']}")
    print(f"Added: {', '.join(result['added']) or 'tables only'}")
    print(f"Upgraded. Status now: {describe_status(result['status'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
