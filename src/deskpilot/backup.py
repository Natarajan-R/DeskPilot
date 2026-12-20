"""Backups, restore and full data export.

- ``create_backup`` makes a consistent online copy (safe while the dashboard runs),
  checks it, makes it owner-only and prunes old copies.
- ``last_backup_info`` reports the newest backup so the UI and the morning notification
  can warn when backups have stopped.
- ``restore_backup`` checks a backup, keeps a safety copy of the current database,
  then copies the backup over it with SQLite's backup API.
- ``export_all_json`` dumps every business table to one JSON document, so the data is
  never locked inside DeskPilot.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot import __version__
from deskpilot.db import (
    SCHEMA_VERSION,
    get_connection,
    init_db,
    resolve_db_path,
    secure_file,
    utc_now_iso,
)

DEFAULT_BACKUP_DIR = Path("backups")
BACKUP_GLOB = "deskpilot-*.db"
STALE_BACKUP_DAYS = 8  # the timer runs weekly; more than 8 days means it has stopped

# Tables exported by export_all_json, in a readable order. Search indexes and caches
# (documents, doc_chunks, query_cache, index_jobs) are rebuilt from your files, so
# they are listed by path only.
EXPORT_TABLES = (
    "leads",
    "campaigns",
    "touches",
    "drafts",
    "tasks",
    "snippets",
    "account_reports",
    "ask_conversations",
    "ask_messages",
    "watched_folders",
    "trash",
    "audit_log",
)


class BackupError(RuntimeError):
    pass


class BackupInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str
    count: int
    last_path: str | None = None
    last_at: datetime | None = None
    age_days: float | None = None

    @property
    def stale(self) -> bool:
        return self.age_days is None or self.age_days > STALE_BACKUP_DAYS

    def describe(self) -> str:
        if self.last_at is None:
            return "No backup found yet"
        local = self.last_at.astimezone()
        days = int(self.age_days or 0)
        ago = "today" if days == 0 else ("1 day ago" if days == 1 else f"{days} days ago")
        return f"Last backup {local:%Y-%m-%d %H:%M} ({ago})"


def backup_dir(out_dir: str | Path | None = None) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    env = os.getenv("DESKPILOT_BACKUP_DIR")
    return Path(env) if env else DEFAULT_BACKUP_DIR


def _secure_dir(path: Path) -> None:
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _integrity(conn: sqlite3.Connection) -> str:
    return str(conn.execute("PRAGMA integrity_check").fetchone()[0])


def create_backup(
    *,
    db_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    keep: int = 30,
    prefix: str = "deskpilot",
) -> Path:
    """Copy the live database to ``<out_dir>/<prefix>-<timestamp>.db``; return the path."""
    source_path = Path(resolve_db_path(db_path))
    if not source_path.exists():
        raise BackupError(f"database not found at {source_path}")
    target_dir = backup_dir(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _secure_dir(target_dir)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    target = target_dir / f"{prefix}-{stamp}.db"
    counter = 1
    while target.exists():
        target = target_dir / f"{prefix}-{stamp}-{counter}.db"
        counter += 1
    src = sqlite3.connect(source_path)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
        check = _integrity(dst)
    finally:
        dst.close()
        src.close()
    secure_file(target)
    if check != "ok":
        target.unlink(missing_ok=True)
        raise BackupError(f"backup integrity check failed: {check}")
    if prefix == "deskpilot" and keep > 0:
        existing = sorted(target_dir.glob(BACKUP_GLOB), key=lambda p: p.stat().st_mtime)
        for old in existing[:-keep]:
            old.unlink(missing_ok=True)
    return target


def last_backup_info(out_dir: str | Path | None = None, *, now: datetime | None = None) -> BackupInfo:
    directory = backup_dir(out_dir)
    files = sorted(directory.glob(BACKUP_GLOB), key=lambda p: p.stat().st_mtime) if directory.is_dir() else []
    if not files:
        return BackupInfo(directory=str(directory), count=0)
    newest = files[-1]
    last_at = datetime.fromtimestamp(newest.stat().st_mtime, tz=timezone.utc)
    current = now or datetime.now(timezone.utc)
    age = max(0.0, (current - last_at).total_seconds() / 86400)
    return BackupInfo(
        directory=str(directory),
        count=len(files),
        last_path=str(newest),
        last_at=last_at,
        age_days=round(age, 2),
    )


def check_backup_file(path: str | Path) -> int:
    """Validate a backup file and return its schema version. Raises BackupError if unusable."""
    file = Path(path)
    if not file.is_file():
        raise BackupError(f"backup file not found: {file}")
    try:
        conn = sqlite3.connect(f"file:{file}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise BackupError(f"cannot open {file}: {exc}") from exc
    try:
        check = _integrity(conn)
        if check != "ok":
            raise BackupError(f"integrity check failed for {file}: {check}")
        has_leads = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'leads'"
        ).fetchone()
        if not has_leads:
            raise BackupError(f"{file} is not a DeskPilot database (no leads table)")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        raise BackupError(f"{file} is not a valid SQLite database: {exc}") from exc
    finally:
        conn.close()
    if version > SCHEMA_VERSION:
        raise BackupError(
            f"{file} was made by a newer DeskPilot (schema {version}, this version supports {SCHEMA_VERSION})"
        )
    return version


def restore_backup(
    backup_file: str | Path,
    *,
    db_path: str | Path | None = None,
    safety_dir: str | Path | None = None,
) -> Path | None:
    """Replace the current database with ``backup_file``.

    Returns the path of the safety copy taken of the current database first (None if
    there was no current database). The restored database is upgraded to the current
    schema afterwards.
    """
    check_backup_file(backup_file)
    target = Path(resolve_db_path(db_path))
    safety: Path | None = None
    if target.exists():
        safety = create_backup(db_path=target, out_dir=safety_dir, keep=0, prefix="pre-restore")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(f"file:{Path(backup_file)}?mode=ro", uri=True)
    dst = sqlite3.connect(target, timeout=30)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    init_db(target)
    with get_connection(target) as conn:
        check = _integrity(conn)
    if check != "ok":
        raise BackupError(f"restored database failed its integrity check: {check}")
    return safety


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
        is not None
    )


def export_all_json(*, db_path: str | Path | None = None) -> dict[str, Any]:
    """Return every business record as plain JSON-ready data."""
    data: dict[str, Any] = {
        "format": "deskpilot-export",
        "format_version": 1,
        "app_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "exported_at": utc_now_iso(),
        "tables": {},
    }
    with get_connection(db_path) as conn:
        for table in EXPORT_TABLES:
            if not _table_exists(conn, table):
                continue
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()  # noqa: S608 - fixed names
            data["tables"][table] = [dict(row) for row in rows]
        data["indexed_documents"] = [
            dict(row)
            for row in conn.execute(
                "SELECT id, file_path, title, doc_type, page_count, indexed_at FROM documents ORDER BY id"
            ).fetchall()
        ]
    data["counts"] = {name: len(rows) for name, rows in data["tables"].items()}
    return data
