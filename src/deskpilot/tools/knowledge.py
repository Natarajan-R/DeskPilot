"""Watched knowledge-base folder management and background indexing jobs."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.indexer import IndexSummary, index_folders
from deskpilot.models import DocumentType

logger = logging.getLogger(__name__)

_JOB_LOCK = threading.Lock()
# Only one indexing job runs at a time across the whole app; others wait their turn
# in 'queued' so PDF parsing never competes for CPU, memory or the database writer.
_RUN_LOCK = threading.Lock()


class IndexJob(BaseModel):
    """A background indexing run for a watched folder."""

    model_config = ConfigDict(extra="forbid")

    id: int
    folder_id: int
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None


class WatchedFolder(BaseModel):
    """A registered local folder tracked by DeskPilot's Knowledge Base."""

    model_config = ConfigDict(extra="forbid")

    id: int
    path: str
    label: str | None = None
    added_at: str
    last_indexed_at: str | None = None
    document_count: int = 0
    chunk_count: int = 0
    latest_job: IndexJob | None = None


def _like_prefix(folder_path: str) -> str:
    prefix = str(Path(folder_path)).rstrip(os.sep) + os.sep
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _count_docs_and_chunks(conn: sqlite3.Connection, folder_path: str) -> tuple[int, int]:
    """Count indexed documents/chunks under a folder with one indexed SQL query (no disk I/O)."""
    root = str(Path(folder_path))
    row = conn.execute(
        """
        SELECT COUNT(DISTINCT d.id) AS docs, COUNT(c.id) AS chunks
        FROM documents d
        LEFT JOIN doc_chunks c ON c.document_id = d.id
        WHERE d.file_path = ? OR d.file_path LIKE ? ESCAPE '\\'
        """,
        (root, _like_prefix(root)),
    ).fetchone()
    return int(row["docs"] or 0), int(row["chunks"] or 0)


def _row_to_job(row: sqlite3.Row | None) -> IndexJob | None:
    if row is None:
        return None
    summary = None
    if row["summary_json"]:
        try:
            summary = json.loads(row["summary_json"])
        except json.JSONDecodeError:
            summary = None
    return IndexJob(
        id=int(row["id"]),
        folder_id=int(row["folder_id"]),
        status=row["status"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        summary=summary,
        error=row["error"],
    )


def _row_to_folder(conn: sqlite3.Connection, row: sqlite3.Row) -> WatchedFolder:
    doc_count, chunk_count = _count_docs_and_chunks(conn, row["path"])
    job_row = conn.execute(
        "SELECT * FROM index_jobs WHERE folder_id = ? ORDER BY id DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    return WatchedFolder(
        id=int(row["id"]),
        path=row["path"],
        label=row["label"],
        added_at=row["added_at"],
        last_indexed_at=row["last_indexed_at"],
        document_count=doc_count,
        chunk_count=chunk_count,
        latest_job=_row_to_job(job_row),
    )


def add_watched_folder(
    path: str | Path,
    label: str | None = None,
    *,
    db_path: str | Path | None = None,
) -> WatchedFolder:
    """Validate, register a local folder in watched_folders, and log folder.add."""
    raw = str(path).strip()
    if not raw:
        raise ValueError("Folder path must not be empty")

    target = Path(raw).expanduser().resolve()
    if not target.exists():
        raise ValueError(f"Folder does not exist: {target}")
    if not target.is_dir():
        raise ValueError(f"Path is not a directory: {target}")
    if target == Path(target.anchor) or target == Path.home().resolve():
        raise ValueError(
            f"Refusing to index {target}: choose a specific folder (e.g. ~/Books), "
            "not the filesystem root or your whole home directory."
        )

    clean_label = label.strip() if label and label.strip() else None
    path_str = str(target)

    with get_connection(db_path) as conn:
        duplicate = conn.execute(
            "SELECT id FROM watched_folders WHERE path = ?",
            (path_str,),
        ).fetchone()
        if duplicate is not None:
            raise ValueError(f"Folder is already watched: {path_str}")

        cursor = conn.execute(
            """
            INSERT INTO watched_folders (path, label, added_at)
            VALUES (?, ?, ?)
            """,
            (path_str, clean_label, utc_now_iso()),
        )
        folder_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "folder.add",
            {
                "folder_id": folder_id,
                "path": path_str,
                "label": clean_label,
            },
        )
        row = conn.execute(
            "SELECT * FROM watched_folders WHERE id = ?",
            (folder_id,),
        ).fetchone()
        return _row_to_folder(conn, row)


class FolderBusyError(RuntimeError):
    """Raised when a watched folder cannot be removed while an indexing job is active."""


def remove_watched_folder(
    folder_id: int,
    *,
    db_path: str | Path | None = None,
) -> None:
    """Remove a folder record from watched_folders and log folder.delete.

    Refuses with FolderBusyError if an indexing job for this folder is currently
    queued or running so background threads cannot write orphaned chunks.
    Previously indexed rows in documents/doc_chunks are preserved so portable-drive
    content remains searchable offline.
    """
    with _JOB_LOCK:
        with get_connection(db_path) as conn:
            existing = conn.execute(
                "SELECT id, path, label FROM watched_folders WHERE id = ?",
                (folder_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Watched folder {folder_id} not found")

            active = conn.execute(
                "SELECT id, status FROM index_jobs "
                "WHERE folder_id = ? AND status IN ('queued', 'running') LIMIT 1",
                (folder_id,),
            ).fetchone()
            if active is not None:
                raise FolderBusyError(
                    f"Cannot remove watched folder {folder_id} while indexing job #{active['id']} is {active['status']}. "
                    "Wait for it to finish and try again."
                )

            conn.execute("DELETE FROM index_jobs WHERE folder_id = ?", (folder_id,))
            conn.execute("DELETE FROM watched_folders WHERE id = ?", (folder_id,))
            write_audit_log(
                conn,
                "folder.delete",
                {
                    "folder_id": folder_id,
                    "path": existing["path"],
                    "label": existing["label"],
                },
            )


def list_watched_folders(*, db_path: str | Path | None = None) -> list[WatchedFolder]:
    """List watched folders with indexed document/chunk counts and their latest job."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM watched_folders ORDER BY id ASC").fetchall()
        return [_row_to_folder(conn, row) for row in rows]


def index_watched_folder(
    folder_id: int,
    *,
    doc_type: DocumentType | str | None = None,
    db_path: str | Path | None = None,
) -> IndexSummary:
    """Incrementally index a watched folder (synchronously) and update last_indexed_at."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, path FROM watched_folders WHERE id = ?",
            (folder_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Watched folder {folder_id} not found")

    summary = index_folders([row["path"]], doc_type=doc_type, db_path=db_path)

    if not summary.missing_folders:
        with get_connection(db_path) as conn:
            conn.execute(
                "UPDATE watched_folders SET last_indexed_at = ? WHERE id = ?",
                (utc_now_iso(), folder_id),
            )
    return summary


# --- Background jobs ------------------------------------------------------------------------


def get_job(job_id: int, *, db_path: str | Path | None = None) -> IndexJob | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM index_jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row)


def recover_interrupted_jobs(*, db_path: str | Path | None = None) -> int:
    """Mark jobs left queued/running by a previous process (crash/restart) as failed."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE index_jobs
            SET status = 'failed', error = 'Interrupted (app restarted)', finished_at = ?
            WHERE status IN ('queued', 'running')
            """,
            (utc_now_iso(),),
        )
        return int(cursor.rowcount)


def _run_job(job_id: int, folder_id: int, db_path: str | Path | None) -> None:
    with _RUN_LOCK:
        _run_job_locked(job_id, folder_id, db_path)


def _run_job_locked(job_id: int, folder_id: int, db_path: str | Path | None) -> None:
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE index_jobs SET status = 'running', started_at = ? WHERE id = ?",
            (utc_now_iso(), job_id),
        )
        if cursor.rowcount == 0:
            return
    try:
        summary = index_watched_folder(folder_id, db_path=db_path)
    except ValueError:
        # Folder was removed before indexing began; nothing to record.
        return
    except Exception as exc:  # recorded for the UI; never crash the server thread
        logger.exception("Index job %s failed", job_id)
        with get_connection(db_path) as conn:
            conn.execute(
                "UPDATE index_jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
                (str(exc) or exc.__class__.__name__, utc_now_iso(), job_id),
            )
        return
    status = "failed" if summary.missing_folders else "done"
    error = f"Folder unavailable (existing chunks kept): {summary.missing_folders[0]}" if summary.missing_folders else None
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE index_jobs SET status = ?, summary_json = ?, error = ?, finished_at = ? WHERE id = ?",
            (status, summary.model_dump_json(), error, utc_now_iso(), job_id),
        )


def start_index_job(
    folder_id: int,
    *,
    db_path: str | Path | None = None,
    background: bool = True,
) -> IndexJob:
    """Queue an indexing job for a folder and run it on a background thread.

    If a job for the folder is already queued/running, that job is returned instead of
    starting a second one. With background=False the job runs inline (useful for tests/CLI).
    """
    with _JOB_LOCK:
        with get_connection(db_path) as conn:
            folder = conn.execute(
                "SELECT id FROM watched_folders WHERE id = ?", (folder_id,)
            ).fetchone()
            if folder is None:
                raise ValueError(f"Watched folder {folder_id} not found")
            active = conn.execute(
                "SELECT * FROM index_jobs WHERE folder_id = ? AND status IN ('queued', 'running') "
                "ORDER BY id DESC LIMIT 1",
                (folder_id,),
            ).fetchone()
            if active is not None:
                return _row_to_job(active)  # type: ignore[return-value]
            cursor = conn.execute(
                "INSERT INTO index_jobs (folder_id, status, created_at) VALUES (?, 'queued', ?)",
                (folder_id, utc_now_iso()),
            )
            job_id = int(cursor.lastrowid)

    if background:
        thread = threading.Thread(
            target=_run_job, args=(job_id, folder_id, db_path), name=f"index-job-{job_id}", daemon=True
        )
        thread.start()
    else:
        _run_job(job_id, folder_id, db_path)
    job = get_job(job_id, db_path=db_path)
    assert job is not None
    return job


def has_active_jobs(*, db_path: str | Path | None = None) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM index_jobs WHERE status IN ('queued', 'running') LIMIT 1"
        ).fetchone()
    return row is not None
