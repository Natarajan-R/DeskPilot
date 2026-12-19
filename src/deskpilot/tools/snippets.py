"""Reusable message snippets (intros, proof lines, calls to action)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import Snippet


def _row_to_snippet(row: sqlite3.Row) -> Snippet:
    return Snippet(id=row["id"], title=row["title"], body=row["body"], created_at=row["created_at"])


def add_snippet(title: str, body: str, *, db_path: str | Path | None = None) -> Snippet:
    snippet = Snippet(title=title, body=body)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO snippets (title, body, created_at) VALUES (?, ?, ?)",
            (snippet.title, snippet.body, utc_now_iso()),
        )
        snippet_id = int(cursor.lastrowid)
        write_audit_log(conn, "snippet.add", {"snippet_id": snippet_id, "title": snippet.title})
        row = conn.execute("SELECT * FROM snippets WHERE id = ?", (snippet_id,)).fetchone()
    return _row_to_snippet(row)


def list_snippets(*, db_path: str | Path | None = None) -> list[Snippet]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM snippets ORDER BY title COLLATE NOCASE, id").fetchall()
    return [_row_to_snippet(row) for row in rows]


def get_snippet(snippet_id: int, *, db_path: str | Path | None = None) -> Snippet | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM snippets WHERE id = ?", (snippet_id,)).fetchone()
    return _row_to_snippet(row) if row is not None else None


def update_snippet(snippet_id: int, title: str, body: str, *, db_path: str | Path | None = None) -> Snippet:
    validated = Snippet(title=title, body=body)
    with get_connection(db_path) as conn:
        if conn.execute("SELECT 1 FROM snippets WHERE id = ?", (snippet_id,)).fetchone() is None:
            raise LookupError(f"Snippet {snippet_id} not found")
        conn.execute(
            "UPDATE snippets SET title = ?, body = ? WHERE id = ?", (validated.title, validated.body, snippet_id)
        )
        write_audit_log(conn, "snippet.update", {"snippet_id": snippet_id, "title": validated.title})
        row = conn.execute("SELECT * FROM snippets WHERE id = ?", (snippet_id,)).fetchone()
    return _row_to_snippet(row)


def delete_snippet(snippet_id: int, *, db_path: str | Path | None = None) -> None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT title FROM snippets WHERE id = ?", (snippet_id,)).fetchone()
        if row is None:
            raise LookupError(f"Snippet {snippet_id} not found")
        conn.execute("DELETE FROM snippets WHERE id = ?", (snippet_id,))
        write_audit_log(conn, "snippet.delete", {"snippet_id": snippet_id, "title": row["title"]})
