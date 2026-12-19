"""Recycle bin: deleted leads, drafts, and tasks can be restored for TRASH_RETENTION_DAYS."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, parse_timestamp, utc_now_iso, write_audit_log

TRASH_RETENTION_DAYS = 30
TRASH_KINDS = ("lead", "draft", "task")


class TrashItem(BaseModel):
    """One deleted record waiting in the recycle bin."""

    model_config = ConfigDict(extra="forbid")

    id: int
    kind: str
    label: str
    deleted_at: str


def row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def snapshot_to_trash(conn: sqlite3.Connection, kind: str, label: str, payload: dict[str, Any]) -> int:
    """Store a deleted record (and its dependants) inside the caller's delete transaction."""
    if kind not in TRASH_KINDS:
        raise ValueError(f"Unknown trash kind {kind!r}")
    _purge_expired(conn)
    cursor = conn.execute(
        "INSERT INTO trash (kind, label, payload_json, deleted_at) VALUES (?, ?, ?, ?)",
        (kind, label, json.dumps(payload, ensure_ascii=False, default=str), utc_now_iso()),
    )
    return int(cursor.lastrowid)


def _purge_expired(conn: sqlite3.Connection) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=TRASH_RETENTION_DAYS)
    for row in conn.execute("SELECT id, deleted_at FROM trash").fetchall():
        deleted = parse_timestamp(row["deleted_at"])
        if deleted is not None and deleted < cutoff:
            conn.execute("DELETE FROM trash WHERE id = ?", (row["id"],))


def list_trash(kind: str | None = None, *, db_path: str | Path | None = None) -> list[TrashItem]:
    """Recently deleted items, newest first (expired ones are purged)."""
    with get_connection(db_path) as conn:
        _purge_expired(conn)
        if kind is None:
            rows = conn.execute("SELECT * FROM trash ORDER BY id DESC").fetchall()
        else:
            rows = conn.execute("SELECT * FROM trash WHERE kind = ? ORDER BY id DESC", (kind,)).fetchall()
    return [TrashItem(id=r["id"], kind=r["kind"], label=r["label"], deleted_at=r["deleted_at"]) for r in rows]


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _reinsert(conn: sqlite3.Connection, table: str, record: dict[str, Any]) -> int:
    """Insert a snapshot row, keeping its original id when that id is still free."""
    cols = _columns(conn, table)
    data = {k: v for k, v in record.items() if k in cols}
    if "id" in data and conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (data["id"],)).fetchone():
        data.pop("id")
    names = ", ".join(data)
    marks = ", ".join("?" for _ in data)
    cursor = conn.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(data.values()))
    return int(cursor.lastrowid)


def restore_from_trash(trash_id: int, *, db_path: str | Path | None = None) -> tuple[str, int]:
    """Restore a deleted record. Returns (kind, restored_id).

    Raises LookupError if the item is gone, and DuplicateLeadError if a matching lead has been
    created since the delete (restore would create a duplicate).
    """
    from deskpilot.tools.crm import DuplicateLeadError, _store_match_keys, find_duplicate_lead, _row_to_lead

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM trash WHERE id = ?", (trash_id,)).fetchone()
        if row is None:
            raise LookupError(f"Deleted item {trash_id} not found (it may have expired)")
        kind = row["kind"]
        payload = json.loads(row["payload_json"])

        if kind == "lead":
            lead = payload["lead"]
            duplicate = find_duplicate_lead(
                conn,
                email=lead.get("email"),
                linkedin_url=lead.get("linkedin_url"),
                name=lead.get("name"),
                company=lead.get("company"),
            )
            if duplicate is not None:
                raise DuplicateLeadError(
                    f"Cannot restore: lead #{duplicate[0]} now has the same {duplicate[1]}.", duplicate[0]
                )
            if lead.get("campaign_id") and not conn.execute(
                "SELECT 1 FROM campaigns WHERE id = ?", (lead["campaign_id"],)
            ).fetchone():
                lead = {**lead, "campaign_id": None}  # the campaign was deleted meanwhile
            restored_id = _reinsert(conn, "leads", lead)
            _store_match_keys(conn, restored_id, _row_to_lead(conn.execute("SELECT * FROM leads WHERE id = ?", (restored_id,)).fetchone()))
            draft_ids: dict[int, int] = {}
            for draft in payload.get("drafts", []):
                draft = {**draft, "lead_id": restored_id}
                draft_ids[int(draft["id"])] = _reinsert(conn, "drafts", draft)
            for touch in payload.get("touches", []):
                old_draft = touch.get("draft_id")
                touch = {**touch, "lead_id": restored_id, "draft_id": draft_ids.get(old_draft) if old_draft else None}
                _reinsert(conn, "touches", touch)
            for report in payload.get("account_reports", []):
                _reinsert(conn, "account_reports", {**report, "lead_id": restored_id})
        elif kind == "draft":
            draft = dict(payload["draft"])
            if draft.get("lead_id") and not conn.execute(
                "SELECT 1 FROM leads WHERE id = ?", (draft["lead_id"],)
            ).fetchone():
                draft["lead_id"] = None
            restored_id = _reinsert(conn, "drafts", draft)
        else:
            restored_id = _reinsert(conn, "tasks", payload["task"])

        conn.execute("DELETE FROM trash WHERE id = ?", (trash_id,))
        write_audit_log(
            conn, "trash.restore", {"trash_id": trash_id, "kind": kind, "restored_id": restored_id, "label": row["label"]}
        )
    return kind, restored_id
