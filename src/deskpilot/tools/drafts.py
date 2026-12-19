"""Deterministic CRUD tools for outreach and content drafts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import Draft, DraftStatus, DraftType, TouchChannel, TouchDirection

# Human-in-the-loop lifecycle: Pending -> Approved/Rejected, Approved -> Sent/Rejected,
# Rejected -> Pending (restore). Sent is terminal.
ALLOWED_TRANSITIONS: dict[DraftStatus, frozenset[DraftStatus]] = {
    DraftStatus.PENDING_APPROVAL: frozenset({DraftStatus.APPROVED, DraftStatus.REJECTED}),
    DraftStatus.APPROVED: frozenset({DraftStatus.SENT, DraftStatus.REJECTED, DraftStatus.PENDING_APPROVAL}),
    DraftStatus.REJECTED: frozenset({DraftStatus.PENDING_APPROVAL}),
    DraftStatus.SENT: frozenset(),
}

_DEFAULT_CHANNEL_BY_TYPE: dict[DraftType, TouchChannel] = {
    DraftType.LINKEDIN_DM: TouchChannel.LINKEDIN,
    DraftType.LINKEDIN_POST: TouchChannel.LINKEDIN,
    DraftType.EMAIL: TouchChannel.EMAIL,
    DraftType.CALL_SCRIPT: TouchChannel.CALL,
}


class InvalidDraftTransitionError(ValueError):
    """Raised when a draft status change violates the approval lifecycle."""


def default_channel_for(draft_type: DraftType, lead_email: str | None, lead_linkedin: str | None) -> TouchChannel:
    """Best-guess channel for a sent draft (follow-ups use LinkedIn if known, else email)."""
    if draft_type in _DEFAULT_CHANNEL_BY_TYPE:
        return _DEFAULT_CHANNEL_BY_TYPE[draft_type]
    if lead_linkedin:
        return TouchChannel.LINKEDIN
    if lead_email:
        return TouchChannel.EMAIL
    return TouchChannel.LINKEDIN


def _row_to_draft(row: sqlite3.Row) -> Draft:
    return Draft(
        id=row["id"],
        lead_id=row["lead_id"],
        draft_type=DraftType(row["draft_type"]),
        subject=row["subject"],
        body=row["body"],
        citations_json=row["citations_json"],
        status=DraftStatus(row["status"]),
        created_at=row["created_at"],
    )


def create_draft(draft: Draft, db_path: str | Path | None = None) -> Draft:
    """Persist a validated draft and record an audit entry."""
    validated = Draft.model_validate(draft.model_dump())
    created_at = validated.created_at or utc_now_iso()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO drafts (
                lead_id, draft_type, subject, body, citations_json, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.lead_id,
                validated.draft_type.value,
                validated.subject,
                validated.body,
                validated.citations_json,
                validated.status.value,
                created_at,
            ),
        )
        draft_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "draft.create",
            {
                "draft_id": draft_id,
                "lead_id": validated.lead_id,
                "draft_type": validated.draft_type.value,
                "status": validated.status.value,
            },
        )
        row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    return _row_to_draft(row)


def list_drafts(
    status: DraftStatus | str | None = None,
    *,
    db_path: str | Path | None = None,
) -> list[Draft]:
    """List drafts, optionally filtered by approval lifecycle status."""
    query = "SELECT * FROM drafts"
    params: list[str] = []
    if status is not None:
        query += " WHERE status = ?"
        params.append(DraftStatus(status).value)
    query += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_draft(row) for row in rows]


def list_pending_drafts(db_path: str | Path | None = None) -> list[Draft]:
    """List drafts currently awaiting human approval."""
    return list_drafts(status=DraftStatus.PENDING_APPROVAL, db_path=db_path)


def find_pending_draft(
    lead_id: int | None,
    *,
    draft_type: DraftType | str | None = None,
    db_path: str | Path | None = None,
) -> Draft | None:
    """Return the newest Pending Approval/Approved (unsent) draft for a lead, if any."""
    sql = "SELECT * FROM drafts WHERE status IN (?, ?)"
    params: list[object] = [DraftStatus.PENDING_APPROVAL.value, DraftStatus.APPROVED.value]
    if lead_id is None:
        sql += " AND lead_id IS NULL"
    else:
        sql += " AND lead_id = ?"
        params.append(lead_id)
    if draft_type is not None:
        sql += " AND draft_type = ?"
        params.append(DraftType(draft_type).value)
    sql += " ORDER BY id DESC LIMIT 1"
    with get_connection(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
    return _row_to_draft(row) if row is not None else None


def update_draft_body(
    draft_id: int,
    body: str,
    *,
    subject: str | None = None,
    db_path: str | Path | None = None,
) -> Draft:
    """Edit an unsent draft's body/subject before approval. Sent drafts are immutable."""
    validated_body = Draft(draft_type=DraftType.EMAIL, body=body).body
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Draft {draft_id} not found")
        if existing["status"] == DraftStatus.SENT.value:
            raise InvalidDraftTransitionError("Sent drafts cannot be edited.")
        new_subject = (subject.strip() or None) if subject is not None else existing["subject"]
        conn.execute(
            "UPDATE drafts SET body = ?, subject = ? WHERE id = ?",
            (validated_body, new_subject, draft_id),
        )
        write_audit_log(
            conn,
            "draft.edit",
            {"draft_id": draft_id, "previous_length": len(existing["body"]), "new_length": len(validated_body)},
        )
        row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    return _row_to_draft(row)


def update_draft_status(
    draft_id: int,
    status: DraftStatus | str,
    *,
    channel: TouchChannel | str | None = None,
    db_path: str | Path | None = None,
) -> Draft:
    """Move a draft through the approval lifecycle and record an audit entry.

    Raises InvalidDraftTransitionError for disallowed transitions (e.g. re-approving a Sent
    draft). Marking a lead-linked draft as Sent also logs an outbound touch on that lead in the
    same transaction, which updates last_contact_at and schedules the next follow-up.
    """
    from deskpilot.tools.crm import _record_touch  # local import avoids a circular import

    new_status = DraftStatus(status)

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Draft {draft_id} not found")

        previous_status = existing["status"]
        current = DraftStatus(previous_status)
        if new_status not in ALLOWED_TRANSITIONS[current]:
            raise InvalidDraftTransitionError(
                f"Draft {draft_id} cannot move from '{current.value}' to '{new_status.value}'."
            )
        conn.execute(
            "UPDATE drafts SET status = ? WHERE id = ?",
            (new_status.value, draft_id),
        )
        write_audit_log(
            conn,
            "draft.update_status",
            {
                "draft_id": draft_id,
                "from_status": previous_status,
                "to_status": new_status.value,
            },
        )
        if new_status == DraftStatus.SENT and existing["lead_id"] is not None:
            lead = conn.execute(
                "SELECT email, linkedin_url FROM leads WHERE id = ?", (existing["lead_id"],)
            ).fetchone()
            if lead is not None:
                resolved_channel = (
                    TouchChannel(channel)
                    if channel
                    else default_channel_for(
                        DraftType(existing["draft_type"]), lead["email"], lead["linkedin_url"]
                    )
                )
                summary = existing["subject"] or existing["body"][:120]
                _record_touch(
                    conn,
                    int(existing["lead_id"]),
                    direction=TouchDirection.OUTBOUND,
                    channel=resolved_channel,
                    summary=f"Sent draft #{draft_id}: {summary}",
                    draft_id=draft_id,
                )
        row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    return _row_to_draft(row)


def delete_draft(draft_id: int, *, db_path: str | Path | None = None) -> None:
    """Delete a draft and record draft.delete in audit_log. Raises ValueError if missing."""
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        if existing is None:
            raise ValueError(f"Draft {draft_id} not found")

        from deskpilot.tools.trash import snapshot_to_trash  # local import avoids a cycle

        label = f"Draft #{draft_id} ({existing['draft_type']})" + (f": {existing['subject']}" if existing["subject"] else "")
        snapshot_to_trash(conn, "draft", label, {"draft": dict(existing)})
        conn.execute("UPDATE touches SET draft_id = NULL WHERE draft_id = ?", (draft_id,))
        conn.execute("DELETE FROM drafts WHERE id = ?", (draft_id,))
        write_audit_log(
            conn,
            "draft.delete",
            {
                "draft_id": draft_id,
                "lead_id": existing["lead_id"],
                "subject": existing["subject"],
            },
        )

