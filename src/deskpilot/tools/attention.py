"""Small 'what needs me' counts for the navigation badges and desktop notifications."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, today_local
from deskpilot.models import DraftStatus, LeadStage, TaskStatus


class AttentionCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    due_followups: int = 0
    pending_drafts: int = 0
    approved_unsent: int = 0
    overdue_tasks: int = 0


def attention_counts(as_of: date | None = None, *, db_path: str | Path | None = None) -> AttentionCounts:
    """Counts of due follow-ups, drafts awaiting review/sending, and overdue tasks (one cheap query each)."""
    today = (as_of or today_local()).isoformat()
    with get_connection(db_path) as conn:
        due = conn.execute(
            "SELECT COUNT(*) FROM leads WHERE next_action_date IS NOT NULL AND next_action_date <= ? "
            "AND stage NOT IN (?, ?)",
            (today, LeadStage.CLOSED.value, LeadStage.LOST.value),
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM drafts WHERE status = ?", (DraftStatus.PENDING_APPROVAL.value,)
        ).fetchone()[0]
        approved = conn.execute(
            "SELECT COUNT(*) FROM drafts WHERE status = ?", (DraftStatus.APPROVED.value,)
        ).fetchone()[0]
        overdue = conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE due_date IS NOT NULL AND due_date < ? AND status != ?",
            (today, TaskStatus.DONE.value),
        ).fetchone()[0]
    return AttentionCounts(
        due_followups=int(due), pending_drafts=int(pending), approved_unsent=int(approved), overdue_tasks=int(overdue)
    )
