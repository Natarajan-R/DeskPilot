"""Desktop notification summarising what needs attention today (used by the morning timer)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from deskpilot.backup import STALE_BACKUP_DAYS, last_backup_info
from deskpilot.calendar_ics import load_calendar_events
from deskpilot.db import today_local
from deskpilot.tools.attention import attention_counts
from deskpilot.tools.crm import find_leads_by_emails

DEFAULT_DASHBOARD_URL = "http://127.0.0.1:8765/"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def build_notification(
    *,
    as_of: date | None = None,
    ics_paths: Iterable[str | Path] | None = None,
    db_path: str | Path | None = None,
) -> tuple[str, str]:
    """Return (title, body) for today's summary notification."""
    today = as_of or today_local()
    counts = attention_counts(today, db_path=db_path)
    events = load_calendar_events(today, ics_paths=ics_paths)
    lead_emails = find_leads_by_emails([a.email for e in events for a in e.attendees], db_path=db_path)
    with_leads = sum(1 for e in events if any(a.email.strip().lower() in lead_emails for a in e.attendees))

    parts: list[str] = []
    if counts.due_followups:
        parts.append(f"{_plural(counts.due_followups, 'follow-up')} due")
    if counts.pending_drafts:
        parts.append(f"{_plural(counts.pending_drafts, 'draft')} to review")
    if counts.approved_unsent:
        parts.append(f"{counts.approved_unsent} approved, not yet sent")
    if events:
        parts.append(_plural(len(events), "meeting") + (f" ({with_leads} with leads)" if with_leads else ""))
    if counts.overdue_tasks:
        parts.append(f"{_plural(counts.overdue_tasks, 'overdue task')}")
    try:
        backup = last_backup_info()
    except OSError:
        backup = None
    if backup is not None and backup.stale:
        parts.append(f"⚠ no backup in {STALE_BACKUP_DAYS}+ days")

    url = os.getenv("DESKPILOT_DASHBOARD_URL", DEFAULT_DASHBOARD_URL)
    title = "DeskPilot — Morning Brief"
    body = (" · ".join(parts) if parts else "Nothing due today. A good day for new outreach or a post.") + f"\n{url}"
    return title, body


def send_desktop_notification(title: str, body: str) -> bool:
    """Show a notification with notify-send (Linux) or osascript (macOS). Returns True if shown."""
    try:
        if shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", "--app-name=DeskPilot", "--icon=mail-unread", title, body],
                check=True,
                timeout=10,
                capture_output=True,
            )
            return True
        if sys.platform == "darwin" and shutil.which("osascript"):
            script = f"display notification {body!r} with title {title!r}".replace("'", '"')
            subprocess.run(["osascript", "-e", script], check=True, timeout=10, capture_output=True)
            return True
    except (subprocess.SubprocessError, OSError):
        return False
    return False
