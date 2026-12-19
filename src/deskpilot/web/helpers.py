"""Shared formatting, parsing, sorting, and config helpers for the DeskPilot web UI."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

from pydantic import ValidationError

from deskpilot.db import local_tz, parse_timestamp
from deskpilot.models import LeadStage
from deskpilot.tools import UNSET

DEFAULT_ALLOWED_HOSTS = ["127.0.0.1", "localhost", "::1", "[::1]"]
MAX_IMPORT_BYTES = 5 * 1024 * 1024
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
MAX_FLASHES = 50
CRM_PAGE_SIZE = 100
TREND_WEEKS = 8

# CRM table sort keys: value -> (label, key function). Missing values always sort last.
SORTS: dict[str, tuple[str, Any]] = {
    "next_action": ("Next action", lambda lead: lead.next_action_date),
    "name": ("Name", lambda lead: lead.name.lower()),
    "company": ("Company", lambda lead: (lead.company or "").lower() or None),
    "stage": ("Stage", lambda lead: list(LeadStage).index(lead.stage)),
    "value": ("Value", lambda lead: lead.deal_value),
    "last_contact": ("Last contact", lambda lead: lead.last_contact_at),
    "created": ("Added", lambda lead: lead.created_at),
    "score": ("Priority score", None),  # needs qualifications; sorted in _crm_context
}
DEFAULT_DIR = {"value": "desc", "last_contact": "desc", "created": "desc", "score": "desc"}

_FIELD_LABELS = {
    "next_action_date": "Next action date",
    "expected_close_date": "Expected close date",
    "deal_value": "Deal value",
    "linkedin_url": "LinkedIn URL",
    "pain_point": "Pain point",
    "due_date": "Due date",
}


def sort_leads(leads: list[Any], sort: str, direction: str) -> list[Any]:
    """Sort leads by a known key; empty values go last in either direction."""
    if sort not in SORTS or SORTS[sort][1] is None:
        return leads
    key = SORTS[sort][1]
    present = [lead for lead in leads if key(lead) not in (None, "")]
    missing = [lead for lead in leads if key(lead) in (None, "")]
    present.sort(key=key, reverse=(direction == "desc"))
    return present + missing


def resolve_allowed_hosts(extra: Iterable[str] | None = None) -> list[str]:
    """Allowed Host headers: DESKPILOT_ALLOWED_HOSTS (comma list) or localhost names, plus extras."""
    raw = os.getenv("DESKPILOT_ALLOWED_HOSTS", "").strip()
    hosts = [h.strip() for h in raw.split(",") if h.strip()] if raw else list(DEFAULT_ALLOWED_HOSTS)
    for host in extra or []:
        if host and host not in ("0.0.0.0", "::") and host not in hosts:
            hosts.append(host)
    return hosts


def env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def parse_citations(citations_json: str | None) -> list[dict[str, Any]]:
    if not citations_json:
        return []
    try:
        parsed = json.loads(citations_json)
    except json.JSONDecodeError:
        return [{"title": citations_json, "file_path": "", "page_number": None}]
    if not isinstance(parsed, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in parsed:
        if isinstance(entry, dict):
            items.append(entry)
        else:
            items.append({"title": str(entry), "file_path": "", "page_number": None})
    return items


def clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def form_value(value: str | None) -> Any:
    """Form semantics for edits: field absent -> UNSET (keep), blank -> None (clear)."""
    if value is None:
        return UNSET
    stripped = value.strip()
    return stripped or None


def parse_money(value: str | None) -> Any:
    """Parse a money field: absent -> UNSET, blank -> None, else a non-negative float (0 allowed)."""
    parsed = form_value(value)
    if parsed is UNSET or parsed is None:
        return parsed
    try:
        number = float(str(parsed).replace(",", "").replace("₹", "").replace("$", "").strip())
    except ValueError as exc:
        raise ValueError(f"Deal value must be a number, got {parsed!r}") from exc
    if number < 0:
        raise ValueError("Deal value must be zero or positive")
    return number


def friendly_error(exc: Exception) -> str:
    """Turn validation/lookup errors into short human-readable messages."""
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors():
            field = ".".join(str(p) for p in err.get("loc", ()) if p != "__root__")
            label = _FIELD_LABELS.get(field, field.replace("_", " ").capitalize() or "Value")
            message = str(err.get("msg", "is invalid")).removeprefix("Value error, ")
            parts.append(f"{label}: {message}")
        return "; ".join(parts) or "Invalid input."
    return str(exc).strip("'\"") or exc.__class__.__name__


def display_ts(value: str | None) -> str:
    """Render a stored timestamp as local 'YYYY-MM-DD HH:MM'."""
    if not value:
        return "—"
    if len(value) == 10:
        return value
    dt = parse_timestamp(value)
    if dt is None:
        return value
    return dt.astimezone(local_tz()).strftime("%Y-%m-%d %H:%M")


def plain_number(value: float | None) -> str:
    """Number for an <input>: '' for None, no trailing '.0' for whole numbers."""
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else str(value)


def money(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:,.0f}"

