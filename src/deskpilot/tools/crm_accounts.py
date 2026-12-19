"""Account grouping, duplicate lookup, and transactional lead merging helpers."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from deskpilot.db import get_connection, parse_timestamp, to_local_date, write_audit_log
from deskpilot.models import ACTIVE_STAGES, Lead, LeadStage

_STAGE_RANK = {
    LeadStage.LOST: -1,
    LeadStage.CONNECTED: 0,
    LeadStage.REPLIED: 1,
    LeadStage.DISCOVERY: 2,
    LeadStage.PROPOSAL: 3,
    LeadStage.CLOSED: 4,
}

_MERGE_FILL_FIELDS = (
    "company", "role", "email", "linkedin_url", "source", "pain_point", "deal_value",
    "expected_close_date", "offer", "next_step", "fit_company", "fit_problem", "fit_authority",
    "fit_opportunity", "campaign_id",
)


def group_leads_by_company(leads: list[Lead]) -> list[dict[str, Any]]:
    """Group leads into account rows by normalized company name, with open pipeline totals."""
    from deskpilot.tools.crm import _norm_text

    groups: dict[str, dict[str, Any]] = {}
    for lead in leads:
        key = _norm_text(lead.company) or ""
        group = groups.setdefault(
            key,
            {
                "company": (lead.company or "").strip() or "(No company)",
                "leads": [],
                "open_count": 0,
                "open_value": 0.0,
                "won_value": 0.0,
                "stages": {},
                "last_contact_at": None,
            },
        )
        group["leads"].append(lead)
        group["stages"][lead.stage.value] = group["stages"].get(lead.stage.value, 0) + 1
        if lead.stage.value in ACTIVE_STAGES:
            group["open_count"] += 1
            group["open_value"] += lead.deal_value or 0.0
        elif lead.stage == LeadStage.CLOSED:
            group["won_value"] += lead.deal_value or 0.0
        lead_dt = parse_timestamp(lead.last_contact_at)
        group_dt = parse_timestamp(group["last_contact_at"])
        if lead_dt is not None and (group_dt is None or lead_dt > group_dt):
            group["last_contact_at"] = lead.last_contact_at
    ordered = sorted(
        groups.values(),
        key=lambda g: (g["company"] == "(No company)", -g["open_value"], g["company"].lower()),
    )
    return ordered


def lead_last_contact_date(lead: Lead) -> date | None:
    """Local calendar date of the last contact (falls back to created_at)."""
    return to_local_date(lead.last_contact_at) or to_local_date(lead.created_at)


def find_leads_by_emails(emails: list[str], *, db_path: str | Path | None = None) -> dict[str, Lead]:
    """Map lower-cased email -> lead for the given addresses (indexed lookup)."""
    from deskpilot.tools.crm import _row_to_lead

    keys = sorted({e.strip().lower() for e in emails if e and e.strip()})
    if not keys:
        return {}
    found: dict[str, Lead] = {}
    with get_connection(db_path) as conn:
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            marks = ", ".join("?" for _ in chunk)
            for row in conn.execute(f"SELECT * FROM leads WHERE email_key IN ({marks})", chunk).fetchall():
                found[row["email_key"]] = _row_to_lead(row)
    return found


def find_similar_leads(lead_id: int, *, limit: int = 10, db_path: str | Path | None = None) -> list[Lead]:
    """Leads that may be the same person: same company, same name, or same email domain/name."""
    from deskpilot.tools.crm import _norm_text, _row_to_lead

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        if row is None:
            return []
        lead = _row_to_lead(row)
        name_key = _norm_text(lead.name)
        company_key = _norm_text(lead.company)
        first = name_key.split(" ")[0] if name_key else ""
        candidates: list[Lead] = []
        for other_row in conn.execute("SELECT * FROM leads WHERE id != ?", (lead_id,)).fetchall():
            other = _row_to_lead(other_row)
            other_name = _norm_text(other.name)
            same_name = bool(name_key) and other_name == name_key
            same_company_person = (
                bool(company_key)
                and _norm_text(other.company) == company_key
                and bool(first)
                and other_name.split(" ")[0] == first
            )
            same_email_user = (
                bool(lead.email and other.email)
                and lead.email.split("@")[0].lower() == other.email.split("@")[0].lower()
            )
            if same_name or same_company_person or same_email_user:
                candidates.append(other)
            if len(candidates) >= limit:
                break
    return candidates


def merge_leads(keep_id: int, merge_id: int, *, db_path: str | Path | None = None) -> Lead:
    """Merge lead `merge_id` into `keep_id` and delete it, in one transaction.

    - Empty fields on the kept lead are filled from the merged one; notes are combined.
    - Touches, drafts, and account reports move to the kept lead; last contact is the latest.
    - The next follow-up is the earlier of the two scheduled dates.
    - The stage becomes the more advanced one (Lost never overrides an active stage).
    The merged lead is snapshotted to the recycle bin first, so a merge can be inspected later.
    """
    from deskpilot.tools.crm import (
        _LEAD_DATA_COLUMNS,
        _lead_db_values,
        _log_stage_change,
        _normalise_lost_reason,
        _row_to_lead,
        _store_match_keys,
    )
    from deskpilot.tools.trash import snapshot_to_trash

    if keep_id == merge_id:
        raise ValueError("Choose two different leads to merge.")
    with get_connection(db_path) as conn:
        keep_row = conn.execute("SELECT * FROM leads WHERE id = ?", (keep_id,)).fetchone()
        other_row = conn.execute("SELECT * FROM leads WHERE id = ?", (merge_id,)).fetchone()
        if keep_row is None or other_row is None:
            raise LookupError(f"Lead {keep_id if keep_row is None else merge_id} not found")
        keep, other = _row_to_lead(keep_row), _row_to_lead(other_row)

        data = keep.model_dump()
        filled: list[str] = []
        for field in _MERGE_FILL_FIELDS:
            if data.get(field) in (None, "") and getattr(other, field) not in (None, ""):
                data[field] = getattr(other, field)
                filled.append(field)
        if other.notes and other.notes.strip() and other.notes.strip() not in (keep.notes or ""):
            data["notes"] = (
                (keep.notes or "").rstrip() + f"\n\n[Merged from #{merge_id}] " + other.notes.strip()
            ).strip()
        last_keep, last_other = parse_timestamp(keep.last_contact_at), parse_timestamp(other.last_contact_at)
        if last_other is not None and (last_keep is None or last_other > last_keep):
            data["last_contact_at"] = other.last_contact_at
        dates = [d for d in (keep.next_action_date, other.next_action_date) if d]
        data["next_action_date"] = min(dates) if dates else None
        if _STAGE_RANK[other.stage] > _STAGE_RANK[keep.stage]:
            data["stage"] = other.stage
        created = [c for c in (keep.created_at, other.created_at) if c]
        data["created_at"] = min(created) if created else keep.created_at
        merged = _normalise_lost_reason(Lead.model_validate(data))

        snapshot_to_trash(
            conn,
            "lead",
            f"{other.name} (merged into #{keep_id})",
            {"lead": dict(other_row), "touches": [], "drafts": []},
        )
        conn.execute("UPDATE touches SET lead_id = ? WHERE lead_id = ?", (keep_id, merge_id))
        conn.execute("UPDATE drafts SET lead_id = ? WHERE lead_id = ?", (keep_id, merge_id))
        conn.execute("UPDATE account_reports SET lead_id = ? WHERE lead_id = ?", (keep_id, merge_id))
        conn.execute("DELETE FROM leads WHERE id = ?", (merge_id,))
        assignments = ", ".join(f"{column} = ?" for column in _LEAD_DATA_COLUMNS)
        conn.execute(
            f"UPDATE leads SET {assignments}, created_at = ? WHERE id = ?",
            (*_lead_db_values(merged), merged.created_at, keep_id),
        )
        _store_match_keys(conn, keep_id, merged)
        write_audit_log(
            conn,
            "lead.merge",
            {"kept_id": keep_id, "merged_id": merge_id, "merged_name": other.name, "filled_fields": filled},
        )
        if merged.stage != keep.stage:
            _log_stage_change(conn, keep_id, keep.stage.value, merged.stage.value, via="merge")
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (keep_id,)).fetchone()
    return _row_to_lead(row)

