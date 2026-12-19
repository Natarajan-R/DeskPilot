"""Deterministic Mini CRM tools: leads, duplicate detection, interaction history (touches)."""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from deskpilot.db import (
    get_connection,
    local_tz,
    parse_timestamp,
    today_local,
    utc_now_iso,
    write_audit_log,
)
from deskpilot.models import (
    ACTIVE_STAGES,
    Lead,
    LeadStage,
    Offer,
    Touch,
    TouchChannel,
    TouchContext,
    TouchDirection,
    validate_email_value,
    validate_url_value,
)

DEFAULT_FOLLOWUP_DAYS = 4


class _Unset:
    """Sentinel meaning 'argument not provided' (distinct from None, which clears a field)."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Any = _Unset()


class DuplicateLeadError(ValueError):
    """Raised when a lead with the same email, LinkedIn URL, or name+company already exists."""

    def __init__(self, message: str, existing_id: int) -> None:
        super().__init__(message)
        self.existing_id = existing_id


def followup_days() -> int:
    """Days until the next follow-up after an outbound touch (DESKPILOT_FOLLOWUP_DAYS, default 4)."""
    raw = os.getenv("DESKPILOT_FOLLOWUP_DAYS", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_FOLLOWUP_DAYS
    except ValueError:
        value = DEFAULT_FOLLOWUP_DAYS
    return max(1, value)


def normalize_linkedin_url(url: str | None) -> str | None:
    """Reduce a LinkedIn/profile URL to a comparable key (no scheme, www, query, trailing slash)."""
    if not url or not url.strip():
        return None
    key = url.strip().lower()
    key = re.sub(r"^https?://", "", key)
    key = re.sub(r"^(www\.|m\.|[a-z]{2}\.)(?=linkedin\.com)", "", key)
    key = key.split("?", 1)[0].split("#", 1)[0]
    return key.rstrip("/") or None


def _norm_text(value: str | None) -> str:
    return " ".join((value or "").strip().lower().split())


def lead_match_keys(
    email: str | None,
    linkedin_url: str | None,
    name: str | None,
    company: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Normalized (email_key, linkedin_key, name_company_key) used for indexed duplicate checks."""
    email_key = email.strip().lower() if email and email.strip() else None
    name_key, company_key = _norm_text(name), _norm_text(company)
    name_company_key = f"{name_key}|{company_key}" if name_key and company_key else None
    return email_key, normalize_linkedin_url(linkedin_url), name_company_key


def escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so user text matches literally (use with ESCAPE '\\')."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_value(row: sqlite3.Row, key: str) -> Any:
    return row[key] if key in row.keys() else None


def _row_to_lead(row: sqlite3.Row) -> Lead:
    offer_raw = _row_value(row, "offer")
    return Lead(
        id=row["id"],
        name=row["name"],
        company=row["company"],
        role=row["role"],
        linkedin_url=row["linkedin_url"],
        email=row["email"],
        source=row["source"],
        stage=LeadStage(row["stage"]),
        pain_point=row["pain_point"],
        next_action_date=row["next_action_date"],
        last_contact_at=row["last_contact_at"],
        notes=row["notes"],
        deal_value=_row_value(row, "deal_value"),
        expected_close_date=_row_value(row, "expected_close_date"),
        offer=Offer(offer_raw) if offer_raw else None,
        next_step=_row_value(row, "next_step"),
        fit_company=_row_value(row, "fit_company"),
        fit_problem=_row_value(row, "fit_problem"),
        fit_authority=_row_value(row, "fit_authority"),
        fit_opportunity=_row_value(row, "fit_opportunity"),
        lost_reason=_row_value(row, "lost_reason"),
        campaign_id=_row_value(row, "campaign_id"),
        created_at=row["created_at"],
    )


# Lead columns written by insert/update/merge (everything except id and the match keys).
_LEAD_DATA_COLUMNS = (
    "name", "company", "role", "linkedin_url", "email", "source", "stage", "pain_point",
    "next_action_date", "last_contact_at", "notes", "deal_value", "expected_close_date", "offer",
    "next_step", "fit_company", "fit_problem", "fit_authority", "fit_opportunity", "lost_reason",
    "campaign_id",
)


def _lead_db_values(lead: Lead) -> list[Any]:
    data = lead.model_dump(mode="json")
    return [data[column] for column in _LEAD_DATA_COLUMNS]


def _check_campaign(conn: sqlite3.Connection, campaign_id: int | None) -> None:
    if campaign_id is not None and conn.execute(
        "SELECT 1 FROM campaigns WHERE id = ?", (campaign_id,)
    ).fetchone() is None:
        raise ValueError(f"Campaign {campaign_id} not found")


def _normalise_lost_reason(lead: Lead) -> Lead:
    """A lost reason only belongs to a Lost lead; moving back to an active stage clears it."""
    if lead.stage != LeadStage.LOST and lead.lost_reason:
        return lead.model_copy(update={"lost_reason": None})
    return lead


def _row_to_touch(row: sqlite3.Row) -> Touch:
    return Touch(
        id=row["id"],
        lead_id=row["lead_id"],
        occurred_at=row["occurred_at"],
        channel=TouchChannel(row["channel"]),
        direction=TouchDirection(row["direction"]),
        summary=row["summary"],
        draft_id=row["draft_id"],
        context=_row_value(row, "context") or None,
        created_at=row["created_at"],
    )


def find_duplicate_lead(
    conn: sqlite3.Connection,
    *,
    email: str | None,
    linkedin_url: str | None,
    name: str | None,
    company: str | None,
    exclude_id: int | None = None,
) -> tuple[int, str] | None:
    """Return (existing_id, reason) if a matching lead exists (email, LinkedIn, or name+company).

    Uses indexed normalized key columns, so checks stay fast with thousands of leads.
    """
    excl = exclude_id if exclude_id is not None else -1
    email_key, linkedin_key, name_company_key = lead_match_keys(email, linkedin_url, name, company)
    checks = (
        ("email_key", email_key, f"email {(email or '').strip()}"),
        ("linkedin_key", linkedin_key, f"LinkedIn URL {linkedin_url}"),
        ("name_company_key", name_company_key, f"name+company {(name or '').strip()} / {(company or '').strip()}"),
    )
    for column, key, reason in checks:
        if not key:
            continue
        row = conn.execute(
            f"SELECT id FROM leads WHERE {column} = ? AND id != ? LIMIT 1", (key, excl)
        ).fetchone()
        if row is not None:
            return int(row["id"]), reason
    return None


def _store_match_keys(conn: sqlite3.Connection, lead_id: int, lead: Lead) -> None:
    conn.execute(
        "UPDATE leads SET email_key = ?, linkedin_key = ?, name_company_key = ? WHERE id = ?",
        (*lead_match_keys(lead.email, lead.linkedin_url, lead.name, lead.company), lead_id),
    )


def _validate_contact_fields(lead: Lead) -> Lead:
    data = lead.model_dump()
    data["email"] = validate_email_value(lead.email)
    data["linkedin_url"] = validate_url_value(lead.linkedin_url)
    return Lead.model_validate(data)


def _insert_lead(conn: sqlite3.Connection, lead: Lead, *, audit_extra: dict[str, Any] | None = None) -> int:
    validated = _validate_contact_fields(Lead.model_validate(lead.model_dump()))
    duplicate = find_duplicate_lead(
        conn,
        email=validated.email,
        linkedin_url=validated.linkedin_url,
        name=validated.name,
        company=validated.company,
    )
    if duplicate is not None:
        existing_id, reason = duplicate
        raise DuplicateLeadError(
            f"Duplicate lead: #{existing_id} already has the same {reason}.", existing_id
        )

    validated = _normalise_lost_reason(validated)
    _check_campaign(conn, validated.campaign_id)
    created_at = validated.created_at or utc_now_iso()
    columns = ", ".join(_LEAD_DATA_COLUMNS)
    marks = ", ".join("?" for _ in _LEAD_DATA_COLUMNS)
    cursor = conn.execute(
        f"INSERT INTO leads ({columns}, created_at) VALUES ({marks}, ?)",
        (*_lead_db_values(validated), created_at),
    )
    lead_id = int(cursor.lastrowid)
    _store_match_keys(conn, lead_id, validated)
    payload: dict[str, Any] = {
        "lead_id": lead_id,
        "name": validated.name,
        "company": validated.company,
        "stage": validated.stage.value,
        "source": validated.source,
        "offer": validated.offer.value if validated.offer else None,
        "campaign_id": validated.campaign_id,
    }
    if audit_extra:
        payload.update(audit_extra)
    write_audit_log(conn, "lead.add", payload)
    return lead_id


def add_lead(lead: Lead, db_path: str | Path | None = None) -> Lead:
    """Insert a validated, non-duplicate lead into the Mini CRM and record an audit entry.

    Raises DuplicateLeadError (a ValueError) when the email, LinkedIn URL, or name+company
    matches an existing lead.
    """
    with get_connection(db_path) as conn:
        lead_id = _insert_lead(conn, lead)
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    return _row_to_lead(row)


def get_lead(lead_id: int, *, db_path: str | Path | None = None) -> Lead:
    """Fetch one lead by id. Raises LookupError if missing."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    if row is None:
        raise LookupError(f"Lead {lead_id} not found")
    return _row_to_lead(row)


def _log_stage_change(
    conn: sqlite3.Connection,
    lead_id: int,
    from_stage: str,
    to_stage: str,
    **extra: Any,
) -> None:
    write_audit_log(
        conn,
        "lead.update_stage",
        {"lead_id": lead_id, "from_stage": from_stage, "to_stage": to_stage, **extra},
    )


def update_lead_stage(
    lead_id: int,
    stage: LeadStage | str,
    *,
    last_contact_at: str | None = None,
    next_action_date: str | None = None,
    lost_reason: str | None = None,
    db_path: str | Path | None = None,
) -> Lead:
    """Transition a lead's pipeline stage and record an audit entry.

    ``lost_reason`` is stored when the new stage is Lost; leaving Lost clears it.
    """
    new_stage = LeadStage(stage)

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Lead {lead_id} not found")

        current = _row_to_lead(existing)
        updated = Lead.model_validate(
            {
                **current.model_dump(),
                "stage": new_stage,
                "last_contact_at": last_contact_at if last_contact_at is not None else current.last_contact_at,
                "next_action_date": next_action_date if next_action_date is not None else current.next_action_date,
                "lost_reason": (lost_reason or "").strip() or current.lost_reason,
            }
        )
        updated = _normalise_lost_reason(updated)
        conn.execute(
            """
            UPDATE leads
            SET stage = ?, last_contact_at = ?, next_action_date = ?, lost_reason = ?
            WHERE id = ?
            """,
            (updated.stage.value, updated.last_contact_at, updated.next_action_date, updated.lost_reason, lead_id),
        )
        _log_stage_change(
            conn,
            lead_id,
            current.stage.value,
            updated.stage.value,
            last_contact_at=updated.last_contact_at,
            next_action_date=updated.next_action_date,
            **({"lost_reason": updated.lost_reason} if updated.lost_reason else {}),
        )
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    return _row_to_lead(row)


_EDITABLE_FIELDS = (
    "name",
    "company",
    "role",
    "email",
    "linkedin_url",
    "source",
    "pain_point",
    "next_action_date",
    "last_contact_at",
    "notes",
    "deal_value",
    "expected_close_date",
    "offer",
    "stage",
    "next_step",
    "fit_company",
    "fit_problem",
    "fit_authority",
    "fit_opportunity",
    "lost_reason",
    "campaign_id",
)


def update_lead(
    lead_id: int,
    *,
    name: Any = UNSET,
    company: Any = UNSET,
    role: Any = UNSET,
    email: Any = UNSET,
    linkedin_url: Any = UNSET,
    source: Any = UNSET,
    pain_point: Any = UNSET,
    next_action_date: Any = UNSET,
    last_contact_at: Any = UNSET,
    notes: Any = UNSET,
    deal_value: Any = UNSET,
    expected_close_date: Any = UNSET,
    offer: Any = UNSET,
    stage: Any = UNSET,
    next_step: Any = UNSET,
    fit_company: Any = UNSET,
    fit_problem: Any = UNSET,
    fit_authority: Any = UNSET,
    fit_opportunity: Any = UNSET,
    lost_reason: Any = UNSET,
    campaign_id: Any = UNSET,
    db_path: str | Path | None = None,
) -> Lead:
    """Update editable lead fields. Omitted arguments keep their value; None clears a field.

    `name` and `stage` cannot be cleared (None is ignored for them). Records lead.update with
    only the fields that actually changed, plus lead.update_stage when the stage changes.
    """
    provided = {
        "name": name,
        "company": company,
        "role": role,
        "email": email,
        "linkedin_url": linkedin_url,
        "source": source,
        "pain_point": pain_point,
        "next_action_date": next_action_date,
        "last_contact_at": last_contact_at,
        "notes": notes,
        "deal_value": deal_value,
        "expected_close_date": expected_close_date,
        "offer": offer,
        "stage": stage,
        "next_step": next_step,
        "fit_company": fit_company,
        "fit_problem": fit_problem,
        "fit_authority": fit_authority,
        "fit_opportunity": fit_opportunity,
        "lost_reason": lost_reason,
        "campaign_id": campaign_id,
    }
    updates: dict[str, Any] = {}
    for key, value in provided.items():
        if value is UNSET:
            continue
        if key in ("name", "stage") and value is None:
            continue
        if isinstance(value, str) and key != "name":
            value = value.strip() or None
        updates[key] = value
    if "stage" in updates:
        updates["stage"] = LeadStage(updates["stage"])
    if "offer" in updates and updates["offer"] is not None:
        updates["offer"] = Offer(updates["offer"])
    if "email" in updates:
        updates["email"] = validate_email_value(updates["email"])
    if "linkedin_url" in updates:
        updates["linkedin_url"] = validate_url_value(updates["linkedin_url"])

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        if existing is None:
            raise ValueError(f"Lead {lead_id} not found")

        current = _row_to_lead(existing)
        merged = _normalise_lost_reason(Lead.model_validate({**current.model_dump(), **updates}))
        if "campaign_id" in updates:
            _check_campaign(conn, merged.campaign_id)

        duplicate = find_duplicate_lead(
            conn,
            email=merged.email if "email" in updates else None,
            linkedin_url=merged.linkedin_url if "linkedin_url" in updates else None,
            name=merged.name if ("name" in updates or "company" in updates) else None,
            company=merged.company if ("name" in updates or "company" in updates) else None,
            exclude_id=lead_id,
        )
        if duplicate is not None:
            existing_id, reason = duplicate
            raise DuplicateLeadError(
                f"Duplicate lead: #{existing_id} already has the same {reason}.", existing_id
            )

        assignments = ", ".join(f"{column} = ?" for column in _LEAD_DATA_COLUMNS)
        conn.execute(
            f"UPDATE leads SET {assignments} WHERE id = ?",
            (*_lead_db_values(merged), lead_id),
        )
        _store_match_keys(conn, lead_id, merged)

        before = current.model_dump(mode="json")
        after = merged.model_dump(mode="json")
        changed = {
            key: after[key] for key in _EDITABLE_FIELDS if key in updates and before[key] != after[key]
        }
        write_audit_log(
            conn,
            "lead.update",
            {"lead_id": lead_id, "fields": sorted(changed.keys()), "updates": changed},
        )
        if current.stage != merged.stage:
            _log_stage_change(
                conn,
                lead_id,
                current.stage.value,
                merged.stage.value,
                via="edit",
                **({"lost_reason": merged.lost_reason} if merged.lost_reason else {}),
            )
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    return _row_to_lead(row)


def list_leads(
    *,
    stage: LeadStage | str | None = None,
    query: str | None = None,
    offer: Offer | str | None = None,
    db_path: str | Path | None = None,
) -> list[Lead]:
    """List leads, optionally filtered by stage, offer, and a free-text query."""
    sql = "SELECT * FROM leads"
    clauses: list[str] = []
    params: list[Any] = []
    if stage is not None:
        clauses.append("stage = ?")
        params.append(LeadStage(stage).value)
    if offer is not None:
        clauses.append("offer = ?")
        params.append(Offer(offer).value)
    if query and query.strip():
        like = f"%{escape_like(query.strip().lower())}%"
        clauses.append(
            "(" + " OR ".join(
                f"lower(coalesce({col},'')) LIKE ? ESCAPE '\\'"
                for col in ("name", "company", "email", "role", "pain_point", "notes")
            ) + ")"
        )
        params.extend([like] * 6)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_lead(row) for row in rows]


def _resolve_cutoff(as_of: date | str | None) -> date:
    if as_of is None:
        return today_local()
    if isinstance(as_of, date):
        return as_of
    return date.fromisoformat(as_of)


def list_due_followups(
    as_of: date | str | None = None,
    *,
    db_path: str | Path | None = None,
) -> list[Lead]:
    """Return active leads whose next_action_date is on or before as_of (local date)."""
    cutoff = _resolve_cutoff(as_of).isoformat()

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM leads
            WHERE next_action_date IS NOT NULL
              AND next_action_date <= ?
              AND stage NOT IN (?, ?)
            ORDER BY next_action_date ASC, id ASC
            """,
            (cutoff, LeadStage.CLOSED.value, LeadStage.LOST.value),
        ).fetchall()
    return [_row_to_lead(row) for row in rows]


def delete_lead(lead_id: int, *, db_path: str | Path | None = None) -> int:
    """Delete a lead, its drafts, and its touches in one transaction, logging lead.delete.

    Returns the number of associated drafts removed. Raises ValueError if lead_id does not exist.
    """
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        if existing is None:
            raise ValueError(f"Lead {lead_id} not found")

        from deskpilot.tools.trash import snapshot_to_trash  # local import avoids a cycle

        label = existing["name"] + (f" ({existing['company']})" if existing["company"] else "")
        snapshot_to_trash(
            conn,
            "lead",
            label,
            {
                "lead": dict(existing),
                "touches": [dict(r) for r in conn.execute("SELECT * FROM touches WHERE lead_id = ?", (lead_id,))],
                "drafts": [dict(r) for r in conn.execute("SELECT * FROM drafts WHERE lead_id = ?", (lead_id,))],
                "account_reports": [
                    dict(r) for r in conn.execute("SELECT * FROM account_reports WHERE lead_id = ?", (lead_id,))
                ],
            },
        )
        touch_cursor = conn.execute("DELETE FROM touches WHERE lead_id = ?", (lead_id,))
        draft_cursor = conn.execute("DELETE FROM drafts WHERE lead_id = ?", (lead_id,))
        removed_drafts = int(draft_cursor.rowcount)
        conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
        write_audit_log(
            conn,
            "lead.delete",
            {
                "lead_id": lead_id,
                "name": existing["name"],
                "company": existing["company"],
                "removed_drafts": removed_drafts,
                "removed_touches": int(touch_cursor.rowcount),
            },
        )
    return removed_drafts


def _record_touch(
    conn: sqlite3.Connection,
    lead_id: int,
    *,
    direction: TouchDirection | str,
    channel: TouchChannel | str,
    summary: str | None = None,
    occurred_at: str | None = None,
    draft_id: int | None = None,
    next_action_date: Any = UNSET,
    auto_advance: bool = True,
    context: TouchContext | str | None = None,
    infer: bool = True,
) -> Touch:
    """Insert a touch and keep the lead's follow-up state in sync, inside the caller's transaction.

    - last_contact_at moves forward to the touch time (never backwards).
    - context: what the interaction was about (e.g. asked_for_demo). Given explicitly, or
      inferred from the summary when ``infer`` is true.
    - next_action_date: explicit value wins (None clears). Otherwise, for the latest touch on an
      active lead: the context rule's timing if there is one (e.g. deciding later -> 28 days);
      else outbound -> touch date + follow-up days; inbound -> touch date (reply owed).
    - next_step: set to the context rule's suggestion when empty or previously auto-set.
    - An inbound touch on a 'Connected' lead advances it to 'Replied' (audited).
    """
    from deskpilot.tools.followup import AUTO_NEXT_STEPS, FOLLOWUP_RULES, infer_context, scheduled_followup

    row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
    if row is None:
        raise LookupError(f"Lead {lead_id} not found")
    lead = _row_to_lead(row)

    cleaned_summary = (summary or "").strip() or None
    if context:
        ctx: TouchContext | None = TouchContext(context)
    elif infer:
        ctx = infer_context(direction, cleaned_summary, TouchChannel(channel).value)
    else:
        ctx = None
    touch = Touch(
        lead_id=lead_id,
        occurred_at=occurred_at or utc_now_iso(),
        channel=TouchChannel(channel),
        direction=TouchDirection(direction),
        summary=cleaned_summary,
        draft_id=draft_id,
        context=ctx,
    )
    if (dt := parse_timestamp(touch.occurred_at)) is not None and dt > datetime.now(timezone.utc) + timedelta(hours=12):
        raise ValueError("Activity date cannot be in the future.")
    cursor = conn.execute(
        """
        INSERT INTO touches (lead_id, occurred_at, channel, direction, summary, draft_id, context, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lead_id,
            touch.occurred_at,
            touch.channel.value,
            touch.direction.value,
            touch.summary,
            draft_id,
            ctx.value if ctx else None,
            utc_now_iso(),
        ),
    )
    touch_id = int(cursor.lastrowid)

    touch_dt = parse_timestamp(touch.occurred_at)
    previous_dt = parse_timestamp(lead.last_contact_at)
    is_latest = touch_dt is not None and (previous_dt is None or touch_dt >= previous_dt)
    new_last_contact = touch.occurred_at if is_latest else lead.last_contact_at

    new_next = lead.next_action_date
    if next_action_date is not UNSET:
        new_next = next_action_date or None
    elif is_latest and lead.stage.value in ACTIVE_STAGES and touch_dt is not None:
        touch_day = touch_dt.astimezone(local_tz()).date()
        rule_applies, rule_date = scheduled_followup(ctx, touch_day)
        if rule_applies:
            new_next = rule_date
        elif touch.direction == TouchDirection.OUTBOUND:
            new_next = (touch_day + timedelta(days=followup_days())).isoformat()
        else:
            new_next = touch_day.isoformat()
    if new_next is not None:
        Lead.model_validate({**lead.model_dump(), "next_action_date": new_next})

    new_next_step = lead.next_step
    if (
        ctx is not None
        and is_latest
        and lead.stage.value in ACTIVE_STAGES
        and (not lead.next_step or lead.next_step in AUTO_NEXT_STEPS)
    ):
        new_next_step = FOLLOWUP_RULES[ctx].next_step

    new_stage = lead.stage
    if (
        auto_advance
        and touch.direction == TouchDirection.INBOUND
        and lead.stage == LeadStage.CONNECTED
    ):
        new_stage = LeadStage.REPLIED

    conn.execute(
        "UPDATE leads SET last_contact_at = ?, next_action_date = ?, stage = ?, next_step = ? WHERE id = ?",
        (new_last_contact, new_next, new_stage.value, new_next_step, lead_id),
    )
    write_audit_log(
        conn,
        "touch.add",
        {
            "touch_id": touch_id,
            "lead_id": lead_id,
            "direction": touch.direction.value,
            "channel": touch.channel.value,
            "occurred_at": touch.occurred_at,
            "draft_id": draft_id,
            "next_action_date": new_next,
            "context": ctx.value if ctx else None,
        },
    )
    if new_stage != lead.stage:
        _log_stage_change(conn, lead_id, lead.stage.value, new_stage.value, via="inbound_touch")

    stored = conn.execute("SELECT * FROM touches WHERE id = ?", (touch_id,)).fetchone()
    return _row_to_touch(stored)


def record_touch(
    lead_id: int,
    *,
    direction: TouchDirection | str = TouchDirection.OUTBOUND,
    channel: TouchChannel | str = TouchChannel.LINKEDIN,
    summary: str | None = None,
    occurred_at: str | None = None,
    next_action_date: Any = UNSET,
    context: TouchContext | str | None = None,
    infer: bool = True,
    db_path: str | Path | None = None,
) -> Touch:
    """Log an interaction with a lead and update its last contact / next follow-up / stage.

    ``context`` (or, when omitted, a context inferred from ``summary``) picks the follow-up
    timing and suggested next step; see tools/followup.py.
    """
    with get_connection(db_path) as conn:
        return _record_touch(
            conn,
            lead_id,
            direction=direction,
            channel=channel,
            summary=summary,
            occurred_at=occurred_at,
            next_action_date=next_action_date,
            context=context,
            infer=infer,
        )


def list_touches(
    lead_id: int | None = None,
    *,
    limit: int | None = None,
    db_path: str | Path | None = None,
) -> list[Touch]:
    """List touches newest first, optionally for one lead."""
    sql = "SELECT * FROM touches"
    params: list[Any] = []
    if lead_id is not None:
        sql += " WHERE lead_id = ?"
        params.append(lead_id)
    sql += " ORDER BY occurred_at DESC, id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_touch(row) for row in rows]


def touch_stats_by_lead(*, db_path: str | Path | None = None) -> dict[int, dict[str, Any]]:
    """Return {lead_id: {"count", "last_direction", "last_at"}} using one aggregate query."""
    stats: dict[int, dict[str, Any]] = {}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT t.lead_id, agg.cnt, t.direction, t.occurred_at
            FROM (
                SELECT lead_id, COUNT(*) AS cnt, MAX(id) AS last_id
                FROM touches GROUP BY lead_id
            ) AS agg
            JOIN touches t ON t.id = agg.last_id
            """
        ).fetchall()
    for row in rows:
        stats[int(row["lead_id"])] = {
            "count": int(row["cnt"]),
            "last_direction": row["direction"],
            "last_at": row["occurred_at"],
        }
    return stats


from deskpilot.tools.crm_accounts import (
    find_leads_by_emails,
    find_similar_leads,
    group_leads_by_company,
    lead_last_contact_date,
    merge_leads,
)

__all__ = [
    "find_leads_by_emails",
    "find_similar_leads",
    "group_leads_by_company",
    "lead_last_contact_date",
    "merge_leads",
]
