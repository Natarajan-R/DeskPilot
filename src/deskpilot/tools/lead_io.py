"""Lead capture and portability: CSV import/export and calendar-attendee lead candidates."""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from deskpilot.calendar_ics import load_calendar_range
from deskpilot.db import get_connection, today_local, write_audit_log
from deskpilot.models import Lead, LeadStage
from deskpilot.tools.crm import DuplicateLeadError, _insert_lead, find_duplicate_lead, list_leads

EXPORT_COLUMNS = [
    "id",
    "name",
    "company",
    "role",
    "email",
    "linkedin_url",
    "source",
    "stage",
    "offer",
    "deal_value",
    "expected_close_date",
    "pain_point",
    "next_action_date",
    "next_step",
    "campaign",
    "fit_company",
    "fit_problem",
    "fit_authority",
    "fit_opportunity",
    "lost_reason",
    "last_contact_at",
    "notes",
    "created_at",
]

# Accepted header aliases (lower-cased, spaces/underscores collapsed) -> Lead field.
_HEADER_ALIASES: dict[str, str] = {
    "name": "name",
    "fullname": "name",
    "contact": "name",
    "contactname": "name",
    "firstname": "_first_name",
    "lastname": "_last_name",
    "company": "company",
    "companyname": "company",
    "organization": "company",
    "organisation": "company",
    "account": "company",
    "role": "role",
    "title": "role",
    "jobtitle": "role",
    "position": "role",
    "email": "email",
    "emailaddress": "email",
    "workemail": "email",
    "linkedinurl": "linkedin_url",
    "linkedin": "linkedin_url",
    "url": "linkedin_url",
    "profileurl": "linkedin_url",
    "source": "source",
    "leadsource": "source",
    "stage": "stage",
    "status": "stage",
    "offer": "offer",
    "dealvalue": "deal_value",
    "value": "deal_value",
    "amount": "deal_value",
    "expectedclosedate": "expected_close_date",
    "closedate": "expected_close_date",
    "painpoint": "pain_point",
    "pain": "pain_point",
    "nextactiondate": "next_action_date",
    "nextstep": "next_step",
    "nextaction": "next_action_date",
    "followupdate": "next_action_date",
    "notes": "notes",
    "note": "notes",
    "connectedon": "_connected_on",
    "campaign": "campaign",
    "campaignname": "campaign",
    "lostreason": "lost_reason",
    "fitcompany": "fit_company",
    "companyfit": "fit_company",
    "fitproblem": "fit_problem",
    "problemfit": "fit_problem",
    "fitauthority": "fit_authority",
    "authority": "fit_authority",
    "fitopportunity": "fit_opportunity",
    "opportunity": "fit_opportunity",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class ImportRowError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row: int
    name: str | None = None
    reason: str


class ImportReport(BaseModel):
    """Outcome of a CSV/calendar import (dry runs report what *would* happen)."""

    model_config = ConfigDict(extra="forbid")

    dry_run: bool = False
    detected_format: str = "generic"
    total_rows: int = 0
    created: list[int] = Field(default_factory=list)
    would_create: int = 0
    duplicates: list[ImportRowError] = Field(default_factory=list)
    errors: list[ImportRowError] = Field(default_factory=list)


def _norm_header(header: str) -> str:
    return "".join(ch for ch in header.strip().lower() if ch.isalnum())


def _find_header_index(lines: list[str]) -> int:
    """Skip preambles (LinkedIn exports start with a 'Notes:' block) to find the header row."""
    for idx, line in enumerate(lines[:50]):
        try:
            cells = next(csv.reader([line]))
        except (csv.Error, StopIteration):
            continue
        normalized = {_norm_header(c) for c in cells}
        if normalized & {"name", "fullname", "firstname", "contactname", "contact"}:
            return idx
    return 0


def _parse_flexible_date(value: str) -> str | None:
    text = value.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%m/%d/%Y", "%d/%m/%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date {text!r} (use YYYY-MM-DD)")


def _parse_money(value: str) -> float | None:
    text = value.strip().replace(",", "")
    for symbol in ("₹", "$", "€", "£", "INR", "USD"):
        text = text.replace(symbol, "")
    text = text.strip()
    if not text:
        return None
    return float(text)


def parse_leads_csv(text: str, *, default_source: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Parse CSV text into lead dicts. Returns (detected_format, rows).

    Recognizes LinkedIn's Connections.csv export (First Name, Last Name, URL, Email Address,
    Company, Position, Connected On) as well as generic headers (see _HEADER_ALIASES).
    """
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()
    header_idx = _find_header_index(lines)
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    headers = reader.fieldnames or []
    mapping = {h: _HEADER_ALIASES.get(_norm_header(h)) for h in headers}
    normalized = {_norm_header(h) for h in headers}
    is_linkedin = {"firstname", "lastname", "url"} <= normalized
    detected = "linkedin_connections" if is_linkedin else "generic"
    source_default = default_source or ("LinkedIn" if is_linkedin else None)

    rows: list[dict[str, Any]] = []
    for raw in reader:
        record: dict[str, Any] = {}
        extra: dict[str, str] = {}
        for header, value in raw.items():
            if header is None:
                continue
            field = mapping.get(header)
            text_value = (value or "").strip() if isinstance(value, str) else ""
            if field is None or not text_value:
                continue
            if field.startswith("_"):
                extra[field] = text_value
            else:
                record[field] = text_value
        if "name" not in record:
            full = " ".join(p for p in (extra.get("_first_name"), extra.get("_last_name")) if p)
            if full:
                record["name"] = full
        if extra.get("_connected_on"):
            note = f"LinkedIn connected on {extra['_connected_on']}"
            record["notes"] = f"{record['notes']}\n{note}" if record.get("notes") else note
        if source_default and not record.get("source"):
            record["source"] = source_default
        if any(record.values()):
            rows.append(record)
    return detected, rows


def _coerce_row(record: dict[str, Any]) -> Lead:
    data = dict(record)
    data.pop("campaign", None)  # resolved to campaign_id by the importer
    if "stage" in data:
        stage_text = str(data["stage"]).strip().lower()
        match = next((s for s in LeadStage if s.value.lower() == stage_text), None)
        if match is None:
            raise ValueError(f"Unknown stage {data['stage']!r}")
        data["stage"] = match
    if "offer" in data:
        offer_text = str(data["offer"]).strip().lower()
        data["offer"] = {"product": "Product", "consulting": "Consulting"}.get(offer_text)
        if data["offer"] is None:
            raise ValueError(f"Unknown offer {record['offer']!r} (use Product or Consulting)")
    if "deal_value" in data:
        data["deal_value"] = _parse_money(str(data["deal_value"]))
    for key in ("next_action_date", "expected_close_date"):
        if key in data:
            data[key] = _parse_flexible_date(str(data[key]))
    for key in ("fit_company", "fit_problem", "fit_authority", "fit_opportunity"):
        if key in data:
            text = str(data[key]).strip().lower()
            level = {"0": 0, "no": 0, "1": 1, "partly": 1, "partial": 1, "2": 2, "strong": 2, "yes": 2}.get(text)
            if level is None:
                raise ValueError(f"{key}: use 0/1/2 or No/Partly/Strong, got {record[key]!r}")
            data[key] = level
    return Lead.model_validate(data)


def _error_text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'value'}: {err['msg']}" for err in exc.errors()
        )
    return str(exc)


def import_leads(
    rows: Iterable[dict[str, Any]],
    *,
    dry_run: bool = False,
    detected_format: str = "generic",
    campaign: str | None = None,
    db_path: str | Path | None = None,
) -> ImportReport:
    """Validate and insert lead rows, skipping duplicates (existing or within the file).

    A row's ``campaign`` column (or the ``campaign`` argument, for rows without one) puts the
    lead in that campaign, creating the campaign by name if needed.
    """
    from deskpilot.tools.campaigns import get_or_create_campaign_id

    report = ImportReport(dry_run=dry_run, detected_format=detected_format)
    with get_connection(db_path) as conn:
        for index, record in enumerate(rows, start=1):
            report.total_rows += 1
            name = record.get("name")
            try:
                lead = _coerce_row(record)
                if dry_run:
                    duplicate = find_duplicate_lead(
                        conn,
                        email=lead.email,
                        linkedin_url=lead.linkedin_url,
                        name=lead.name,
                        company=lead.company,
                    )
                    if duplicate is not None:
                        raise DuplicateLeadError(
                            f"Duplicate of #{duplicate[0]} ({duplicate[1]})", duplicate[0]
                        )
                    report.would_create += 1
                    continue
                conn.execute("SAVEPOINT import_row")
                try:
                    campaign_name = (record.get("campaign") or campaign or "").strip()
                    if campaign_name:
                        lead = lead.model_copy(update={"campaign_id": get_or_create_campaign_id(conn, campaign_name)})
                    lead_id = _insert_lead(conn, lead, audit_extra={"via": "import"})
                except Exception:
                    conn.execute("ROLLBACK TO SAVEPOINT import_row")
                    conn.execute("RELEASE SAVEPOINT import_row")
                    raise
                conn.execute("RELEASE SAVEPOINT import_row")
                report.created.append(lead_id)
            except DuplicateLeadError as exc:
                report.duplicates.append(ImportRowError(row=index, name=name, reason=str(exc)))
            except (ValidationError, ValueError) as exc:
                report.errors.append(ImportRowError(row=index, name=name, reason=_error_text(exc)))
        if not dry_run:
            write_audit_log(
                conn,
                "lead.import",
                {
                    "format": detected_format,
                    "total_rows": report.total_rows,
                    "created": len(report.created),
                    "duplicates": len(report.duplicates),
                    "errors": len(report.errors),
                },
            )
    if not dry_run:
        report.would_create = len(report.created)
    return report


def import_leads_csv(
    text: str,
    *,
    dry_run: bool = False,
    default_source: str | None = None,
    campaign: str | None = None,
    db_path: str | Path | None = None,
) -> ImportReport:
    """Parse and import a CSV (generic or LinkedIn Connections export)."""
    detected, rows = parse_leads_csv(text, default_source=default_source)
    return import_leads(rows, dry_run=dry_run, detected_format=detected, campaign=campaign, db_path=db_path)


def _safe_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection (cells starting with = + - @)."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES):
        return "'" + text
    return text


def export_leads_csv(*, db_path: str | Path | None = None) -> str:
    """Export all leads as CSV text (formula-injection safe) for backup or spreadsheets."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(EXPORT_COLUMNS)
    from deskpilot.tools.campaigns import list_campaigns

    campaign_names = {c.id: c.name for c in list_campaigns(db_path=db_path)}
    for lead in list_leads(db_path=db_path):
        data = lead.model_dump(mode="json")
        data["campaign"] = campaign_names.get(lead.campaign_id) if lead.campaign_id else None
        writer.writerow([_safe_cell(data.get(col)) for col in EXPORT_COLUMNS])
    return buffer.getvalue()


# --- Calendar attendees as lead candidates -------------------------------------------------


class CalendarLeadCandidate(BaseModel):
    """An external meeting attendee who is not yet in the CRM."""

    model_config = ConfigDict(extra="forbid")

    key: str
    name: str
    email: str
    company: str | None = None
    event_summary: str
    event_date: str


def owner_emails() -> set[str]:
    """Your own addresses (DESKPILOT_OWNER_EMAILS, comma-separated) excluded from imports."""
    raw = os.getenv("DESKPILOT_OWNER_EMAILS", "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


_FREEMAIL = {
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "icloud.com",
    "proton.me",
    "protonmail.com",
    "rediffmail.com",
}


def _company_from_email(email: str) -> str | None:
    domain = email.split("@", 1)[-1].lower()
    if domain in _FREEMAIL:
        return None
    root = domain.split(".")[0]
    return root.replace("-", " ").title() if root else None


def find_calendar_lead_candidates(
    *,
    days_back: int = 30,
    days_ahead: int = 14,
    as_of: date | None = None,
    ics_paths: Iterable[str | Path] | None = None,
    db_path: str | Path | None = None,
) -> list[CalendarLeadCandidate]:
    """List external attendees of meetings in the window who are not already leads.

    Organizers/attendees matching DESKPILOT_OWNER_EMAILS (and your own domain, inferred from
    them) are skipped. Nothing is written; pass selected candidates to import_calendar_leads.
    """
    today = as_of or today_local()
    events = load_calendar_range(today - timedelta(days=days_back), today + timedelta(days=days_ahead), ics_paths)
    mine = owner_emails()
    my_domains = {email.split("@", 1)[-1] for email in mine}
    candidates: dict[str, CalendarLeadCandidate] = {}
    with get_connection(db_path) as conn:
        for event in events:
            for attendee in event.attendees:
                email = attendee.email.strip()
                lower = email.lower()
                domain = lower.split("@", 1)[-1]
                if lower in mine or (domain in my_domains and domain not in _FREEMAIL):
                    continue
                if lower in candidates:
                    continue
                if find_duplicate_lead(conn, email=email, linkedin_url=None, name=None, company=None):
                    continue
                name = attendee.name or email.split("@", 1)[0].replace(".", " ").title()
                candidates[lower] = CalendarLeadCandidate(
                    key=lower,
                    name=name,
                    email=email,
                    company=_company_from_email(email),
                    event_summary=event.summary,
                    event_date=event.start[:10],
                )
    return sorted(candidates.values(), key=lambda c: (c.event_date, c.name.lower()))


def import_calendar_leads(
    candidates: Iterable[CalendarLeadCandidate],
    *,
    stage: LeadStage | str = LeadStage.DISCOVERY,
    db_path: str | Path | None = None,
) -> ImportReport:
    """Create leads from selected calendar candidates (source 'Calendar')."""
    today = today_local().isoformat()
    rows = []
    for c in candidates:
        rows.append(
            {
                "name": c.name,
                "email": c.email,
                "company": c.company,
                "source": "Calendar",
                "stage": LeadStage(stage).value,
                "notes": f"Meeting: {c.event_summary} on {c.event_date}",
                "next_action_date": max(c.event_date, today),
            }
        )
    rows = [{k: v for k, v in row.items() if v} for row in rows]
    return import_leads(rows, detected_format="calendar", db_path=db_path)
