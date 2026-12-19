"""Sales scorecard: activity (leads/drafts/tasks) plus outcomes (outreach, replies, stage moves,
won value, open pipeline) over a rolling N-day window, using local calendar dates."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import get_connection, to_local_date, today_local
from deskpilot.models import ACTIVE_STAGES, DraftStatus, DraftType, LeadStage, Offer, TaskStatus

DEFAULT_WEEKLY_OUTREACH_TARGET = 10
UNASSIGNED_OFFER = "Unassigned"


class ScorecardSummary(BaseModel):
    """Structured sales and execution scorecard over a rolling N-day window."""

    model_config = ConfigDict(extra="forbid")

    days: int
    start_date: str
    end_date: str
    # Activity (records created in the window)
    leads_added: int
    leads_by_stage: dict[str, int]
    drafts_created: int
    drafts_approved: int
    drafts_sent: int
    drafts_pending: int
    drafts_rejected: int
    drafts_by_type: dict[str, int]
    tasks_completed: int
    tasks_open: int
    tasks_by_status: dict[str, int]
    # Outcomes (interactions and stage movement inside the window)
    outreach_sent: int = 0
    outreach_target: int = 0
    replies_received: int = 0
    leads_contacted: int = 0
    leads_replied: int = 0
    reply_rate: float | None = None
    stage_entries: dict[str, int] = Field(default_factory=dict)
    discovery_calls: int = 0
    proposals_sent: int = 0
    deals_won: int = 0
    deals_lost: int = 0
    won_value: float = 0.0
    # Pipeline snapshot (current state, not windowed)
    open_leads: int = 0
    open_pipeline_value: float = 0.0
    pipeline_by_stage: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_offer: dict[str, dict[str, float]] = Field(default_factory=dict)


def _parse_iso_to_date(value: str | None) -> date | None:
    return to_local_date(value)


def _resolve_as_of(as_of: date | str | None) -> date:
    if as_of is None:
        return today_local()
    if isinstance(as_of, date):
        return as_of
    return date.fromisoformat(as_of)


def weekly_outreach_target() -> int:
    raw = os.getenv("DESKPILOT_WEEKLY_OUTREACH_TARGET", "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_WEEKLY_OUTREACH_TARGET
    except ValueError:
        return DEFAULT_WEEKLY_OUTREACH_TARGET


def _offer_bucket(by_offer: dict[str, dict[str, float]], offer: str | None) -> dict[str, float]:
    key = offer or UNASSIGNED_OFFER
    return by_offer.setdefault(
        key, {"open": 0, "open_value": 0.0, "won": 0, "won_value": 0.0, "contacted": 0}
    )


def compute_scorecard(
    days: int = 7,
    *,
    as_of: date | str | None = None,
    db_path: str | Path | None = None,
) -> ScorecardSummary:
    """Compute a rolling N-day sales scorecard from leads, drafts, tasks, touches, and audit log."""
    if days < 1:
        raise ValueError("days must be >= 1")

    end_date = _resolve_as_of(as_of)
    start_date = end_date - timedelta(days=days - 1)

    def in_window(value: str | None) -> bool:
        row_date = _parse_iso_to_date(value)
        return row_date is not None and start_date <= row_date <= end_date

    leads_by_stage = {stage.value: 0 for stage in LeadStage}
    drafts_by_type = {dtype.value: 0 for dtype in DraftType}
    drafts_by_status = {status.value: 0 for status in DraftStatus}
    tasks_by_status = {status.value: 0 for status in TaskStatus}
    stage_entries = {stage.value: 0 for stage in LeadStage}
    pipeline_by_stage = {
        stage.value: {"count": 0, "value": 0.0} for stage in LeadStage if stage.value in ACTIVE_STAGES
    }
    by_offer: dict[str, dict[str, float]] = {}
    for offer in Offer:
        _offer_bucket(by_offer, offer.value)

    leads_added = 0
    drafts_created = 0
    won_lead_ids: set[int] = set()

    with get_connection(db_path) as conn:
        leads: dict[int, Any] = {
            int(row["id"]): row
            for row in conn.execute(
                "SELECT id, stage, created_at, deal_value, offer FROM leads"
            ).fetchall()
        }
        for _lead_id, row in leads.items():
            if in_window(row["created_at"]):
                leads_added += 1
                leads_by_stage[row["stage"]] = leads_by_stage.get(row["stage"], 0) + 1
            if row["stage"] in ACTIVE_STAGES:
                bucket = pipeline_by_stage[row["stage"]]
                bucket["count"] += 1
                bucket["value"] += float(row["deal_value"] or 0.0)
                offer_bucket = _offer_bucket(by_offer, row["offer"])
                offer_bucket["open"] += 1
                offer_bucket["open_value"] += float(row["deal_value"] or 0.0)

        for row in conn.execute("SELECT draft_type, status, created_at FROM drafts").fetchall():
            if in_window(row["created_at"]):
                drafts_created += 1
                drafts_by_type[row["draft_type"]] = drafts_by_type.get(row["draft_type"], 0) + 1
                drafts_by_status[row["status"]] = drafts_by_status.get(row["status"], 0) + 1

        for row in conn.execute("SELECT status, created_at FROM tasks").fetchall():
            if in_window(row["created_at"]):
                tasks_by_status[row["status"]] = tasks_by_status.get(row["status"], 0) + 1

        # Interactions (touches)
        outreach_sent = 0
        replies_received = 0
        first_outbound: dict[int, date] = {}
        inbound_dates: dict[int, list[date]] = {}
        for row in conn.execute("SELECT lead_id, occurred_at, direction FROM touches").fetchall():
            touch_day = _parse_iso_to_date(row["occurred_at"])
            if touch_day is None or touch_day > end_date:
                continue
            lead_id = int(row["lead_id"])
            if row["direction"] == "inbound":
                inbound_dates.setdefault(lead_id, []).append(touch_day)
                if touch_day >= start_date:
                    replies_received += 1
            elif touch_day >= start_date:
                outreach_sent += 1
                if lead_id not in first_outbound or touch_day < first_outbound[lead_id]:
                    first_outbound[lead_id] = touch_day

        replied_ids = {
            lead_id
            for lead_id, first_day in first_outbound.items()
            if any(day >= first_day for day in inbound_dates.get(lead_id, []))
        }
        leads_replied_window = {
            lead_id
            for lead_id, days_list in inbound_dates.items()
            if any(start_date <= day <= end_date for day in days_list)
        }
        for lead_id in first_outbound:
            lead_row = leads.get(lead_id)
            if lead_row is not None:
                _offer_bucket(by_offer, lead_row["offer"])["contacted"] += 1

        # Stage entries from the audit log (lead.add initial stage + every stage change)
        for row in conn.execute(
            "SELECT action, payload_json, created_at FROM audit_log "
            "WHERE action IN ('lead.add', 'lead.update_stage')"
        ).fetchall():
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                continue
            lead_id = payload.get("lead_id")
            if row["action"] == "lead.add":
                stage = payload.get("stage")
                lead_row = leads.get(int(lead_id)) if lead_id is not None else None
                event_ts = lead_row["created_at"] if lead_row is not None else row["created_at"]
            else:
                stage = payload.get("to_stage")
                if stage == payload.get("from_stage"):
                    continue
                event_ts = row["created_at"]
            if stage not in stage_entries or not in_window(event_ts):
                continue
            stage_entries[stage] += 1
            if stage == LeadStage.CLOSED.value and lead_id is not None:
                won_lead_ids.add(int(lead_id))

    won_value = 0.0
    for lead_id in won_lead_ids:
        lead_row = leads.get(lead_id)
        if lead_row is not None and lead_row["stage"] == LeadStage.CLOSED.value:
            value = float(lead_row["deal_value"] or 0.0)
            won_value += value
            bucket = _offer_bucket(by_offer, lead_row["offer"])
            bucket["won"] += 1
            bucket["won_value"] += value

    tasks_completed = tasks_by_status[TaskStatus.DONE.value]
    tasks_open = (
        tasks_by_status[TaskStatus.TODO.value]
        + tasks_by_status[TaskStatus.IN_PROGRESS.value]
        + tasks_by_status[TaskStatus.WAITING.value]
    )
    leads_contacted = len(first_outbound)

    return ScorecardSummary(
        days=days,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        leads_added=leads_added,
        leads_by_stage=leads_by_stage,
        drafts_created=drafts_created,
        drafts_approved=drafts_by_status[DraftStatus.APPROVED.value],
        drafts_sent=drafts_by_status[DraftStatus.SENT.value],
        drafts_pending=drafts_by_status[DraftStatus.PENDING_APPROVAL.value],
        drafts_rejected=drafts_by_status[DraftStatus.REJECTED.value],
        drafts_by_type=drafts_by_type,
        tasks_completed=tasks_completed,
        tasks_open=tasks_open,
        tasks_by_status=tasks_by_status,
        outreach_sent=outreach_sent,
        outreach_target=round(weekly_outreach_target() * days / 7),
        replies_received=replies_received,
        leads_contacted=leads_contacted,
        leads_replied=len(leads_replied_window),
        reply_rate=(len(replied_ids) / leads_contacted) if leads_contacted else None,
        stage_entries=stage_entries,
        discovery_calls=stage_entries[LeadStage.DISCOVERY.value],
        proposals_sent=stage_entries[LeadStage.PROPOSAL.value],
        deals_won=stage_entries[LeadStage.CLOSED.value],
        deals_lost=stage_entries[LeadStage.LOST.value],
        won_value=won_value,
        open_leads=sum(int(b["count"]) for b in pipeline_by_stage.values()),
        open_pipeline_value=sum(b["value"] for b in pipeline_by_stage.values()),
        pipeline_by_stage=pipeline_by_stage,
        by_offer=by_offer,
    )


def _money(value: float) -> str:
    return f"{value:,.0f}"


def format_scorecard_markdown(summary: ScorecardSummary) -> str:
    """Render a ScorecardSummary as a readable Markdown report."""
    rate = f"{summary.reply_rate:.0%}" if summary.reply_rate is not None else "—"
    lines = [
        f"# Sales Scorecard ({summary.days}-day window: {summary.start_date} to {summary.end_date})",
        "",
        "## Outcomes",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Outreach sent (target {summary.outreach_target}) | {summary.outreach_sent} |",
        f"| Leads contacted | {summary.leads_contacted} |",
        f"| Replies received | {summary.replies_received} |",
        f"| Reply rate (contacted leads who replied) | {rate} |",
        f"| Discovery calls (entered Discovery) | {summary.discovery_calls} |",
        f"| Proposals (entered Proposal) | {summary.proposals_sent} |",
        f"| Deals won / lost | {summary.deals_won} / {summary.deals_lost} |",
        f"| Won value | {_money(summary.won_value)} |",
        f"| Open pipeline ({summary.open_leads} leads) | {_money(summary.open_pipeline_value)} |",
        "",
        "## Pipeline by Stage (current)",
        "| Stage | Leads | Value |",
        "| :--- | ---: | ---: |",
    ]
    for stage, bucket in summary.pipeline_by_stage.items():
        lines.append(f"| {stage} | {int(bucket['count'])} | {_money(bucket['value'])} |")

    lines.extend(["", "## By Offer", "| Offer | Open | Open value | Contacted | Won | Won value |", "| :--- | ---: | ---: | ---: | ---: | ---: |"])
    for offer, bucket in summary.by_offer.items():
        lines.append(
            f"| {offer} | {int(bucket['open'])} | {_money(bucket['open_value'])} | "
            f"{int(bucket['contacted'])} | {int(bucket['won'])} | {_money(bucket['won_value'])} |"
        )

    lines.extend(
        [
            "",
            "## Leads",
            "| Metric | Count |",
            "| :--- | ---: |",
            f"| Total added | {summary.leads_added} |",
        ]
    )
    for stage, count in summary.leads_by_stage.items():
        lines.append(f"| {stage} | {count} |")

    lines.extend(
        [
            "",
            "## Drafts",
            "| Status | Count |",
            "| :--- | ---: |",
            f"| Created | {summary.drafts_created} |",
            f"| Approved | {summary.drafts_approved} |",
            f"| Sent | {summary.drafts_sent} |",
            f"| Pending Approval | {summary.drafts_pending} |",
            f"| Rejected | {summary.drafts_rejected} |",
            "",
            "| Draft Type | Count |",
            "| :--- | ---: |",
        ]
    )
    for dtype, count in summary.drafts_by_type.items():
        lines.append(f"| {dtype} | {count} |")

    lines.extend(
        [
            "",
            "## Tasks",
            "| Status | Count |",
            "| :--- | ---: |",
            f"| Completed (Done) | {summary.tasks_completed} |",
            f"| Open (Todo / In Progress / Waiting) | {summary.tasks_open} |",
        ]
    )
    for status, count in summary.tasks_by_status.items():
        lines.append(f"| {status} | {count} |")

    return "\n".join(lines)


class WeekPoint(BaseModel):
    """Outcome numbers for one 7-day week (oldest first in a trend)."""

    model_config = ConfigDict(extra="forbid")

    week_start: str
    week_end: str
    outreach_sent: int
    outreach_target: int
    replies_received: int
    discovery_calls: int
    proposals_sent: int
    deals_won: int
    won_value: float


def compute_weekly_trend(
    weeks: int = 8,
    *,
    as_of: date | str | None = None,
    db_path: str | Path | None = None,
) -> list[WeekPoint]:
    """Week-by-week outcomes for the last `weeks` weeks, ending on as_of (oldest first)."""
    if weeks < 1:
        raise ValueError("weeks must be >= 1")
    end = _resolve_as_of(as_of)
    points: list[WeekPoint] = []
    for offset in range(weeks - 1, -1, -1):
        week_end = end - timedelta(days=7 * offset)
        summary = compute_scorecard(7, as_of=week_end, db_path=db_path)
        points.append(
            WeekPoint(
                week_start=summary.start_date,
                week_end=summary.end_date,
                outreach_sent=summary.outreach_sent,
                outreach_target=summary.outreach_target,
                replies_received=summary.replies_received,
                discovery_calls=summary.discovery_calls,
                proposals_sent=summary.proposals_sent,
                deals_won=summary.deals_won,
                won_value=summary.won_value,
            )
        )
    return points


def format_trend_markdown(points: list[WeekPoint]) -> str:
    lines = [
        "## Weekly Trend",
        "| Week | Outreach (target) | Replies | Discovery | Proposals | Won | Won value |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in points:
        lines.append(
            f"| {p.week_start} → {p.week_end} | {p.outreach_sent} ({p.outreach_target}) | {p.replies_received} | "
            f"{p.discovery_calls} | {p.proposals_sent} | {p.deals_won} | {_money(p.won_value)} |"
        )
    return "\n".join(lines)
