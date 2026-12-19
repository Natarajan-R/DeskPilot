"""Conversion funnel, win rate, deal size, sales cycle, revenue by source and lost reasons.

Every rate is returned with its numerator and denominator so the UI can say exactly what it
was computed over. "Reached a stage" is taken from the audit log (every stage change is
recorded), so a lead that went Discovery → Lost still counts as having reached Discovery.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, to_local_date
from deskpilot.models import LeadStage

FUNNEL_STAGES = ["Connected", "Replied", "Discovery", "Proposal", "Closed"]
STAGE_RANK = {name: index for index, name in enumerate(FUNNEL_STAGES)}


class Rate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def describe(self) -> str:
        if not self.denominator:
            return "n/a (0 so far)"
        return f"{self.value:.0%} ({self.numerator} of {self.denominator})"


class FunnelStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    reached: int
    conversion_to_next: Rate | None = None


class SourceRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    leads: int = 0
    won: int = 0
    lost: int = 0
    won_value: float = 0.0
    open_pipeline: float = 0.0

    @property
    def win_rate(self) -> Rate:
        return Rate(numerator=self.won, denominator=self.won + self.lost)


class FunnelReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_leads: int
    steps: list[FunnelStep]
    win_rate: Rate
    won_count: int
    won_value: float
    average_deal_value: float | None
    deals_with_value: int
    average_cycle_days: float | None
    cycle_samples: int
    by_source: list[SourceRow]
    lost_reasons: list[tuple[str, int]]
    lost_without_reason: int


def highest_stage_reached(*, db_path: str | Path | None = None) -> dict[int, int]:
    """{lead_id: highest funnel rank ever reached} from current stages plus the audit log."""
    reached: dict[int, int] = {}
    with get_connection(db_path) as conn:
        for row in conn.execute("SELECT id, stage FROM leads"):
            reached[int(row["id"])] = STAGE_RANK.get(row["stage"], 0)
        for row in conn.execute(
            "SELECT action, payload_json FROM audit_log WHERE action IN ('lead.update_stage', 'lead.add')"
        ):
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                continue
            lead_id = payload.get("lead_id")
            if lead_id is None or int(lead_id) not in reached:
                continue
            stages = [payload.get("from_stage"), payload.get("to_stage"), payload.get("stage")]
            for stage in stages:
                if stage in STAGE_RANK:
                    reached[int(lead_id)] = max(reached[int(lead_id)], STAGE_RANK[stage])
    return reached


def _closed_dates(conn: Any) -> dict[int, date]:
    """First date each lead moved to Closed, from the audit log."""
    closed: dict[int, date] = {}
    for row in conn.execute(
        "SELECT created_at, payload_json FROM audit_log WHERE action = 'lead.update_stage' ORDER BY id"
    ):
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except json.JSONDecodeError:
            continue
        if payload.get("to_stage") != "Closed" or payload.get("lead_id") is None:
            continue
        lead_id = int(payload["lead_id"])
        day = to_local_date(row["created_at"])
        if lead_id not in closed and day is not None:
            closed[lead_id] = day
    return closed


def compute_funnel(*, db_path: str | Path | None = None) -> FunnelReport:
    """All-time funnel and outcome analytics."""
    reached = highest_stage_reached(db_path=db_path)
    with get_connection(db_path) as conn:
        leads = conn.execute(
            "SELECT id, stage, source, deal_value, created_at, lost_reason FROM leads"
        ).fetchall()
        closed_dates = _closed_dates(conn)

    steps: list[FunnelStep] = []
    counts = [sum(1 for rank in reached.values() if rank >= index) for index in range(len(FUNNEL_STAGES))]
    for index, stage in enumerate(FUNNEL_STAGES):
        conversion = (
            Rate(numerator=counts[index + 1], denominator=counts[index]) if index + 1 < len(FUNNEL_STAGES) else None
        )
        steps.append(FunnelStep(stage=stage, reached=counts[index], conversion_to_next=conversion))

    won = [row for row in leads if row["stage"] == LeadStage.CLOSED.value]
    lost = [row for row in leads if row["stage"] == LeadStage.LOST.value]
    won_values = [float(row["deal_value"]) for row in won if row["deal_value"] is not None]

    cycles: list[int] = []
    for row in won:
        created_day = to_local_date(row["created_at"])
        closed_day = closed_dates.get(int(row["id"]))
        if created_day is not None and closed_day is not None:
            cycles.append(max(0, (closed_day - created_day).days))

    sources: dict[str, SourceRow] = {}
    for row in leads:
        name = (row["source"] or "").strip() or "(No source)"
        key = name.lower()
        entry = sources.setdefault(key, SourceRow(source=name))
        entry.leads += 1
        value = float(row["deal_value"] or 0)
        if row["stage"] == "Closed":
            entry.won += 1
            entry.won_value += value
        elif row["stage"] == "Lost":
            entry.lost += 1
        else:
            entry.open_pipeline += value
    by_source = sorted(sources.values(), key=lambda s: (-s.won_value, -s.won, -s.open_pipeline, -s.leads, s.source))

    reasons: dict[str, int] = {}
    without_reason = 0
    for row in lost:
        reason = (row["lost_reason"] or "").strip()
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            without_reason += 1

    return FunnelReport(
        total_leads=len(leads),
        steps=steps,
        win_rate=Rate(numerator=len(won), denominator=len(won) + len(lost)),
        won_count=len(won),
        won_value=sum(won_values),
        average_deal_value=(sum(won_values) / len(won_values)) if won_values else None,
        deals_with_value=len(won_values),
        average_cycle_days=(sum(cycles) / len(cycles)) if cycles else None,
        cycle_samples=len(cycles),
        by_source=by_source,
        lost_reasons=sorted(reasons.items(), key=lambda item: (-item[1], item[0])),
        lost_without_reason=without_reason,
    )


def format_funnel_markdown(report: FunnelReport) -> str:
    lines = ["## Conversion funnel (all time)", ""]
    lines.append("| Stage | Reached | Converted to next |")
    lines.append("| :--- | ---: | :--- |")
    for step in report.steps:
        lines.append(f"| {step.stage} | {step.reached} | {step.conversion_to_next.describe() if step.conversion_to_next else '—'} |")
    lines.append("")
    lines.append(f"- Win rate (won ÷ decided): {report.win_rate.describe()}")
    avg = f"{report.average_deal_value:,.0f} (over {report.deals_with_value} won deals with a value)" if report.average_deal_value is not None else "n/a"
    lines.append(f"- Average won deal: {avg}")
    cycle = f"{report.average_cycle_days:.0f} days (over {report.cycle_samples} won deals)" if report.average_cycle_days is not None else "n/a"
    lines.append(f"- Average sales cycle (added → won): {cycle}")
    lines.append("")
    lines.append("### Revenue by source")
    lines.append("| Source | Leads | Won | Lost | Win rate | Won value | Open pipeline |")
    lines.append("| :--- | ---: | ---: | ---: | :--- | ---: | ---: |")
    for row in report.by_source:
        lines.append(
            f"| {row.source} | {row.leads} | {row.won} | {row.lost} | {row.win_rate.describe()} | {row.won_value:,.0f} | {row.open_pipeline:,.0f} |"
        )
    lines.append("")
    lines.append("### Lost reasons")
    if report.lost_reasons or report.lost_without_reason:
        for reason, count in report.lost_reasons:
            lines.append(f"- {reason}: {count}")
        if report.lost_without_reason:
            lines.append(f"- (no reason recorded): {report.lost_without_reason}")
    else:
        lines.append("- None lost yet.")
    return "\n".join(lines)
