"""Campaigns: named outreach efforts that leads belong to, with per-campaign results."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import Campaign, Offer


class CampaignMetrics(BaseModel):
    """Results for one campaign. Every rate states its denominator."""

    model_config = ConfigDict(extra="forbid")

    campaign: Campaign | None  # None = leads without a campaign
    leads: int = 0
    contacted: int = 0  # leads with at least one outbound touch
    replied: int = 0  # contacted leads with at least one inbound touch
    qualified: int = 0  # bucket "Focus now" or reached Discovery or later
    opportunities: int = 0  # reached Proposal or later
    won: int = 0
    lost: int = 0
    won_value: float = 0.0
    open_pipeline: float = 0.0

    @property
    def label(self) -> str:
        return self.campaign.name if self.campaign else "(No campaign)"

    @property
    def reply_rate(self) -> float | None:
        return self.replied / self.contacted if self.contacted else None

    @property
    def win_rate(self) -> float | None:
        decided = self.won + self.lost
        return self.won / decided if decided else None


def _row_to_campaign(row: sqlite3.Row) -> Campaign:
    return Campaign(
        id=row["id"],
        name=row["name"],
        channel=row["channel"],
        offer=Offer(row["offer"]) if row["offer"] else None,
        start_date=row["start_date"],
        end_date=row["end_date"],
        notes=row["notes"],
        created_at=row["created_at"],
    )


def _clean(campaign: Campaign) -> Campaign:
    data = campaign.model_dump()
    for key in ("channel", "notes", "start_date", "end_date"):
        if isinstance(data.get(key), str):
            data[key] = data[key].strip() or None
    validated = Campaign.model_validate(data)
    if validated.start_date and validated.end_date and validated.end_date < validated.start_date:
        raise ValueError("Campaign end date is before its start date.")
    return validated


def add_campaign(campaign: Campaign, *, db_path: str | Path | None = None) -> Campaign:
    """Create a campaign. Names are unique, ignoring case."""
    validated = _clean(campaign)
    with get_connection(db_path) as conn:
        clash = conn.execute("SELECT id FROM campaigns WHERE name = ? COLLATE NOCASE", (validated.name,)).fetchone()
        if clash is not None:
            raise ValueError(f"A campaign named {validated.name!r} already exists (#{clash['id']}).")
        cursor = conn.execute(
            """
            INSERT INTO campaigns (name, channel, offer, start_date, end_date, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.name,
                validated.channel,
                validated.offer.value if validated.offer else None,
                validated.start_date,
                validated.end_date,
                validated.notes,
                utc_now_iso(),
            ),
        )
        campaign_id = int(cursor.lastrowid)
        write_audit_log(conn, "campaign.add", {"campaign_id": campaign_id, "name": validated.name})
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    return _row_to_campaign(row)


def get_campaign(campaign_id: int, *, db_path: str | Path | None = None) -> Campaign | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    return _row_to_campaign(row) if row else None


def find_campaign_by_name(name: str, *, db_path: str | Path | None = None) -> Campaign | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM campaigns WHERE name = ? COLLATE NOCASE", ((name or "").strip(),)
        ).fetchone()
    return _row_to_campaign(row) if row else None


def get_or_create_campaign_id(conn: sqlite3.Connection, name: str) -> int | None:
    """Inside an open transaction: the id of the campaign with this name, creating it if needed."""
    cleaned = (name or "").strip()
    if not cleaned:
        return None
    row = conn.execute("SELECT id FROM campaigns WHERE name = ? COLLATE NOCASE", (cleaned,)).fetchone()
    if row is not None:
        return int(row["id"])
    Campaign(name=cleaned)  # validates length
    cursor = conn.execute(
        "INSERT INTO campaigns (name, created_at) VALUES (?, ?)", (cleaned, utc_now_iso())
    )
    campaign_id = int(cursor.lastrowid)
    write_audit_log(conn, "campaign.add", {"campaign_id": campaign_id, "name": cleaned, "via": "import"})
    return campaign_id


def list_campaigns(*, db_path: str | Path | None = None) -> list[Campaign]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM campaigns ORDER BY coalesce(start_date, substr(created_at, 1, 10)) DESC, id DESC"
        ).fetchall()
    return [_row_to_campaign(row) for row in rows]


def update_campaign(campaign_id: int, campaign: Campaign, *, db_path: str | Path | None = None) -> Campaign:
    validated = _clean(campaign)
    with get_connection(db_path) as conn:
        if conn.execute("SELECT 1 FROM campaigns WHERE id = ?", (campaign_id,)).fetchone() is None:
            raise LookupError(f"Campaign {campaign_id} not found")
        clash = conn.execute(
            "SELECT id FROM campaigns WHERE name = ? COLLATE NOCASE AND id != ?", (validated.name, campaign_id)
        ).fetchone()
        if clash is not None:
            raise ValueError(f"A campaign named {validated.name!r} already exists (#{clash['id']}).")
        conn.execute(
            """
            UPDATE campaigns SET name = ?, channel = ?, offer = ?, start_date = ?, end_date = ?, notes = ?
            WHERE id = ?
            """,
            (
                validated.name,
                validated.channel,
                validated.offer.value if validated.offer else None,
                validated.start_date,
                validated.end_date,
                validated.notes,
                campaign_id,
            ),
        )
        write_audit_log(conn, "campaign.update", {"campaign_id": campaign_id, "name": validated.name})
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    return _row_to_campaign(row)


def delete_campaign(campaign_id: int, *, db_path: str | Path | None = None) -> int:
    """Delete a campaign; its leads stay, without a campaign. Returns how many leads were detached."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if row is None:
            raise LookupError(f"Campaign {campaign_id} not found")
        detached = int(
            conn.execute("UPDATE leads SET campaign_id = NULL WHERE campaign_id = ?", (campaign_id,)).rowcount
        )
        conn.execute("DELETE FROM campaigns WHERE id = ?", (campaign_id,))
        write_audit_log(
            conn, "campaign.delete", {"campaign_id": campaign_id, "name": row["name"], "detached_leads": detached}
        )
    return detached


def campaign_metrics(*, db_path: str | Path | None = None, include_unassigned: bool = True) -> list[CampaignMetrics]:
    """Per-campaign funnel: leads, contacted, replied, qualified, opportunities, won/lost, value."""
    from deskpilot.tools.analytics import highest_stage_reached
    from deskpilot.tools.crm import list_leads
    from deskpilot.tools.followup import touch_profiles
    from deskpilot.tools.qualification import qualify_leads

    campaigns = {c.id: c for c in list_campaigns(db_path=db_path)}
    leads = list_leads(db_path=db_path)
    reached = highest_stage_reached(db_path=db_path)
    profiles = touch_profiles(db_path=db_path)
    qualifications = qualify_leads(leads, profiles=profiles, db_path=db_path)

    buckets: dict[int | None, CampaignMetrics] = {
        cid: CampaignMetrics(campaign=campaign) for cid, campaign in campaigns.items()
    }
    for lead in leads:
        key: Any = lead.campaign_id if lead.campaign_id in campaigns else None
        if key is None and not include_unassigned:
            continue
        metrics = buckets.setdefault(key, CampaignMetrics(campaign=None))
        metrics.leads += 1
        profile = profiles.get(lead.id or 0)
        if profile is not None and profile.outbound:
            metrics.contacted += 1
            if profile.inbound:
                metrics.replied += 1
        rank = reached.get(lead.id or 0, 0)
        qualification = qualifications.get(lead.id or 0)
        if rank >= 2 or (qualification is not None and qualification.bucket == "Focus now"):
            metrics.qualified += 1
        if rank >= 3:
            metrics.opportunities += 1
        if lead.stage.value == "Closed":
            metrics.won += 1
            metrics.won_value += lead.deal_value or 0
        elif lead.stage.value == "Lost":
            metrics.lost += 1
        else:
            metrics.open_pipeline += lead.deal_value or 0

    ordered = [buckets[cid] for cid in campaigns]
    if None in buckets and buckets[None].leads:
        ordered.append(buckets[None])
    return ordered
