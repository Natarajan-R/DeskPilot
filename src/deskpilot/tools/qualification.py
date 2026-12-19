"""Explainable lead qualification.

Five factors, each scored 0 (no), 1 (partly) or 2 (strong):

* company fit, problem fit, decision authority and opportunity are set by you on the lead;
* engagement is computed from the interaction history.

The score is the sum × 10 (0–100). Unknown factors count as 0 and are listed, so the score
always says what it is missing. Each lead lands in one bucket: Focus now, Awaiting reply,
Nurture, Deprioritise (or Closed).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deskpilot.db import to_local_date, today_local
from deskpilot.models import ACTIVE_STAGES, Lead
from deskpilot.tools.followup import TouchProfile, touch_profiles

FACTORS: list[tuple[str, str, str]] = [
    # (field, label, question to ask when unknown)
    ("fit_company", "Company fit", "Is this the kind of company you serve best (size, sector, tech)?"),
    ("fit_problem", "Problem fit", "Do they have a problem you solve, and is it costing them now?"),
    ("fit_authority", "Decision authority", "Can this person decide or sign, or who else is involved?"),
    ("fit_opportunity", "Opportunity", "Is there budget and a timeline, and how big is the deal?"),
]
LEVEL_LABELS = {0: "No", 1: "Partly", 2: "Strong"}

BUCKETS = ("Focus now", "Awaiting reply", "Nurture", "Deprioritise", "Closed")


def resolve_bucket(text: str | None) -> str | None:
    """Map user input such as 'focus', 'FOCUS NOW' or 'deprioritize' to a bucket name, else None."""
    key = " ".join((text or "").lower().replace("-", " ").replace("_", " ").split()).replace("ize", "ise")
    if not key:
        return None
    for name in BUCKETS:
        lowered = name.lower()
        if key == lowered or key == lowered.split()[0]:
            return name
    return None
FOCUS_SCORE = 60
DEPRIORITISE_SCORE = 30
# A lead whose next follow-up is more than this many days away is "parked" in Nurture.
PARKED_AFTER_DAYS = 7
RECENT_REPLY_DAYS = 14


class Factor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    value: int | None
    computed: bool = False
    detail: str

    @property
    def level(self) -> str:
        return "Unknown" if self.value is None else LEVEL_LABELS[self.value]


class Qualification(BaseModel):
    """A lead's score, bucket and the reasons behind them."""

    model_config = ConfigDict(extra="forbid")

    lead_id: int
    score: int
    bucket: str
    factors: list[Factor]
    reasons: list[str]
    unknown: list[str]
    questions: list[str]


def engagement_factor(profile: TouchProfile | None, as_of: date) -> Factor:
    profile = profile or TouchProfile()
    recent = False
    if profile.last_inbound_at:
        day = to_local_date(profile.last_inbound_at)
        recent = day is not None and (as_of - day).days <= RECENT_REPLY_DAYS
    if profile.inbound >= 2 or profile.meetings >= 1 or (profile.inbound >= 1 and recent):
        value, detail = 2, (
            f"{profile.inbound} repl{'y' if profile.inbound == 1 else 'ies'}"
            + (f", {profile.meetings} call/meeting" if profile.meetings else "")
            + (" (recent)" if recent else "")
        )
    elif profile.inbound == 1:
        value, detail = 1, "1 reply, not recent"
    else:
        value = 0
        detail = (
            f"No reply to {profile.outbound} message{'s' if profile.outbound != 1 else ''}"
            if profile.outbound
            else "No interaction yet"
        )
    return Factor(key="engagement", label="Engagement", value=value, computed=True, detail=detail)


def qualify(lead: Lead, profile: TouchProfile | None, as_of: date | None = None) -> Qualification:
    """Score and bucket one lead, with reasons."""
    day = as_of or today_local()
    factors: list[Factor] = []
    for key, label, _question in FACTORS:
        value = getattr(lead, key)
        factors.append(
            Factor(key=key, label=label, value=value, detail=LEVEL_LABELS[value] if value is not None else "Not assessed")
        )
    engagement = engagement_factor(profile, day)
    factors.append(engagement)

    score = sum((f.value or 0) for f in factors) * 10
    unknown = [f.label for f in factors if f.value is None]
    questions = [question for key, _label, question in FACTORS if getattr(lead, key) is None]
    reasons = [f"{f.label}: {f.level.lower()}" + (f" — {f.detail}" if f.computed else "") for f in factors if f.value is not None]

    profile = profile or TouchProfile()
    explicit_no = [f.label for f in factors if not f.computed and f.value == 0]
    known = len(factors) - len(unknown)
    due_today = bool(lead.next_action_date and lead.next_action_date <= day.isoformat())
    waiting = profile.last_direction == "outbound" and not due_today
    # A follow-up scheduled well ahead (e.g. "decide after Q1") parks the lead until then.
    parked = bool(
        lead.next_action_date
        and lead.next_action_date > (day + timedelta(days=PARKED_AFTER_DAYS)).isoformat()
    )

    if lead.stage.value not in ACTIVE_STAGES:
        bucket = "Closed"
        reasons.insert(0, f"Stage is {lead.stage.value}")
    elif lead.fit_company == 0 or lead.fit_problem == 0:
        bucket = "Deprioritise"
        reasons.insert(0, "Marked as no fit: " + ", ".join(explicit_no))
    elif score < DEPRIORITISE_SCORE and known >= 4:
        bucket = "Deprioritise"
        reasons.insert(0, f"Low score with most factors assessed ({score}/100)")
    elif waiting and profile.unanswered_outbound > 0:
        bucket = "Awaiting reply"
        reasons.insert(0, "Waiting for their reply" + (f"; follow up on {lead.next_action_date}" if lead.next_action_date else ""))
    elif parked:
        bucket = "Nurture"
        reasons.insert(0, f"Parked until {lead.next_action_date} (score {score}/100)")
    elif score >= FOCUS_SCORE or (score >= 40 and (engagement.value == 2 or due_today)):
        bucket = "Focus now"
        reasons.insert(0, f"Score {score}/100" + (" with active engagement" if engagement.value == 2 else ""))
    else:
        bucket = "Nurture"
        reasons.insert(0, f"Score {score}/100" + (f"; unknown: {', '.join(unknown)}" if unknown else ""))

    return Qualification(
        lead_id=lead.id or 0,
        score=score,
        bucket=bucket,
        factors=factors,
        reasons=reasons,
        unknown=unknown,
        questions=questions,
    )


def qualify_leads(
    leads: list[Lead],
    *,
    as_of: date | None = None,
    profiles: dict[int, TouchProfile] | None = None,
    db_path: str | Path | None = None,
) -> dict[int, Qualification]:
    """Qualify many leads with one pass over the touches."""
    profiles = profiles if profiles is not None else touch_profiles(db_path=db_path)
    day = as_of or today_local()
    return {lead.id: qualify(lead, profiles.get(lead.id), day) for lead in leads if lead.id is not None}
