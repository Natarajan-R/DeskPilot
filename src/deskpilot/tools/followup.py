"""Context-aware follow-up: timing rules per interaction context, context inference from
summaries, per-lead interaction profiles, and a deterministic next-action recommendation.

Nothing here calls the LLM. Every recommendation carries a plain-language reason so it can
be checked and overridden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, parse_timestamp, to_local_date
from deskpilot.models import Lead, LeadStage, TouchContext, TouchDirection


@dataclass(frozen=True)
class FollowupRule:
    label: str
    days: int | None  # None = no follow-up scheduled
    next_step: str


# Days are counted from the day of the interaction. When the next move is yours (they asked
# for something), the follow-up is due the same day or soon after; when the ball is in their
# court, it is scheduled for when it makes sense to check back.
FOLLOWUP_RULES: dict[TouchContext, FollowupRule] = {
    TouchContext.ASKED_FOR_DEMO: FollowupRule("Asked for a demo", 0, "Send 2–3 demo slots and a short agenda"),
    TouchContext.ASKED_FOR_PROPOSAL: FollowupRule(
        "Asked for a proposal", 2, "Send the proposal: scope, timeline, price, next step"
    ),
    TouchContext.ASKED_FOR_INFO: FollowupRule(
        "Asked for more information", 0, "Send the requested details or a relevant case study"
    ),
    TouchContext.INTERESTED: FollowupRule("Showed interest", 0, "Propose a 20-minute discovery call"),
    TouchContext.DECIDING_LATER: FollowupRule(
        "Deciding later", 28, "Check back as agreed; ask what has changed"
    ),
    TouchContext.NOT_NOW: FollowupRule("Not now", 60, "Light check-in with something useful, no ask"),
    TouchContext.NOT_INTERESTED: FollowupRule(
        "Not interested", None, "Mark as Lost with the reason, or keep for occasional content"
    ),
    TouchContext.REFERRAL: FollowupRule(
        "Referred me to someone", 1, "Contact the referred person and mention who referred you"
    ),
    TouchContext.MEETING_HELD: FollowupRule(
        "Meeting held", 1, "Send a recap with the agreed next steps"
    ),
    TouchContext.PROPOSAL_SENT: FollowupRule(
        "Proposal sent", 5, "Ask whether the proposal fits; offer a short call"
    ),
    TouchContext.NO_RESPONSE: FollowupRule(
        "No response yet", 7, "Send a short, value-first nudge or try another channel"
    ),
}

CONTEXT_CHOICES: list[tuple[str, str]] = [(ctx.value, rule.label) for ctx, rule in FOLLOWUP_RULES.items()]
AUTO_NEXT_STEPS = frozenset(rule.next_step for rule in FOLLOWUP_RULES.values())

# Unanswered outbound messages after which the recommendation is to pause or switch channel.
MAX_UNANSWERED = 3

_MONTHS = r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|jun(e)?|jul(y)?|aug(ust)?|sep(tember)?|oct(ober)?|nov(ember)?|dec(ember)?"

# Ordered: the first match wins. Patterns are deliberately conservative.
_INBOUND_PATTERNS: list[tuple[TouchContext, re.Pattern[str]]] = [
    (TouchContext.NOT_INTERESTED, re.compile(
        r"\b(not interested|no thanks|no, thanks|unsubscribe|remove me|stop (messaging|contacting)|please don'?t contact)\b", re.I)),
    (TouchContext.ASKED_FOR_DEMO, re.compile(r"\b(demo|walk ?through|show (me|us) (how|the))\b", re.I)),
    (TouchContext.ASKED_FOR_PROPOSAL, re.compile(
        r"\b(proposal|quote|quotation|pricing|price|estimate|sow|statement of work|how much)\b", re.I)),
    (TouchContext.REFERRAL, re.compile(r"\b(talk to|speak (to|with)|reach out to|introduc(e|ing) you|cc'?d|looping in)\b", re.I)),
    (TouchContext.DECIDING_LATER, re.compile(
        rf"\b(next (week|month|quarter|year)"
        rf"|after (the |our |their |this )?({_MONTHS}|holidays?|budget|q[1-4]|new year|year[- ]end|planning|launch|funding|board meeting)"
        rf"|in (a few|\d+|two|three|four|six) (weeks|months)|later this (month|quarter|year)|early next"
        rf"|get back to you|circle back|revisit|reconnect (in|after|later)|touch base (in|after|later)|on hold"
        rf"|(decide|decision) (by|after|in|later))\b", re.I)),
    (TouchContext.NOT_NOW, re.compile(
        r"\b(not now|not (a|the) priority|no budget|busy (right now|at the moment)|bad time|maybe later|not at the moment)\b", re.I)),
    (TouchContext.ASKED_FOR_INFO, re.compile(
        r"\b(send (me |us )?(more|some|the)? ?(info|information|details|deck|case stud(y|ies)|brochure|material)|more details|case stud(y|ies))\b", re.I)),
    (TouchContext.INTERESTED, re.compile(
        r"\b(interested|sounds (good|great|interesting)|let'?s (talk|chat|connect|meet)|happy to (chat|talk|connect)|keen|open to)\b", re.I)),
]
_OUTBOUND_PATTERNS: list[tuple[TouchContext, re.Pattern[str]]] = [
    (TouchContext.PROPOSAL_SENT, re.compile(r"\b(sent|shared|attached|emailed) (the |our |a )?(proposal|quote|sow|estimate)\b", re.I)),
    (TouchContext.MEETING_HELD, re.compile(r"\b(recap|notes from (our|the) (call|meeting)|thanks for (the|your) time)\b", re.I)),
]


def infer_context(direction: TouchDirection | str, summary: str | None, channel: str | None = None) -> TouchContext | None:
    """Guess the interaction context from its summary (None when nothing clearly matches)."""
    text = (summary or "").strip()
    direction = TouchDirection(direction)
    patterns = _INBOUND_PATTERNS if direction == TouchDirection.INBOUND else _OUTBOUND_PATTERNS
    for context, pattern in patterns:
        if text and pattern.search(text):
            return context
    if channel in ("meeting", "call") and direction == TouchDirection.OUTBOUND and text:
        return TouchContext.MEETING_HELD
    return None


def scheduled_followup(context: TouchContext | str | None, touch_day: date) -> tuple[bool, str | None]:
    """(rule applies, next action date) for a context. Rule applies=False means use the defaults."""
    if not context:
        return False, None
    rule = FOLLOWUP_RULES[TouchContext(context)]
    if rule.days is None:
        return True, None
    return True, (touch_day + timedelta(days=rule.days)).isoformat()


class TouchProfile(BaseModel):
    """Summary of a lead's interaction history."""

    model_config = ConfigDict(extra="forbid")

    total: int = 0
    inbound: int = 0
    outbound: int = 0
    meetings: int = 0
    last_direction: str | None = None
    last_at: str | None = None
    last_context: str | None = None
    last_inbound_at: str | None = None
    unanswered_outbound: int = 0  # outbound touches since the last inbound one


def touch_profiles(*, db_path: str | Path | None = None) -> dict[int, TouchProfile]:
    """One pass over all touches, oldest first, building a profile per lead."""
    profiles: dict[int, TouchProfile] = {}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT lead_id, direction, channel, occurred_at, context FROM touches ORDER BY occurred_at, id"
        ).fetchall()
    for row in rows:
        profile = profiles.setdefault(int(row["lead_id"]), TouchProfile())
        profile.total += 1
        if row["channel"] in ("meeting", "call"):
            profile.meetings += 1
        if row["direction"] == "inbound":
            profile.inbound += 1
            profile.last_inbound_at = row["occurred_at"]
            profile.unanswered_outbound = 0
        else:
            profile.outbound += 1
            profile.unanswered_outbound += 1
        profile.last_direction = row["direction"]
        profile.last_at = row["occurred_at"]
        profile.last_context = row["context"]
    return profiles


class Recommendation(BaseModel):
    """A deterministic suggestion for what to do next with a lead, and why."""

    model_config = ConfigDict(extra="forbid")

    action: str
    reason: str
    due: str | None = None
    urgent: bool = False


def recommend_next_action(lead: Lead, profile: TouchProfile | None, as_of: date) -> Recommendation:
    """What to do next with this lead, based on stage, history, context and dates."""
    profile = profile or TouchProfile()
    due = lead.next_action_date
    overdue_days = (as_of - date.fromisoformat(due)).days if due else None

    if lead.stage == LeadStage.CLOSED:
        return Recommendation(action="Deliver and ask for a referral or testimonial", reason="Deal won.")
    if lead.stage == LeadStage.LOST:
        reason = f"Lost: {lead.lost_reason}." if lead.lost_reason else "Marked Lost."
        return Recommendation(action="No action; optional check-in in a few months", reason=reason)
    if profile.total == 0 and not lead.last_contact_at:
        return Recommendation(
            action=lead.next_step or "Send a first, personal message",
            reason="No interaction logged yet.",
            due=due,
            urgent=bool(overdue_days is not None and overdue_days >= 0),
        )
    # A next step you typed yourself always wins over the generic step a context rule suggests.
    own_step = lead.next_step if lead.next_step and lead.next_step not in AUTO_NEXT_STEPS else None
    if profile.last_direction == "inbound":
        rule = FOLLOWUP_RULES.get(TouchContext(profile.last_context)) if profile.last_context else None
        action = own_step or (rule.next_step if rule else "Reply to their message")
        label = f" ({rule.label.lower()})" if rule else ""
        if rule is not None and rule.days is not None and rule.days >= 7 and overdue_days is not None and overdue_days < 0:
            # They asked for time ("decide after Q1", "not now"): wait for the scheduled date.
            return Recommendation(action=action, reason=f"They asked for time{label}; check back on {due}.", due=due)
        return Recommendation(action=action, reason=f"They wrote last{label}; the next move is yours.", due=due, urgent=True)
    if profile.unanswered_outbound >= MAX_UNANSWERED:
        return Recommendation(
            action="Pause, or try a different channel with a useful resource",
            reason=f"{profile.unanswered_outbound} messages in a row without a reply.",
            due=due,
        )
    if profile.last_context:
        rule = FOLLOWUP_RULES.get(TouchContext(profile.last_context))
        if rule is not None:
            when = "now" if overdue_days is not None and overdue_days >= 0 else (f"on {due}" if due else "when ready")
            return Recommendation(
                action=own_step or rule.next_step,
                reason=f"Last interaction: {rule.label.lower()}; follow up {when}.",
                due=due,
                urgent=bool(overdue_days is not None and overdue_days >= 0),
            )
    if lead.stage == LeadStage.PROPOSAL and profile.last_at:
        last_day = to_local_date(profile.last_at)
        if last_day is not None and (as_of - last_day).days >= 7:
            return Recommendation(
                action="Ask for a decision on the proposal",
                reason=f"Proposal stage with no contact for {(as_of - last_day).days} days.",
                due=due,
                urgent=True,
            )
    if overdue_days is not None and overdue_days > 0:
        return Recommendation(
            action=lead.next_step or "Follow up",
            reason=f"Follow-up is {overdue_days} day{'s' if overdue_days != 1 else ''} overdue.",
            due=due,
            urgent=True,
        )
    if overdue_days == 0:
        return Recommendation(action=lead.next_step or "Follow up", reason="Follow-up due today.", due=due, urgent=True)
    if due:
        return Recommendation(
            action=lead.next_step or "Wait for a reply",
            reason=f"Waiting; next follow-up on {due}.",
            due=due,
        )
    last = parse_timestamp(lead.last_contact_at)
    return Recommendation(
        action=lead.next_step or "Schedule the next follow-up",
        reason="No follow-up date set" + (" since the last contact." if last else "."),
    )
