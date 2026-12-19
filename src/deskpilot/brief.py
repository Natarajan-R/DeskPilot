"""Daily Sales Morning Brief generator with optional local RAG grounding."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.calendar_ics import CalendarEvent, format_event_time, load_calendar_events
from deskpilot.db import to_local_date, today_local
from deskpilot.llm import LLMClient, LocalLLMClient, fence, with_untrusted_rule
from deskpilot.memory import load_memory
from deskpilot.models import (
    ACTIVE_STAGES,
    Draft,
    DraftStatus,
    DraftType,
    Lead,
    LeadStage,
    Task,
    TaskStatus,
    Touch,
)
from deskpilot.tools import (
    create_draft,
    list_due_followups,
    list_leads,
    list_pending_drafts,
    list_tasks,
    list_touches,
    search_local_docs,
)
from deskpilot.tools.crm import find_leads_by_emails
from deskpilot.tools.drafts import find_pending_draft
from deskpilot.tools.followup import Recommendation, recommend_next_action, touch_profiles
from deskpilot.tools.qualification import qualify_leads

DEFAULT_STALE_DAYS = 5
FOCUS_LIMIT = 5
DEFAULT_RAG_QUERY = "outreach discovery follow-up"
DEFAULT_RAG_TOP_K = 2

_BRIEF_SYSTEM_PROMPT = (
    "You are DeskPilot, a local-first sales chief of staff. "
    "Produce a crisp, actionable Daily Sales Morning Brief in Markdown grounded strictly "
    "in the provided calendar events, CRM state, tasks, drafts, memory rules, and local document excerpts. "
    "Sequence outreach and tasks around today's meetings. "
    "Use the exact weekday and date provided—do not alter or guess the weekday. "
    "Never invent contacts, metrics, or citations. Never suggest auto-sending messages."
)

_DRAFT_SYSTEM_PROMPT = (
    "You are DeskPilot, a concise sales outreach drafter. "
    "Write one short, plain, low-friction follow-up message grounded strictly in the "
    "provided lead details, memory rules, and local document excerpts. "
    "Output only the message body with no surrounding commentary."
)


class MeetingPrep(BaseModel):
    """A meeting today with someone already in the CRM, plus their context."""

    model_config = ConfigDict(extra="forbid")

    event: CalendarEvent
    lead: Lead
    recent_touches: list[Touch] = Field(default_factory=list)


class FocusItem(BaseModel):
    """A high-priority lead for today, with why it ranks and what to do."""

    model_config = ConfigDict(extra="forbid")

    lead: Lead
    score: int
    reasons: list[str]
    recommendation: Recommendation


class MorningBriefResult(BaseModel):
    """Structured result returned by generate_morning_brief."""

    model_config = ConfigDict(extra="forbid")

    as_of: str
    markdown: str
    used_llm: bool
    calendar_events: list[CalendarEvent] = Field(default_factory=list)
    meeting_prep: list[MeetingPrep] = Field(default_factory=list)
    due_followups: list[Lead] = Field(default_factory=list)
    stale_leads: list[Lead] = Field(default_factory=list)
    focus: list[FocusItem] = Field(default_factory=list)
    recommendations: dict[int, Recommendation] = Field(default_factory=dict)
    open_tasks: list[Task] = Field(default_factory=list)
    pending_drafts: list[Draft] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    saved_draft: Draft | None = None
    draft_skipped_reason: str | None = None


def _parse_iso_to_date(value: str | None) -> date | None:
    """Local calendar date of a stored ISO date/datetime."""
    return to_local_date(value)


def _resolve_as_of(as_of: date | str | None) -> date:
    if as_of is None:
        return today_local()
    if isinstance(as_of, date):
        return as_of
    return date.fromisoformat(as_of)


def find_stale_leads(
    *,
    as_of: date | str | None = None,
    stale_days: int = DEFAULT_STALE_DAYS,
    db_path: str | Path | None = None,
) -> list[Lead]:
    """Return active leads going quiet: no contact in stale_days+ and no follow-up scheduled.

    Leads with a next_action_date are excluded: due/overdue ones already appear under Due
    Follow-Ups and future ones are deliberately scheduled. Contact age uses last_contact_at
    (updated automatically by logged touches and Mark Sent), falling back to created_at.
    """
    if stale_days < 0:
        raise ValueError("stale_days must be >= 0")

    cutoff = _resolve_as_of(as_of)
    all_leads = list_leads(db_path=db_path)
    stale: list[tuple[date, int, Lead]] = []

    for lead in all_leads:
        if lead.stage in (LeadStage.CLOSED, LeadStage.LOST):
            continue
        if lead.next_action_date:
            continue
        ref_date = _parse_iso_to_date(lead.last_contact_at) or _parse_iso_to_date(lead.created_at)
        if ref_date is None:
            continue
        if (cutoff - ref_date).days >= stale_days:
            stale.append((ref_date, lead.id or 0, lead))

    stale.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in stale]


def build_meeting_prep(
    events: list[CalendarEvent], *, db_path: str | Path | None = None
) -> list[MeetingPrep]:
    """Match today's meeting attendees to existing leads (by email) and attach their history."""
    emails = [a.email for event in events for a in event.attendees]
    by_email = find_leads_by_emails(emails, db_path=db_path)
    prep: list[MeetingPrep] = []
    for event in events:
        seen: set[int] = set()
        for attendee in event.attendees:
            lead = by_email.get(attendee.email.strip().lower())
            if lead is None or lead.id is None or lead.id in seen:
                continue
            seen.add(lead.id)
            prep.append(
                MeetingPrep(event=event, lead=lead, recent_touches=list_touches(lead.id, limit=3, db_path=db_path))
            )
    return prep


def _pick_rag_query(
    due_followups: list[Lead],
    stale_leads: list[Lead],
    rag_query: str | None,
) -> str:
    if rag_query and rag_query.strip():
        return rag_query.strip()
    for lead in due_followups:
        if lead.pain_point and lead.pain_point.strip():
            return lead.pain_point.strip()
    for lead in stale_leads:
        if lead.pain_point and lead.pain_point.strip():
            return lead.pain_point.strip()
    return DEFAULT_RAG_QUERY


def _format_lead_line(lead: Lead) -> str:
    company = f" ({lead.company})" if lead.company else ""
    parts = [f"#{lead.id} {lead.name}{company}", lead.stage.value]
    if lead.next_action_date:
        parts.append(f"next: {lead.next_action_date}")
    if lead.last_contact_at:
        parts.append(f"last: {lead.last_contact_at}")
    if lead.pain_point:
        parts.append(f"pain: {lead.pain_point}")
    if lead.next_step:
        parts.append(f"next step: {lead.next_step}")
    return "- " + " | ".join(parts)


def _format_citation_line(citation: dict[str, Any]) -> str:
    label = citation.get("title") or Path(str(citation["file_path"])).name
    page = f" p.{citation['page_number']}" if citation.get("page_number") is not None else ""
    return f"- {label}{page} ({citation['file_path']}): {citation['snippet']}"


def _format_touch_line(touch: Any) -> str:
    when = to_local_date(touch.occurred_at)
    arrow = "→ sent" if touch.direction.value == "outbound" else "← received"
    summary = f": {touch.summary}" if touch.summary else ""
    return f"- {when} {arrow} via {touch.channel.value}{summary}"


def _pick_draft_target(
    due_followups: list[Lead],
    stale_leads: list[Lead],
    *,
    db_path: str | Path | None,
) -> tuple[Lead | None, str | None]:
    """Choose the first due/stale lead without an unsent draft; avoid duplicate drafts.

    Returns (lead_or_None, skipped_reason). A None lead with no reason means a general post.
    """
    candidates = [*due_followups, *[lead for lead in stale_leads if lead not in due_followups]]
    for lead in candidates:
        if lead.id is not None and find_pending_draft(lead.id, db_path=db_path) is None:
            return lead, None
    if candidates:
        return None, (
            "Every due/stale lead already has an unsent draft; review /drafts before queuing more."
        )
    existing = find_pending_draft(None, draft_type=DraftType.LINKEDIN_POST, db_path=db_path)
    if existing is not None:
        return None, f"A general post draft (#{existing.id}) is already awaiting review."
    return None, None


def _render_deterministic_brief(
    *,
    formatted_date: str,
    calendar_events: list[CalendarEvent],
    meeting_prep: list[MeetingPrep] | None = None,
    due_followups: list[Lead],
    stale_leads: list[Lead],
    open_tasks: list[Task],
    pending_drafts: list[Draft],
    citations: list[dict[str, Any]],
    stale_days: int,
    memory_text: str,
    focus: list[FocusItem] | None = None,
    recommendations: dict[int, Recommendation] | None = None,
) -> str:
    recommendations = recommendations or {}

    def with_action(lead: Lead) -> list[str]:
        out = [_format_lead_line(lead)]
        rec = recommendations.get(lead.id or 0)
        if rec is not None:
            out.append(f"  - do: {rec.action} ({rec.reason})")
        return out

    lines: list[str] = [f"# Daily Sales Morning Brief — {formatted_date}", ""]

    lines.append(f"## Today's Calendar ({len(calendar_events)})")
    if calendar_events:
        for event in calendar_events:
            time_label = format_event_time(event)
            location = f" | {event.location}" if event.location else ""
            lines.append(f"- {time_label} — {event.summary}{location}")
    else:
        lines.append("- No events scheduled.")
    lines.append("")

    if meeting_prep:
        lines.append(f"## Meeting Prep — People Already in Your CRM ({len(meeting_prep)})")
        for item in meeting_prep:
            lines.append(f"### {format_event_time(item.event)} — {item.event.summary}")
            lines.append(_format_lead_line(item.lead))
            if item.lead.notes:
                lines.append(f"  - notes: {item.lead.notes.splitlines()[0][:200]}")
            for touch in item.recent_touches:
                lines.append("  " + _format_touch_line(touch))
            if not item.recent_touches:
                lines.append("  - No interactions logged yet.")
        lines.append("")

    lines.append(f"## Focus Now — Highest-Priority Leads ({len(focus or [])})")
    if focus:
        for item in focus:
            lines.append(f"- #{item.lead.id} {item.lead.name}" + (f" ({item.lead.company})" if item.lead.company else "")
                         + f" | score {item.score}/100 | {'; '.join(item.reasons[:2])}")
            lines.append(f"  - do: {item.recommendation.action} ({item.recommendation.reason})")
    else:
        lines.append("- No lead is in the Focus bucket yet. Qualify your active leads on their lead pages.")
    lines.append("")

    lines.append(f"## Due Follow-Ups ({len(due_followups)})")
    if due_followups:
        for lead in due_followups:
            lines.extend(with_action(lead))
    else:
        lines.append("- None due.")
    lines.append("")

    lines.append(f"## Stale Leads — {stale_days}+ Days, No Follow-Up Scheduled ({len(stale_leads)})")
    if stale_leads:
        for lead in stale_leads:
            lines.extend(with_action(lead))
    else:
        lines.append("- None stale.")
    lines.append("")

    lines.append(f"## Open Tasks ({len(open_tasks)})")
    if open_tasks:
        for task in open_tasks:
            goal = f" | goal: {task.goal}" if task.goal else ""
            due = f" | due: {task.due_date}" if task.due_date else ""
            lines.append(
                f"- #{task.id} {task.title} | {task.priority.value} | {task.status.value}{goal}{due}"
            )
    else:
        lines.append("- None open.")
    lines.append("")

    lines.append(f"## Pending Drafts Awaiting Approval ({len(pending_drafts)})")
    if pending_drafts:
        for draft in pending_drafts:
            lead_ref = f"lead #{draft.lead_id}" if draft.lead_id is not None else "general"
            subject = f" | {draft.subject}" if draft.subject else ""
            lines.append(f"- #{draft.id} [{draft.draft_type.value}] ({lead_ref}){subject}")
    else:
        lines.append("- None pending.")
    lines.append("")

    lines.append(f"## Local Knowledge Excerpts ({len(citations)})")
    if citations:
        lines.extend(_format_citation_line(item) for item in citations)
    else:
        lines.append("- No matching local excerpts found.")

    if memory_text:
        lines.extend(["", "## Memory Loaded", "- Active rules and goals loaded from memory.md."])

    return "\n".join(lines)


def _build_draft(
    *,
    target_lead: Lead | None,
    citations: list[dict[str, Any]],
    memory_text: str,
    use_llm: bool,
    llm_client: LLMClient | None,
    history_lines: list[str] | None = None,
) -> Draft:
    citations_json = json.dumps(citations, ensure_ascii=False) if citations else None

    if target_lead is not None:
        draft_type = DraftType.FOLLOW_UP
        subject = f"Quick follow-up — {target_lead.company or target_lead.name}"
        first_name = target_lead.name.split()[0]
        pain = target_lead.pain_point or "your current priorities"
        fallback_body = (
            f"Hi {first_name}, checking back in on {pain}. "
            "Happy to share a short note or walk through next steps if it's still on your radar."
        )
        lead_context = _format_lead_line(target_lead)
    else:
        draft_type = DraftType.LINKEDIN_POST
        subject = "Daily sales insight"
        fallback_body = (
            "Short note on focusing daily outreach around overdue follow-ups and real pain points "
            "before starting cold volume."
        )
        lead_context = "No specific due or stale lead available; write a concise outreach/content draft."

    if use_llm and llm_client is not None:
        citation_block = "\n".join(_format_citation_line(item) for item in citations)
        user_prompt = (
            f"Memory rules (from the founder, trusted):\n{memory_text or 'None'}\n\n"
            f"Target:\n{fence('lead record', lead_context)}\n\n"
            f"Recent interaction history (newest first):\n{fence('interaction history', chr(10).join(history_lines or []))}\n\n"
            f"Local excerpts:\n{fence('knowledge base', citation_block)}\n\n"
            "Draft one concise message body:"
        )
        body = llm_client.generate(with_untrusted_rule(_DRAFT_SYSTEM_PROMPT), user_prompt, temperature=0.3)
    else:
        if citations:
            source_labels = ", ".join(
                f"{item.get('title') or Path(str(item['file_path'])).name}"
                + (f" p.{item['page_number']}" if item.get("page_number") is not None else "")
                for item in citations
            )
            body = f"{fallback_body}\n\n(Grounded in: {source_labels})"
        else:
            body = fallback_body

    return Draft(
        lead_id=target_lead.id if target_lead is not None else None,
        draft_type=draft_type,
        subject=subject,
        body=body,
        citations_json=citations_json,
        status=DraftStatus.PENDING_APPROVAL,
    )


def generate_morning_brief(
    *,
    as_of: date | str | None = None,
    stale_days: int = DEFAULT_STALE_DAYS,
    rag_query: str | None = None,
    save_draft: bool = False,
    use_llm: bool = True,
    llm: LLMClient | None = None,
    ics_paths: Iterable[str | Path] | None = None,
    memory_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> MorningBriefResult:
    """Collect local state, optionally enrich with a local LLM, and optionally queue 1 draft."""
    cutoff = _resolve_as_of(as_of)
    as_of_str = cutoff.isoformat()
    formatted_date = cutoff.strftime("%A, %Y-%m-%d")

    memory_text = load_memory(memory_path)
    calendar_events = load_calendar_events(cutoff, ics_paths=ics_paths)
    meeting_prep = build_meeting_prep(calendar_events, db_path=db_path)
    due_followups = list_due_followups(as_of=cutoff, db_path=db_path)
    stale_leads = find_stale_leads(as_of=cutoff, stale_days=stale_days, db_path=db_path)
    open_tasks = [
        task for task in list_tasks(db_path=db_path) if task.status != TaskStatus.DONE
    ]
    pending_drafts = list_pending_drafts(db_path=db_path)

    profiles = touch_profiles(db_path=db_path)
    active_leads = [lead for lead in list_leads(db_path=db_path) if lead.stage.value in ACTIVE_STAGES]
    qualifications = qualify_leads(active_leads, as_of=cutoff, profiles=profiles)
    focus_leads = sorted(
        (lead for lead in active_leads if qualifications[lead.id].bucket == "Focus now"),
        key=lambda lead: (-qualifications[lead.id].score, -(lead.deal_value or 0), lead.id),
    )[:FOCUS_LIMIT]
    focus = [
        FocusItem(
            lead=lead,
            score=qualifications[lead.id].score,
            reasons=qualifications[lead.id].reasons,
            recommendation=recommend_next_action(lead, profiles.get(lead.id), cutoff),
        )
        for lead in focus_leads
    ]
    recommendations = {
        lead.id: recommend_next_action(lead, profiles.get(lead.id), cutoff)
        for lead in [*due_followups, *stale_leads]
        if lead.id is not None
    }

    query = _pick_rag_query(due_followups, stale_leads, rag_query)
    rag_hits = search_local_docs(
        query,
        top_k=DEFAULT_RAG_TOP_K,
        match_mode="any",
        db_path=db_path,
    )
    citations = [
        {
            "document_id": hit.document_id,
            "title": hit.title,
            "file_path": hit.file_path,
            "doc_type": hit.doc_type.value if hit.doc_type is not None else None,
            "page_number": hit.page_number,
            "snippet": hit.snippet,
        }
        for hit in rag_hits
    ]

    deterministic_md = _render_deterministic_brief(
        formatted_date=formatted_date,
        calendar_events=calendar_events,
        meeting_prep=meeting_prep,
        due_followups=due_followups,
        stale_leads=stale_leads,
        open_tasks=open_tasks,
        pending_drafts=pending_drafts,
        citations=citations,
        stale_days=stale_days,
        memory_text=memory_text,
        focus=focus,
        recommendations=recommendations,
    )

    llm_client: LLMClient | None = None
    if use_llm:
        llm_client = llm if llm is not None else LocalLLMClient()
        user_prompt = (
            f"Today's exact date is {formatted_date}. "
            "Use this exact weekday and date; do not alter or guess the weekday.\n\n"
            f"Memory rules and goals (from the founder, trusted):\n{memory_text or 'None'}\n\n"
            f"Local state snapshot:\n{fence('crm calendar and documents snapshot', deterministic_md)}\n\n"
            "Write a concise Daily Sales Morning Brief in Markdown highlighting top priorities "
            "and sequencing outreach/tasks around today's meetings."
        )
        markdown = llm_client.generate(with_untrusted_rule(_BRIEF_SYSTEM_PROMPT), user_prompt, temperature=0.2)
    else:
        markdown = deterministic_md

    saved_draft: Draft | None = None
    draft_skipped_reason: str | None = None
    if save_draft:
        target_lead, draft_skipped_reason = _pick_draft_target(
            due_followups, stale_leads, db_path=db_path
        )
        if draft_skipped_reason is None:
            history = (
                [_format_touch_line(t) for t in list_touches(target_lead.id, limit=5, db_path=db_path)]
                if target_lead is not None and target_lead.id is not None
                else []
            )
            draft_to_save = _build_draft(
                target_lead=target_lead,
                citations=citations,
                memory_text=memory_text,
                use_llm=use_llm,
                llm_client=llm_client,
                history_lines=history,
            )
            saved_draft = create_draft(draft_to_save, db_path=db_path)

    return MorningBriefResult(
        as_of=as_of_str,
        markdown=markdown,
        used_llm=use_llm,
        calendar_events=calendar_events,
        meeting_prep=meeting_prep,
        due_followups=due_followups,
        stale_leads=stale_leads,
        focus=focus,
        recommendations=recommendations,
        open_tasks=open_tasks,
        pending_drafts=pending_drafts,
        citations=citations,
        saved_draft=saved_draft,
        draft_skipped_reason=draft_skipped_reason,
    )

