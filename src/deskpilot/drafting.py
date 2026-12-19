"""On-demand drafting: a message for a chosen lead, or a LinkedIn post on a chosen topic.

Both paths ground the text in memory.md, the lead's interaction history, and local
knowledge-base excerpts. With the LLM disabled (or unreachable) a plain template is used,
so drafting always works. Every result is saved as a 'Pending Approval' draft; nothing is sent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from deskpilot.brief import _format_citation_line, _format_lead_line, _format_touch_line
from deskpilot.llm import LLMClient, LLMError, LocalLLMClient, fence, with_untrusted_rule
from deskpilot.memory import load_memory
from deskpilot.models import Draft, DraftStatus, DraftType, Lead
from deskpilot.tools import create_draft, get_lead, list_touches, search_local_docs
from deskpilot.tools.snippets import get_snippet

LEAD_DRAFT_TYPES = (DraftType.LINKEDIN_DM, DraftType.EMAIL, DraftType.FOLLOW_UP, DraftType.CALL_SCRIPT)
DEFAULT_TOPIC_TOP_K = 3

_TYPE_GUIDANCE: dict[DraftType, str] = {
    DraftType.LINKEDIN_DM: "a short LinkedIn direct message (under ~80 words, no subject line)",
    DraftType.EMAIL: "a short plain-text email body (under ~150 words); the subject is handled separately",
    DraftType.FOLLOW_UP: "a short follow-up message that builds on the last interaction (under ~80 words)",
    DraftType.CALL_SCRIPT: (
        "a call script with: a one-line opener, 3–4 discovery questions about their pain point, "
        "and a clear next step to propose; use short bullet points"
    ),
    DraftType.LINKEDIN_POST: (
        "a LinkedIn post (120–220 words): a concrete hook in the first line, one real lesson or "
        "observation, a practical takeaway, and an optional question to invite comments; no hashtag spam"
    ),
}

_LEAD_SYSTEM_PROMPT = (
    "You are DeskPilot, a concise sales writing assistant for a founder. Write exactly one message "
    "grounded strictly in the lead details, interaction history, memory rules, and local excerpts provided. "
    "Never invent facts, metrics, or prior conversations. Never repeat a point already made in the history. "
    "Output only the message text, with no commentary."
)

_POST_SYSTEM_PROMPT = (
    "You are DeskPilot, helping a founder write authority-building LinkedIn posts. Write one post grounded "
    "in the memory rules and the local excerpts provided. Respect every guardrail in the memory rules "
    "(for example, links or topics that must not appear publicly). Never invent metrics or client names. "
    "Output only the post text."
)


class DraftResult(BaseModel):
    """A saved draft plus whether the LLM was used and any fallback warning."""

    model_config = ConfigDict(extra="forbid")

    draft: Draft
    used_llm: bool
    warning: str | None = None


def _citations(query: str, top_k: int, db_path: str | Path | None) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    return [
        {
            "document_id": hit.document_id,
            "title": hit.title,
            "file_path": hit.file_path,
            "doc_type": hit.doc_type.value if hit.doc_type is not None else None,
            "page_number": hit.page_number,
            "snippet": hit.snippet,
        }
        for hit in search_local_docs(query, top_k=top_k, match_mode="any", db_path=db_path)
    ]


def _grounding_note(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    labels = ", ".join(
        f"{item.get('title') or Path(str(item['file_path'])).name}"
        + (f" p.{item['page_number']}" if item.get("page_number") is not None else "")
        for item in citations
    )
    return f"\n\n(Grounded in: {labels})"


def _template_for_lead(lead: Lead, draft_type: DraftType, snippet_text: str | None) -> tuple[str | None, str]:
    first = lead.name.split()[0]
    pain = lead.pain_point or "your current priorities"
    company = lead.company or "your team"
    extra = f"\n\n{snippet_text}" if snippet_text else ""
    if draft_type == DraftType.EMAIL:
        return (
            f"{pain.capitalize()} at {company}",
            f"Hi {first},\n\nI work with teams on {pain}. If it's a priority this quarter, "
            f"I'd be glad to share what has worked elsewhere.{extra}\n\nWould a short call next week be useful?",
        )
    if draft_type == DraftType.CALL_SCRIPT:
        return (
            f"Call script — {lead.name}",
            f"Opener: Thanks for making time, {first}. I'd like to understand how {company} handles {pain} today.\n"
            "- How does this work today, step by step, and who is involved?\n"
            "- Where does most of the time go?\n"
            "- What have you already tried, and what got in the way?\n"
            "- What would 'good' look like in three months?\n"
            f"Next step: propose a short follow-up session to map one real workflow.{extra}",
        )
    if draft_type == DraftType.LINKEDIN_DM:
        return (None, f"Hi {first}, I noticed {company} may be dealing with {pain}. "
                      f"I've been working on practical ways to reduce it. Open to comparing notes?{extra}")
    return (
        f"Quick follow-up — {lead.company or lead.name}",
        f"Hi {first}, checking back in on {pain}. Happy to share a short note or walk through next steps "
        f"if it's still on your radar.{extra}",
    )


def generate_lead_draft(
    lead_id: int,
    draft_type: DraftType | str = DraftType.FOLLOW_UP,
    *,
    instructions: str | None = None,
    snippet_id: int | None = None,
    use_llm: bool = True,
    llm: LLMClient | None = None,
    memory_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> DraftResult:
    """Draft one message of the chosen type for a specific lead and queue it for approval."""
    dtype = DraftType(draft_type)
    if dtype not in LEAD_DRAFT_TYPES:
        raise ValueError(f"Draft type for a lead must be one of: {', '.join(t.value for t in LEAD_DRAFT_TYPES)}")
    lead = get_lead(lead_id, db_path=db_path)
    if lead is None:
        raise LookupError(f"Lead {lead_id} not found")
    snippet = get_snippet(snippet_id, db_path=db_path) if snippet_id else None
    if snippet_id and snippet is None:
        raise LookupError(f"Snippet {snippet_id} not found")

    memory_text = load_memory(memory_path)
    history = [_format_touch_line(t) for t in list_touches(lead_id, limit=5, db_path=db_path)]
    citations = _citations(lead.pain_point or "", DEFAULT_TOPIC_TOP_K - 1, db_path)
    subject, body = _template_for_lead(lead, dtype, snippet.body if snippet else None)
    used_llm, warning = False, None

    if use_llm:
        client = llm if llm is not None else LocalLLMClient()
        lead_text = (
            _format_lead_line(lead)
            + (f"\nRole: {lead.role}" if lead.role else "")
            + (f"\nNotes: {lead.notes}" if lead.notes else "")
        )
        prompt = (
            f"Memory rules (from the founder, trusted):\n{memory_text or 'None'}\n\n"
            f"Lead:\n{fence('lead record', lead_text)}\n\n"
            f"Recent interaction history (newest first):\n{fence('interaction history', chr(10).join(history))}\n\n"
            f"Local excerpts:\n{fence('knowledge base', chr(10).join(_format_citation_line(c) for c in citations))}\n\n"
            + (f"Must include (reusable snippet, adapt wording if needed):\n{snippet.body}\n\n" if snippet else "")
            + (f"Extra instructions from the founder:\n{instructions.strip()}\n\n" if instructions and instructions.strip() else "")
            + f"Write {_TYPE_GUIDANCE[dtype]}."
        )
        try:
            body = client.generate(with_untrusted_rule(_LEAD_SYSTEM_PROMPT), prompt, temperature=0.3)
            used_llm = True
        except LLMError as exc:
            warning = f"Local LLM unavailable, used a template instead: {exc}"
    if not used_llm:
        body = body + _grounding_note(citations)

    draft = create_draft(
        Draft(
            lead_id=lead_id,
            draft_type=dtype,
            subject=subject,
            body=body,
            citations_json=json.dumps(citations, ensure_ascii=False) if citations else None,
            status=DraftStatus.PENDING_APPROVAL,
        ),
        db_path=db_path,
    )
    return DraftResult(draft=draft, used_llm=used_llm, warning=warning)


def generate_post_draft(
    topic: str,
    *,
    instructions: str | None = None,
    use_llm: bool = True,
    llm: LLMClient | None = None,
    memory_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> DraftResult:
    """Draft a LinkedIn post on a topic, grounded in the local knowledge base."""
    cleaned = (topic or "").strip()
    if not cleaned:
        raise ValueError("Enter a topic for the post.")
    memory_text = load_memory(memory_path)
    citations = _citations(cleaned, DEFAULT_TOPIC_TOP_K, db_path)
    body = (
        f"{cleaned}\n\n"
        "One lesson from real engineering work: <the observation>.\n"
        "What helped in practice: <the practical takeaway>.\n\n"
        "How does your team handle this?"
    )
    used_llm, warning = False, None
    if use_llm:
        client = llm if llm is not None else LocalLLMClient()
        prompt = (
            f"Memory rules (from the founder, trusted):\n{memory_text or 'None'}\n\n"
            f"Topic: {cleaned}\n\n"
            f"Local excerpts:\n{fence('knowledge base', chr(10).join(_format_citation_line(c) for c in citations))}\n\n"
            + (f"Extra instructions from the founder:\n{instructions.strip()}\n\n" if instructions and instructions.strip() else "")
            + f"Write {_TYPE_GUIDANCE[DraftType.LINKEDIN_POST]}."
        )
        try:
            body = client.generate(with_untrusted_rule(_POST_SYSTEM_PROMPT), prompt, temperature=0.5)
            used_llm = True
        except LLMError as exc:
            warning = f"Local LLM unavailable, used a template instead: {exc}"
    if not used_llm:
        body = body + _grounding_note(citations)
    draft = create_draft(
        Draft(
            lead_id=None,
            draft_type=DraftType.LINKEDIN_POST,
            subject=cleaned[:120],
            body=body,
            citations_json=json.dumps(citations, ensure_ascii=False) if citations else None,
            status=DraftStatus.PENDING_APPROVAL,
        ),
        db_path=db_path,
    )
    return DraftResult(draft=draft, used_llm=used_llm, warning=warning)
