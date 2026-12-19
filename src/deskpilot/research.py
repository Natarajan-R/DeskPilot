"""AI account intelligence reports for one lead.

The report is built from:

* the lead's CRM record and interaction history (source ``CRM``);
* knowledge-base excerpts that match the company and pain point (``K1``, ``K2`` …);
* optionally, web results for the company name only (``W1``, ``W2`` …), fetched only when
  you ask for them. The person's name, email and notes are never sent to the web.

The local model must return JSON that separates **facts** (each citing source ids) from
**hypotheses** (inferences to verify). Any "fact" without a valid source id is moved to the
hypotheses. Reports are stored with their sources, date and model, and start as
"unreviewed" until you mark them reviewed or rejected.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.brief import _format_touch_line
from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.llm import LLMClient, LLMError, LocalLLMClient, fence, with_untrusted_rule
from deskpilot.memory import load_memory
from deskpilot.models import Lead, ReportStatus
from deskpilot.tools.crm import get_lead, list_touches
from deskpilot.tools.followup import touch_profiles
from deskpilot.tools.qualification import qualify
from deskpilot.tools.search import search_local_docs
from deskpilot.tools.web_search import WebSearchError, search_web, web_search_enabled

KB_SOURCES = 5
WEB_SOURCES = 5
MAX_ITEMS = 8

_RESEARCH_SYSTEM_PROMPT = (
    "You are DeskPilot, preparing an account brief for a founder before a sales conversation. "
    "Use only the sources provided. Return ONLY a JSON object with these keys:\n"
    '  "summary": 2-3 sentences on who they are and why they may need the founder\'s offer;\n'
    '  "facts": list of {"text": ..., "source_ids": [...]} - only statements directly supported by '
    "the cited sources (ids such as CRM, K1, W2);\n"
    '  "hypotheses": list of {"text": ..., "basis": ...} - plausible inferences that must be verified;\n'
    '  "questions": list of 3-5 discovery questions to ask;\n'
    '  "angle": one sentence on the most relevant way to open the conversation.\n'
    "Never invent numbers, names, customers or events. If the sources say little, say so."
)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str  # crm | knowledge | web
    title: str
    location: str | None = None  # file path (+ page) or URL
    date: str | None = None  # fetched / indexed date
    excerpt: str | None = None


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    source_ids: list[str] = Field(default_factory=list)


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    basis: str | None = None


class AccountReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    lead_id: int
    created_at: str
    model: str
    used_web: bool = False
    summary: str | None = None
    facts: list[Fact] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    angle: str | None = None
    status: ReportStatus = ReportStatus.UNREVIEWED
    reviewed_at: str | None = None

    def source(self, source_id: str) -> Source | None:
        return next((s for s in self.sources if s.id == source_id), None)


class ResearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report: AccountReport
    warnings: list[str] = Field(default_factory=list)


def _lead_record_text(lead: Lead) -> str:
    parts = [f"Name: {lead.name}"]
    for label, value in (
        ("Company", lead.company),
        ("Role", lead.role),
        ("Stage", lead.stage.value),
        ("Offer", lead.offer.value if lead.offer else None),
        ("Source", lead.source),
        ("Pain point", lead.pain_point),
        ("Next step", lead.next_step),
        ("Deal value", f"{lead.deal_value:,.0f}" if lead.deal_value is not None else None),
        ("Notes", lead.notes),
    ):
        if value:
            parts.append(f"{label}: {value}")
    return "\n".join(parts)


def _gather_sources(
    lead: Lead, *, use_web: bool, db_path: str | Path | None
) -> tuple[list[Source], list[str]]:
    warnings: list[str] = []
    sources = [
        Source(
            id="CRM",
            kind="crm",
            title=f"CRM record and history for {lead.name}",
            date=utc_now_iso()[:10],
            excerpt=_lead_record_text(lead),
        )
    ]
    query = " ".join(filter(None, [lead.company, lead.pain_point])).strip()
    if query:
        for index, hit in enumerate(
            search_local_docs(query, top_k=KB_SOURCES, match_mode="any", db_path=db_path), start=1
        ):
            page = f" p.{hit.page_number}" if hit.page_number is not None else ""
            sources.append(
                Source(
                    id=f"K{index}",
                    kind="knowledge",
                    title=(hit.title or Path(hit.file_path).name) + page,
                    location=hit.file_path + page,
                    excerpt=hit.snippet,
                )
            )
    if use_web:
        if not lead.company:
            warnings.append("Web research skipped: the lead has no company name.")
        elif not web_search_enabled():
            warnings.append("Web research is turned off (DESKPILOT_WEB_SEARCH_ENABLED=false).")
        else:
            try:
                result = search_web(f"{lead.company} company", max_results=WEB_SOURCES, db_path=db_path)
                for index, item in enumerate(result.results, start=1):
                    sources.append(
                        Source(
                            id=f"W{index}",
                            kind="web",
                            title=item.title,
                            location=item.url,
                            date=(item.fetched_at or result.fetched_at or "")[:10] or None,
                            excerpt=item.snippet,
                        )
                    )
                if not result.results:
                    warnings.append("Web research found nothing for this company.")
            except (WebSearchError, ValueError) as exc:
                warnings.append(f"Web research failed: {exc}")
    return sources, warnings


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the model's answer")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("the model's answer is not a JSON object")
    return data


def _as_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def validate_report_payload(data: dict[str, Any], source_ids: set[str]) -> dict[str, Any]:
    """Keep only well-formed items; move facts without a valid citation into hypotheses."""
    facts: list[Fact] = []
    hypotheses: list[Hypothesis] = []
    for item in (data.get("facts") or [])[: MAX_ITEMS * 2]:
        if isinstance(item, str):
            item = {"text": item, "source_ids": []}
        if not isinstance(item, dict):
            continue
        text = _as_text(item.get("text"))
        if not text:
            continue
        # Local models vary the key name; accept the common spellings.
        raw_ids = (
            item.get("source_ids") or item.get("sources") or item.get("source")
            or item.get("source_id") or item.get("citations") or item.get("citation") or []
        )
        if isinstance(raw_ids, str):
            raw_ids = re.split(r"[,\s]+", raw_ids)
        cited = [str(sid).strip().strip("[]").upper() for sid in raw_ids if str(sid).strip()]
        valid = [sid for sid in cited if sid in source_ids]
        if valid:
            facts.append(Fact(text=text, source_ids=sorted(set(valid), key=valid.index)))
        else:
            hypotheses.append(Hypothesis(text=text, basis="Stated as a fact but not supported by a cited source"))
    for item in (data.get("hypotheses") or [])[: MAX_ITEMS * 2]:
        if isinstance(item, str):
            item = {"text": item}
        if isinstance(item, dict) and _as_text(item.get("text")):
            hypotheses.append(Hypothesis(text=_as_text(item.get("text")), basis=_as_text(item.get("basis")) or None))
    questions = [_as_text(q) for q in (data.get("questions") or []) if _as_text(q)]
    return {
        "summary": _as_text(data.get("summary")) or None,
        "facts": facts[:MAX_ITEMS],
        "hypotheses": hypotheses[:MAX_ITEMS],
        "questions": questions[:MAX_ITEMS],
        "angle": _as_text(data.get("angle")) or None,
    }


def _template_payload(lead: Lead, sources: list[Source], db_path: str | Path | None) -> dict[str, Any]:
    """A no-LLM report: CRM facts with citations, KB sources listed, questions from gaps."""
    facts = [Fact(text=f"{lead.name} is {lead.role or 'a contact'} at {lead.company or 'an unknown company'}.", source_ids=["CRM"])]
    if lead.pain_point:
        facts.append(Fact(text=f"Recorded pain point: {lead.pain_point}.", source_ids=["CRM"]))
    if lead.source:
        facts.append(Fact(text=f"Lead source: {lead.source}.", source_ids=["CRM"]))
    profile = touch_profiles(db_path=db_path).get(lead.id or 0)
    qualification = qualify(lead, profile)
    questions = list(qualification.questions) or ["What would make this a priority for you this quarter?"]
    kb = [s for s in sources if s.kind != "crm"]
    return {
        "summary": (
            f"{lead.company or lead.name}: stage {lead.stage.value}, score {qualification.score}/100. "
            + (f"{len(kb)} related source(s) found; read them before the call." if kb else "No related sources found.")
        ),
        "facts": facts,
        "hypotheses": [],
        "questions": questions,
        "angle": f"Open with their pain point: {lead.pain_point}." if lead.pain_point else None,
    }


def _row_to_report(row: Any) -> AccountReport:
    return AccountReport(
        id=row["id"],
        lead_id=row["lead_id"],
        created_at=row["created_at"],
        model=row["model"],
        used_web=bool(row["used_web"]),
        summary=row["summary"],
        facts=[Fact.model_validate(f) for f in json.loads(row["facts_json"] or "[]")],
        hypotheses=[Hypothesis.model_validate(h) for h in json.loads(row["hypotheses_json"] or "[]")],
        questions=list(json.loads(row["questions_json"] or "[]")),
        sources=[Source.model_validate(s) for s in json.loads(row["sources_json"] or "[]")],
        angle=row["angle"],
        status=ReportStatus(row["status"]),
        reviewed_at=row["reviewed_at"],
    )


def generate_account_report(
    lead_id: int,
    *,
    use_web: bool = False,
    use_llm: bool = True,
    llm: LLMClient | None = None,
    memory_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> ResearchResult:
    """Build, validate and store an account report for a lead."""
    lead = get_lead(lead_id, db_path=db_path)
    sources, warnings = _gather_sources(lead, use_web=use_web, db_path=db_path)
    history = [_format_touch_line(t) for t in list_touches(lead_id, limit=8, db_path=db_path)]
    source_ids = {s.id for s in sources}
    model_name = "template"
    payload: dict[str, Any] | None = None

    if use_llm:
        client = llm if llm is not None else LocalLLMClient()
        blocks = []
        for source in sources:
            body = source.excerpt or ""
            if source.id == "CRM" and history:
                body += "\nInteraction history (newest first):\n" + "\n".join(history)
            header = f"[{source.id}] {source.title}" + (f" — {source.location}" if source.location else "")
            blocks.append(f"{header}\n{fence(source.kind + ' source ' + source.id, body)}")
        memory_text = load_memory(memory_path)
        prompt = (
            f"Founder's positioning and rules (trusted):\n{memory_text or 'None'}\n\n"
            "Sources (cite them by id):\n\n" + "\n\n".join(blocks) + "\n\nReturn the JSON object now."
        )
        try:
            answer = client.generate(with_untrusted_rule(_RESEARCH_SYSTEM_PROMPT), prompt, temperature=0.2)
            payload = validate_report_payload(_extract_json(answer), source_ids)
            model_name = getattr(client, "model", None) or client.__class__.__name__
        except LLMError as exc:
            warnings.append(f"Local LLM unavailable, built a basic report instead: {exc}")
        except (ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"The model's answer could not be read ({exc}); built a basic report instead.")
    if payload is None:
        payload = _template_payload(lead, sources, db_path)

    used_web = any(s.kind == "web" for s in sources)
    created_at = utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO account_reports (
                lead_id, created_at, model, used_web, summary, facts_json, hypotheses_json,
                questions_json, sources_json, angle, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed')
            """,
            (
                lead_id,
                created_at,
                str(model_name),
                int(used_web),
                payload["summary"],
                json.dumps([f.model_dump() for f in payload["facts"]], ensure_ascii=False),
                json.dumps([h.model_dump() for h in payload["hypotheses"]], ensure_ascii=False),
                json.dumps(payload["questions"], ensure_ascii=False),
                json.dumps([s.model_dump() for s in sources], ensure_ascii=False),
                payload["angle"],
            ),
        )
        report_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "report.create",
            {"report_id": report_id, "lead_id": lead_id, "model": str(model_name), "used_web": used_web,
             "facts": len(payload["facts"]), "hypotheses": len(payload["hypotheses"])},
        )
        row = conn.execute("SELECT * FROM account_reports WHERE id = ?", (report_id,)).fetchone()
    return ResearchResult(report=_row_to_report(row), warnings=warnings)


def list_account_reports(lead_id: int, *, db_path: str | Path | None = None) -> list[AccountReport]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM account_reports WHERE lead_id = ? ORDER BY created_at DESC, id DESC", (lead_id,)
        ).fetchall()
    return [_row_to_report(row) for row in rows]


def set_report_status(report_id: int, status: ReportStatus | str, *, db_path: str | Path | None = None) -> AccountReport:
    new_status = ReportStatus(status)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM account_reports WHERE id = ?", (report_id,)).fetchone()
        if row is None:
            raise LookupError(f"Report {report_id} not found")
        reviewed_at = utc_now_iso() if new_status != ReportStatus.UNREVIEWED else None
        conn.execute(
            "UPDATE account_reports SET status = ?, reviewed_at = ? WHERE id = ?",
            (new_status.value, reviewed_at, report_id),
        )
        write_audit_log(
            conn,
            "report.review",
            {"report_id": report_id, "lead_id": row["lead_id"], "from": row["status"], "to": new_status.value},
        )
        updated = conn.execute("SELECT * FROM account_reports WHERE id = ?", (report_id,)).fetchone()
    return _row_to_report(updated)


def delete_account_report(report_id: int, *, db_path: str | Path | None = None) -> int:
    """Delete a report; returns its lead id."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT lead_id FROM account_reports WHERE id = ?", (report_id,)).fetchone()
        if row is None:
            raise LookupError(f"Report {report_id} not found")
        conn.execute("DELETE FROM account_reports WHERE id = ?", (report_id,))
        write_audit_log(conn, "report.delete", {"report_id": report_id, "lead_id": row["lead_id"]})
    return int(row["lead_id"])
