"""Phase 6 tests: daily-usability features (v0.3).

Lead drafting, LinkedIn posts, meeting prep, next step, nav counts, CRM sorting, desktop
notifications, weekly trend, lead merge, snippets, recycle bin, and responsive layout.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from deskpilot.brief import generate_morning_brief
from deskpilot.cli import app as cli_app
from deskpilot.db import SCHEMA_VERSION, get_connection, init_db
from deskpilot.drafting import generate_lead_draft, generate_post_draft
from deskpilot.llm import LLMError
from deskpilot.models import Draft, DraftType, Lead, LeadStage, Task
from deskpilot.notify import build_notification, send_desktop_notification
from deskpilot.tools import (
    DuplicateLeadError,
    add_lead,
    add_snippet,
    add_task,
    attention_counts,
    compute_weekly_trend,
    create_draft,
    delete_draft,
    delete_lead,
    delete_snippet,
    delete_task,
    export_leads_csv,
    find_similar_leads,
    get_lead,
    import_leads_csv,
    list_drafts,
    list_leads,
    list_snippets,
    list_tasks,
    list_touches,
    list_trash,
    merge_leads,
    record_touch,
    restore_from_trash,
    update_lead,
    update_lead_stage,
    update_snippet,
)
from deskpilot.web import create_app

AS_OF = "2026-12-21"  # a Monday


class FakeLLM:
    """Records prompts and returns a fixed answer (optionally failing)."""

    def __init__(self, answer: str = "LLM draft text", fail: bool = False) -> None:
        self.answer = answer
        self.fail = fail
        self.prompts: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.prompts.append((system_prompt, user_prompt))
        if self.fail:
            raise LLMError("connection refused")
        return self.answer


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def _client(db_path: Path, **kwargs: object) -> TestClient:
    return TestClient(create_app(db_path=db_path, **kwargs))  # type: ignore[arg-type]


def _audit(db_path: Path) -> list[str]:
    with get_connection(db_path) as conn:
        return [row["action"] for row in conn.execute("SELECT action FROM audit_log ORDER BY id")]


def _ics(path: Path, day: str, attendees: list[str], summary: str = "Discovery call") -> Path:
    compact = day.replace("-", "")
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "BEGIN:VEVENT", "UID:prep-1", f"SUMMARY:{summary}",
        f"DTSTART:{compact}T100000Z", f"DTEND:{compact}T103000Z",
        "ORGANIZER:mailto:me@mycompany.example",
        *[f"ATTENDEE;CN=Guest:mailto:{email}" for email in attendees],
        "END:VEVENT", "END:VCALENDAR",
    ]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return path


# --- Schema v4 and next step ------------------------------------------------------------------


def test_v3_database_upgrades_to_v4(tmp_path: Path) -> None:
    path = tmp_path / "v3.db"
    init_db(path)
    with get_connection(path) as conn:
        conn.execute("INSERT INTO leads (name, stage) VALUES ('Old', 'Connected')")
        conn.execute("DROP TABLE snippets")
        conn.execute("DROP TABLE trash")
        conn.execute("PRAGMA user_version = 3")
    # SQLite cannot drop the column easily; the migration must tolerate it already existing.
    init_db(path)
    with get_connection(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 4
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"snippets", "trash"} <= tables
        assert "next_step" in {r[1] for r in conn.execute("PRAGMA table_info(leads)")}
    assert [lead.name for lead in list_leads(db_path=path)] == ["Old"]


def test_next_step_round_trips_everywhere(db_path: Path) -> None:
    lead = add_lead(Lead(name="Asha", next_step="Send case study"), db_path=db_path)
    assert get_lead(lead.id, db_path=db_path).next_step == "Send case study"
    update_lead(lead.id, next_step="Book demo", db_path=db_path)
    assert get_lead(lead.id, db_path=db_path).next_step == "Book demo"
    rows = list(csv.DictReader(io.StringIO(export_leads_csv(db_path=db_path))))
    assert rows[0]["next_step"] == "Book demo"
    report = import_leads_csv("Name,Next Step\nRavi,Share pricing", db_path=db_path)
    assert get_lead(report.created[0], db_path=db_path).next_step == "Share pricing"

    client = _client(db_path)
    resp = client.post(f"/crm/{lead.id}/edit", data={"next_url": f"/crm/{lead.id}", "next_step": ""}, follow_redirects=False)
    assert resp.status_code == 303
    assert get_lead(lead.id, db_path=db_path).next_step is None
    client.post("/crm/leads", data={"name": "Meera", "next_step": "Intro call"})
    assert any(lead.next_step == "Intro call" for lead in list_leads(db_path=db_path))


# --- Drafting for a lead ------------------------------------------------------------------------


def test_lead_draft_uses_history_snippet_and_instructions(db_path: Path, tmp_path: Path) -> None:
    memory = tmp_path / "memory.md"
    memory.write_text("Never use buzzwords.", encoding="utf-8")
    lead = add_lead(Lead(name="Priya Nair", company="Acme", pain_point="manual reporting", next_step="share case study"), db_path=db_path)
    record_touch(lead.id, direction="inbound", channel="linkedin", summary="Asked about pricing", db_path=db_path)
    snippet = add_snippet("Case study", "We cut handoff time by 40% at a SaaS company.", db_path=db_path)
    llm = FakeLLM("Hi Priya, here is the case study.")

    result = generate_lead_draft(
        lead.id, "linkedin_dm", instructions="Suggest Tuesday", snippet_id=snippet.id,
        llm=llm, memory_path=memory, db_path=db_path,
    )
    assert result.used_llm and result.warning is None
    assert result.draft.body == "Hi Priya, here is the case study."
    assert result.draft.draft_type == DraftType.LINKEDIN_DM
    assert result.draft.lead_id == lead.id
    prompt = llm.prompts[0][1]
    for expected in ("Never use buzzwords.", "Asked about pricing", "We cut handoff time", "Suggest Tuesday",
                     "share case study", "LinkedIn direct message"):
        assert expected in prompt


def test_lead_draft_templates_and_llm_fallback(db_path: Path) -> None:
    lead = add_lead(Lead(name="Ravi Kumar", company="Beta", pain_point="slow reviews"), db_path=db_path)
    for dtype in ("email", "follow_up", "call_script", "linkedin_dm"):
        result = generate_lead_draft(lead.id, dtype, use_llm=False, db_path=db_path)
        assert not result.used_llm
        assert "Ravi" in result.draft.body or "slow reviews" in result.draft.body
    email = [d for d in list_drafts(db_path=db_path) if d.draft_type == DraftType.EMAIL][0]
    assert email.subject

    fallback = generate_lead_draft(lead.id, "follow_up", llm=FakeLLM(fail=True), db_path=db_path)
    assert not fallback.used_llm
    assert fallback.warning and "template" in fallback.warning

    with pytest.raises(ValueError):
        generate_lead_draft(lead.id, "linkedin_post", use_llm=False, db_path=db_path)
    with pytest.raises(LookupError):
        generate_lead_draft(9999, "email", use_llm=False, db_path=db_path)


def test_lead_draft_web_route(db_path: Path) -> None:
    lead = add_lead(Lead(name="Web Lead"), db_path=db_path)
    client = _client(db_path, llm=FakeLLM(fail=True))
    page = client.get(f"/crm/{lead.id}").text
    assert "Draft a Message" in page and "Call script" in page

    resp = client.post(f"/crm/{lead.id}/draft", data={"draft_type": "email"}, follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"].startswith("/drafts")
    assert "waiting for your review" in client.get(resp.headers["location"]).text

    resp = client.post(f"/crm/{lead.id}/draft", data={"draft_type": "email", "use_llm": "1"}, follow_redirects=False)
    page = client.get(resp.headers["location"]).text
    assert "Local LLM unavailable" in page  # warning banner, draft still created
    assert len(list_drafts(db_path=db_path)) == 2
    assert client.post("/crm/9999/draft", data={"draft_type": "email"}).status_code == 404


# --- LinkedIn posts --------------------------------------------------------------------------------


def test_post_draft_tool_and_route(db_path: Path, tmp_path: Path) -> None:
    memory = tmp_path / "memory.md"
    memory.write_text("No public pricing links before launch.", encoding="utf-8")
    llm = FakeLLM("A post about routing requests.")
    result = generate_post_draft("Request routing", instructions="End with a question", llm=llm, memory_path=memory, db_path=db_path)
    assert result.draft.draft_type == DraftType.LINKEDIN_POST and result.draft.lead_id is None
    assert "No public pricing links" in llm.prompts[0][1] and "End with a question" in llm.prompts[0][1]
    with pytest.raises(ValueError):
        generate_post_draft("   ", use_llm=False, db_path=db_path)

    client = _client(db_path)
    assert "Write a LinkedIn Post" in client.get("/drafts").text
    resp = client.post("/drafts/post", data={"topic": "Onboarding handoff lessons"}, follow_redirects=False)
    assert resp.status_code == 303
    posts = [d for d in list_drafts(db_path=db_path) if d.draft_type == DraftType.LINKEDIN_POST]
    assert any(d.subject == "Onboarding handoff lessons" for d in posts)
    resp = client.post("/drafts/post", data={"topic": ""}, follow_redirects=False)
    assert "Enter a topic" in client.get(resp.headers["location"]).text


# --- Meeting prep ---------------------------------------------------------------------------------


def test_meeting_prep_matches_attendees_to_leads(db_path: Path, tmp_path: Path) -> None:
    lead = add_lead(
        Lead(name="Priya Nair", email="Priya@Acme.example", pain_point="manual reporting", next_step="demo", notes="Met at DevConn"),
        db_path=db_path,
    )
    record_touch(lead.id, direction="outbound", channel="email", summary="Sent intro", occurred_at="2026-12-15T09:00:00+00:00", db_path=db_path)
    ics = _ics(tmp_path / "cal.ics", AS_OF, ["priya@acme.example", "stranger@else.example"])

    result = generate_morning_brief(as_of=AS_OF, use_llm=False, ics_paths=[ics], db_path=db_path)
    assert len(result.meeting_prep) == 1
    prep = result.meeting_prep[0]
    assert prep.lead.id == lead.id and prep.recent_touches[0].summary == "Sent intro"
    assert "Meeting Prep" in result.markdown and "Sent intro" in result.markdown and "next step: demo" in result.markdown

    page = _client(db_path, ics_paths=[ics], as_of=AS_OF).get("/").text
    assert "Meeting Prep" in page and "Met at DevConn" in page and "lead: Priya Nair" in page


def test_meeting_prep_absent_without_matching_leads(db_path: Path, tmp_path: Path) -> None:
    ics = _ics(tmp_path / "cal.ics", AS_OF, ["nobody@else.example"])
    result = generate_morning_brief(as_of=AS_OF, use_llm=False, ics_paths=[ics], db_path=db_path)
    assert result.meeting_prep == [] and "Meeting Prep" not in result.markdown


# --- Navigation counts ----------------------------------------------------------------------------


def test_attention_counts_and_nav_badges(db_path: Path) -> None:
    lead = add_lead(Lead(name="Due", next_action_date="2026-12-20"), db_path=db_path)
    add_lead(Lead(name="Closed", stage=LeadStage.CLOSED, next_action_date="2026-12-01"), db_path=db_path)
    create_draft(Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, body="x"), db_path=db_path)
    add_task(Task(title="Late", due_date="2026-12-01"), db_path=db_path)
    counts = attention_counts(date.fromisoformat(AS_OF), db_path=db_path)
    assert (counts.due_followups, counts.pending_drafts, counts.overdue_tasks) == (1, 1, 1)

    page = _client(db_path, as_of=AS_OF).get("/crm").text
    assert page.count('class="nav-count') == 3


# --- CRM sorting ----------------------------------------------------------------------------------


def test_crm_sorting_keeps_empty_values_last(db_path: Path) -> None:
    add_lead(Lead(name="Small", deal_value=100), db_path=db_path)
    add_lead(Lead(name="NoValue"), db_path=db_path)
    add_lead(Lead(name="Big", deal_value=900), db_path=db_path)
    client = _client(db_path)

    def order(url: str) -> list[str]:
        html = client.get(url).text
        names = ("Small", "NoValue", "Big")
        return sorted(names, key=lambda n: html.index(f"<strong>{n}</strong>"))

    assert order("/crm?sort=value") == ["Big", "Small", "NoValue"]  # value defaults to descending
    assert order("/crm?sort=value&dir=asc") == ["Small", "Big", "NoValue"]
    assert order("/crm?sort=name") == ["Big", "NoValue", "Small"]
    html = client.get("/crm?sort=value").text
    assert "sort=value&amp;dir=asc" in html  # clicking again flips the direction
    assert client.get("/crm?sort=bogus&dir=sideways").status_code == 200


def test_sorting_survives_pagination_and_filters(db_path: Path) -> None:
    import_leads_csv("\n".join(["Name,Deal Value"] + [f"Lead {i:03d},{i}" for i in range(130)]), db_path=db_path)
    html = _client(db_path).get("/crm?sort=value&q=Lead").text
    assert "sort=value" in html and "page=2" in html and "q=Lead" in html
    assert html.index("Lead 129") < html.index("Lead 128")


# --- Desktop notifications ------------------------------------------------------------------------


def test_notification_text_and_sending(db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lead = add_lead(Lead(name="Due", email="due@acme.example", next_action_date="2026-12-20"), db_path=db_path)
    create_draft(Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, body="x"), db_path=db_path)
    ics = _ics(tmp_path / "cal.ics", AS_OF, ["due@acme.example"])
    title, body = build_notification(as_of=date.fromisoformat(AS_OF), ics_paths=[ics], db_path=db_path)
    assert "DeskPilot" in title
    assert "1 follow-up due" in body and "1 draft to review" in body and "1 meeting (1 with leads)" in body
    assert "http://127.0.0.1:8765/" in body

    empty_db = tmp_path / "empty.db"
    init_db(empty_db)
    _, quiet = build_notification(as_of=date.fromisoformat(AS_OF), ics_paths=[], db_path=empty_db)
    assert "Nothing due today" in quiet

    import deskpilot.notify as notify_mod

    calls: list[list[str]] = []
    monkeypatch.setattr(notify_mod.shutil, "which", lambda name: "/usr/bin/notify-send" if name == "notify-send" else None)
    monkeypatch.setattr(notify_mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    assert send_desktop_notification("T", "B") is True
    assert calls[0][0] == "notify-send" and calls[0][-2:] == ["T", "B"]

    monkeypatch.setattr(notify_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(notify_mod.sys, "platform", "linux")
    assert send_desktop_notification("T", "B") is False


def test_cli_notify_print(db_path: Path) -> None:
    add_lead(Lead(name="Due", next_action_date="2000-01-01"), db_path=db_path)
    result = CliRunner().invoke(cli_app, ["notify", "--print", "--db", str(db_path)])
    assert result.exit_code == 0, result.output
    assert "follow-up due" in result.output


# --- Weekly trend ---------------------------------------------------------------------------------


def test_weekly_trend_buckets_by_week(db_path: Path) -> None:
    lead = add_lead(Lead(name="Trend"), db_path=db_path)
    end = date.fromisoformat("2026-12-14")  # in the past, so no touch is future-dated
    for days_back in (0, 1, 8, 15):
        when = datetime.combine(end - timedelta(days=days_back), datetime.min.time(), tzinfo=timezone.utc).isoformat()
        record_touch(lead.id, direction="outbound", channel="email", occurred_at=when, db_path=db_path)
    points = compute_weekly_trend(4, as_of=end, db_path=db_path)
    assert [p.outreach_sent for p in points] == [0, 1, 1, 2]
    assert points[-1].week_end == end.isoformat() and points[0].week_start == (end - timedelta(days=27)).isoformat()
    with pytest.raises(ValueError):
        compute_weekly_trend(0, db_path=db_path)

    page = _client(db_path, as_of=AS_OF).get("/scorecard").text
    assert "Weekly Trend" in page and "trend-fill" in page
    result = CliRunner().invoke(cli_app, ["scorecard", "--weeks", "3", "--as-of", AS_OF, "--db", str(db_path)])
    assert result.exit_code == 0 and "Weekly Trend" in result.output


# --- Merge ------------------------------------------------------------------------------------------


def test_merge_leads_combines_everything(db_path: Path) -> None:
    keep = add_lead(Lead(name="Priya Nair", company="Acme", notes="Keeper note", next_action_date="2026-12-30"), db_path=db_path)
    dup = add_lead(
        Lead(name="Priya N", email="priya@acme.example", role="CTO", deal_value=5000, notes="Dup note", next_action_date="2026-12-24"),
        db_path=db_path,
    )
    update_lead_stage(dup.id, LeadStage.DISCOVERY, db_path=db_path)
    record_touch(dup.id, direction="inbound", channel="email", summary="Replied", occurred_at="2026-12-10T10:00:00+00:00", db_path=db_path)
    create_draft(Draft(lead_id=dup.id, draft_type=DraftType.EMAIL, body="dup draft"), db_path=db_path)
    update_lead(dup.id, next_action_date="2026-12-24", db_path=db_path)  # the reply set it to 12-10

    merged = merge_leads(keep.id, dup.id, db_path=db_path)
    assert merged.email == "priya@acme.example" and merged.role == "CTO" and merged.deal_value == 5000
    assert "Keeper note" in merged.notes and "Dup note" in merged.notes
    assert merged.stage == LeadStage.DISCOVERY
    assert merged.next_action_date == "2026-12-24"
    assert merged.last_contact_at == "2026-12-10T10:00:00+00:00"
    assert [t.summary for t in list_touches(keep.id, db_path=db_path)] == ["Replied"]
    assert all(d.lead_id == keep.id for d in list_drafts(db_path=db_path))
    assert [lead.id for lead in list_leads(db_path=db_path)] == [keep.id]
    assert "lead.merge" in _audit(db_path)
    with pytest.raises(DuplicateLeadError):  # duplicate keys now point at the kept lead
        add_lead(Lead(name="X", email="PRIYA@acme.example"), db_path=db_path)
    with pytest.raises(ValueError):
        merge_leads(keep.id, keep.id, db_path=db_path)
    with pytest.raises(LookupError):
        merge_leads(keep.id, 999, db_path=db_path)


def test_lost_does_not_override_active_stage(db_path: Path) -> None:
    keep = add_lead(Lead(name="Active", stage=LeadStage.REPLIED), db_path=db_path)
    lost = add_lead(Lead(name="Gone", stage=LeadStage.LOST), db_path=db_path)
    assert merge_leads(keep.id, lost.id, db_path=db_path).stage == LeadStage.REPLIED


def test_similar_leads_and_merge_route(db_path: Path) -> None:
    keep = add_lead(Lead(name="Priya Nair", company="Acme"), db_path=db_path)
    dup = add_lead(Lead(name="Priya Nair", company="Acme Labs"), db_path=db_path)
    add_lead(Lead(name="Someone Else"), db_path=db_path)
    assert [lead.id for lead in find_similar_leads(keep.id, db_path=db_path)] == [dup.id]

    client = _client(db_path)
    page = client.get(f"/crm/{keep.id}").text
    assert "Possible duplicates" in page and f"#{dup.id} Priya Nair" in page
    resp = client.post(f"/crm/{keep.id}/merge", data={"other_id": f"#{dup.id}"}, follow_redirects=False)
    assert resp.status_code == 303 and "Merged lead" in client.get(resp.headers["location"]).text
    resp = client.post(f"/crm/{keep.id}/merge", data={"other_id": "abc"}, follow_redirects=False)
    assert "Enter the number" in client.get(resp.headers["location"]).text


# --- Snippets ---------------------------------------------------------------------------------------


def test_snippet_crud_tool_and_web(db_path: Path) -> None:
    snippet = add_snippet("Intro", "I'm a principal architect.", db_path=db_path)
    update_snippet(snippet.id, "Intro v2", "Updated intro.", db_path=db_path)
    assert [(s.title, s.body) for s in list_snippets(db_path=db_path)] == [("Intro v2", "Updated intro.")]
    with pytest.raises(LookupError):
        update_snippet(999, "x", "y", db_path=db_path)

    client = _client(db_path)
    client.post("/snippets", data={"title": "CTA", "body": "Book a 20-minute call."})
    page = client.get("/drafts").text
    assert "Book a 20-minute call." in page and "snippet-body-" in page
    resp = client.post("/snippets", data={"title": "", "body": ""}, follow_redirects=False)
    assert resp.status_code == 303 and "/drafts?m=" in resp.headers["location"]
    lead = add_lead(Lead(name="Snippet Lead"), db_path=db_path)
    assert "CTA" in client.get(f"/crm/{lead.id}").text  # offered in Draft a Message
    cta = [s for s in list_snippets(db_path=db_path) if s.title == "CTA"][0]
    assert client.post(f"/snippets/{cta.id}/delete", follow_redirects=False).status_code == 303
    assert client.post("/snippets/999/delete").status_code == 404
    delete_snippet(snippet.id, db_path=db_path)
    assert list_snippets(db_path=db_path) == []
    assert {"snippet.add", "snippet.update", "snippet.delete"} <= set(_audit(db_path))


# --- Recycle bin --------------------------------------------------------------------------------------


def test_deleted_lead_restores_with_history_and_drafts(db_path: Path) -> None:
    lead = add_lead(Lead(name="Restore Me", email="r@acme.example", next_step="call"), db_path=db_path)
    draft = create_draft(Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, body="hello"), db_path=db_path)
    record_touch(lead.id, direction="outbound", channel="email", summary="intro", db_path=db_path)
    delete_lead(lead.id, db_path=db_path)
    assert list_leads(db_path=db_path) == [] and list_drafts(db_path=db_path) == []

    item = list_trash("lead", db_path=db_path)[0]
    assert item.label == "Restore Me"
    kind, restored_id = restore_from_trash(item.id, db_path=db_path)
    assert (kind, restored_id) == ("lead", lead.id)
    restored = get_lead(lead.id, db_path=db_path)
    assert restored.next_step == "call"
    assert [t.summary for t in list_touches(lead.id, db_path=db_path)] == ["intro"]
    assert [d.id for d in list_drafts(db_path=db_path)] == [draft.id]
    assert list_trash(db_path=db_path) == []
    with pytest.raises(DuplicateLeadError):  # keys restored too
        add_lead(Lead(name="Other", email="r@acme.example"), db_path=db_path)
    assert "trash.restore" in _audit(db_path)


def test_restore_refuses_to_create_duplicates(db_path: Path) -> None:
    lead = add_lead(Lead(name="Twin", email="twin@acme.example"), db_path=db_path)
    delete_lead(lead.id, db_path=db_path)
    add_lead(Lead(name="Twin again", email="twin@acme.example"), db_path=db_path)
    with pytest.raises(DuplicateLeadError):
        restore_from_trash(list_trash(db_path=db_path)[0].id, db_path=db_path)
    with pytest.raises(LookupError):
        restore_from_trash(999, db_path=db_path)


def test_draft_and_task_restore_and_web(db_path: Path) -> None:
    lead = add_lead(Lead(name="Owner"), db_path=db_path)
    draft = create_draft(Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, body="body"), db_path=db_path)
    delete_draft(draft.id, db_path=db_path)
    task = add_task(Task(title="Write post"), db_path=db_path)
    delete_task(task.id, db_path=db_path)

    client = _client(db_path)
    drafts_page = client.get("/drafts").text
    assert "Recently deleted (1)" in drafts_page
    trash = {item.kind: item for item in list_trash(db_path=db_path)}
    resp = client.post(f"/trash/{trash['draft'].id}/restore", data={"next_url": "/drafts"}, follow_redirects=False)
    assert resp.headers["location"].startswith("/drafts")
    assert [d.id for d in list_drafts(db_path=db_path)] == [draft.id]
    assert "Recently deleted (1)" in client.get("/tasks").text
    client.post(f"/trash/{trash['task'].id}/restore", data={"next_url": "/tasks"})
    assert [t.title for t in list_tasks(db_path=db_path)] == ["Write post"]

    resp = client.post(f"/crm/{lead.id}/delete", follow_redirects=False)
    assert "Recently deleted" in client.get(resp.headers["location"]).text
    lead_item = list_trash("lead", db_path=db_path)[0]
    resp = client.post(f"/trash/{lead_item.id}/restore", data={"next_url": "/evil"}, follow_redirects=False)
    assert resp.headers["location"].startswith(f"/crm/{lead.id}")
    resp = client.post("/trash/999/restore", data={"next_url": "/tasks"}, follow_redirects=False)
    assert resp.headers["location"].startswith("/tasks")


def test_old_trash_items_expire(db_path: Path) -> None:
    task = add_task(Task(title="Old"), db_path=db_path)
    delete_task(task.id, db_path=db_path)
    with get_connection(db_path) as conn:
        conn.execute("UPDATE trash SET deleted_at = '2000-01-01T00:00:00+00:00'")
    assert list_trash(db_path=db_path) == []


def test_cli_merge_draft_post_and_trash(db_path: Path) -> None:
    runner = CliRunner()
    a = add_lead(Lead(name="Keep"), db_path=db_path)
    b = add_lead(Lead(name="Dup", role="CTO"), db_path=db_path)
    result = runner.invoke(cli_app, ["lead", "merge", str(a.id), str(b.id), "--yes", "--db", str(db_path)])
    assert result.exit_code == 0 and "Merged" in result.output
    assert get_lead(a.id, db_path=db_path).role == "CTO"

    result = runner.invoke(cli_app, ["draft", "new", "--lead", str(a.id), "--type", "email", "--no-llm", "--db", str(db_path)])
    assert result.exit_code == 0 and "Queued draft" in result.output
    result = runner.invoke(cli_app, ["draft", "post", "--topic", "Onboarding", "--no-llm", "--db", str(db_path)])
    assert result.exit_code == 0 and "LinkedIn post draft" in result.output
    result = runner.invoke(cli_app, ["lead", "add", "--name", "Stepper", "--next-step", "send deck", "--db", str(db_path)])
    assert result.exit_code == 0

    result = runner.invoke(cli_app, ["trash", "list", "--db", str(db_path)])
    assert "merged into" in result.output
    trash_id = list_trash(db_path=db_path)[0].id
    result = runner.invoke(cli_app, ["trash", "restore", str(trash_id), "--db", str(db_path)])
    assert result.exit_code == 0 and "Restored lead" in result.output


# --- Layout ------------------------------------------------------------------------------------------


def test_stylesheet_has_narrow_screen_layout(db_path: Path) -> None:
    css = _client(db_path).get("/static/styles.css").text
    assert "@media (max-width: 820px)" in css and ".nav-count" in css


def test_sqlite_trash_kind_constraint(db_path: Path) -> None:
    with get_connection(db_path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO trash (kind, label, payload_json, deleted_at) VALUES ('bogus', 'x', '{}', 'now')")
