"""Phase 5 tests: robustness, closed-loop tracking, security, lead capture, and outcomes."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from deskpilot.brief import find_stale_leads, generate_morning_brief
from deskpilot.calendar_ics import format_event_time, load_calendar_events, parse_ics_events
from deskpilot.cli import app as cli_app
from deskpilot.db import SCHEMA_VERSION, get_connection, init_db, to_local_date
from deskpilot.llm import LocalLLMClient, strip_reasoning
from deskpilot.models import Draft, DraftStatus, DraftType, Lead, LeadStage, Offer
from deskpilot.tools import (
    DuplicateLeadError,
    InvalidDraftTransitionError,
    WebSearchError,
    add_lead,
    add_watched_folder,
    compute_scorecard,
    create_draft,
    export_leads_csv,
    find_calendar_lead_candidates,
    get_lead,
    import_calendar_leads,
    import_leads_csv,
    list_drafts,
    list_leads,
    list_touches,
    list_watched_folders,
    record_touch,
    search_local_docs,
    search_web,
    start_index_job,
    update_draft_status,
    update_lead,
)
from deskpilot.web import create_app


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def _audit_actions(db_path: Path) -> list[str]:
    with get_connection(db_path) as conn:
        return [row["action"] for row in conn.execute("SELECT action FROM audit_log ORDER BY id")]


def _client(db_path: Path, **kwargs: object) -> TestClient:
    return TestClient(create_app(db_path=db_path, **kwargs))  # type: ignore[arg-type]


# --- Schema migrations ----------------------------------------------------------------------


def test_migration_upgrades_v1_database_without_data_loss(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy)
    conn.executescript(
        """
        CREATE TABLE leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, company TEXT, role TEXT,
            linkedin_url TEXT, email TEXT, source TEXT,
            stage TEXT NOT NULL DEFAULT 'Connected', pain_point TEXT, next_action_date TEXT,
            last_contact_at TEXT, notes TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO leads (name, company, email) VALUES ('Legacy Lead', 'OldCo', 'not-an-email');
        """
    )
    conn.commit()
    conn.close()

    init_db(legacy)
    init_db(legacy)  # idempotent

    with get_connection(legacy) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        cols = {row[1] for row in conn.execute("PRAGMA table_info(leads)")}
        assert {"deal_value", "expected_close_date", "offer"} <= cols
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"touches", "index_jobs"} <= tables

    # Legacy rows with imperfect data (invalid email) still load.
    leads = list_leads(db_path=legacy)
    assert [lead.name for lead in leads] == ["Legacy Lead"]
    assert leads[0].deal_value is None


# --- Closed follow-up loop ------------------------------------------------------------------


def test_mark_sent_logs_touch_updates_lead_and_clears_stale(db_path: Path) -> None:
    old = (datetime.now(timezone.utc) - timedelta(days=10)).replace(microsecond=0).isoformat()
    lead = add_lead(
        Lead(name="Asha Kumar", company="Acme", linkedin_url="https://linkedin.com/in/asha", created_at=old),
        db_path=db_path,
    )
    assert [l.id for l in find_stale_leads(db_path=db_path)] == [lead.id]

    draft = create_draft(Draft(lead_id=lead.id, draft_type=DraftType.FOLLOW_UP, body="Hi Asha"), db_path=db_path)
    update_draft_status(draft.id, DraftStatus.APPROVED, db_path=db_path)  # type: ignore[arg-type]
    update_draft_status(draft.id, DraftStatus.SENT, db_path=db_path)  # type: ignore[arg-type]

    refreshed = get_lead(lead.id, db_path=db_path)  # type: ignore[arg-type]
    today = to_local_date(datetime.now(timezone.utc).isoformat())
    assert refreshed.last_contact_at is not None
    assert to_local_date(refreshed.last_contact_at) == today
    assert refreshed.next_action_date == (today + timedelta(days=4)).isoformat()  # type: ignore[operator]
    assert find_stale_leads(db_path=db_path) == []

    touches = list_touches(lead.id, db_path=db_path)
    assert len(touches) == 1
    assert touches[0].direction.value == "outbound"
    assert touches[0].channel.value == "linkedin"  # follow_up + LinkedIn URL known
    assert touches[0].draft_id == draft.id
    assert "touch.add" in _audit_actions(db_path)


def test_inbound_touch_advances_stage_and_makes_reply_due(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_FOLLOWUP_DAYS", "2")
    lead = add_lead(Lead(name="Ravi", company="Beta"), db_path=db_path)
    record_touch(lead.id, direction="outbound", channel="email", occurred_at="2026-12-10T10:00:00+00:00", db_path=db_path)  # type: ignore[arg-type]
    after_out = get_lead(lead.id, db_path=db_path)  # type: ignore[arg-type]
    assert after_out.next_action_date == "2026-12-12"
    assert after_out.stage == LeadStage.CONNECTED

    record_touch(lead.id, direction="inbound", channel="email", summary="Interested", occurred_at="2026-12-11T09:00:00+00:00", db_path=db_path)  # type: ignore[arg-type]
    after_in = get_lead(lead.id, db_path=db_path)  # type: ignore[arg-type]
    assert after_in.stage == LeadStage.REPLIED
    assert after_in.next_action_date == "2026-12-11"
    assert after_in.last_contact_at == "2026-12-11T09:00:00+00:00"

    # Back-dated touch never moves last_contact_at backwards or reschedules.
    record_touch(lead.id, direction="outbound", channel="call", occurred_at="2026-12-01T09:00:00+00:00", db_path=db_path)  # type: ignore[arg-type]
    after_old = get_lead(lead.id, db_path=db_path)  # type: ignore[arg-type]
    assert after_old.last_contact_at == "2026-12-11T09:00:00+00:00"
    assert after_old.next_action_date == "2026-12-11"

    # Explicit next date wins; stage change audited.
    record_touch(lead.id, direction="outbound", next_action_date="2027-01-05", db_path=db_path)  # type: ignore[arg-type]
    assert get_lead(lead.id, db_path=db_path).next_action_date == "2027-01-05"  # type: ignore[arg-type]
    assert "lead.update_stage" in _audit_actions(db_path)


def test_stale_excludes_leads_with_scheduled_followups(db_path: Path) -> None:
    add_lead(Lead(name="Scheduled", next_action_date="2026-12-30", created_at="2026-12-01T09:00:00+00:00"), db_path=db_path)
    quiet = add_lead(Lead(name="Quiet", created_at="2026-12-01T09:00:00+00:00"), db_path=db_path)
    assert [l.id for l in find_stale_leads(as_of="2026-12-19", db_path=db_path)] == [quiet.id]


# --- Draft lifecycle ------------------------------------------------------------------------


def test_draft_transitions_enforced_and_restore(db_path: Path) -> None:
    draft = create_draft(Draft(draft_type=DraftType.LINKEDIN_POST, body="Post"), db_path=db_path)
    with pytest.raises(InvalidDraftTransitionError):
        update_draft_status(draft.id, DraftStatus.SENT, db_path=db_path)  # type: ignore[arg-type]
    update_draft_status(draft.id, DraftStatus.REJECTED, db_path=db_path)  # type: ignore[arg-type]
    restored = update_draft_status(draft.id, DraftStatus.PENDING_APPROVAL, db_path=db_path)  # type: ignore[arg-type]
    assert restored.status == DraftStatus.PENDING_APPROVAL
    update_draft_status(draft.id, DraftStatus.APPROVED, db_path=db_path)  # type: ignore[arg-type]
    update_draft_status(draft.id, DraftStatus.SENT, db_path=db_path)  # type: ignore[arg-type]
    with pytest.raises(InvalidDraftTransitionError):
        update_draft_status(draft.id, DraftStatus.APPROVED, db_path=db_path)  # type: ignore[arg-type]

    client = _client(db_path)
    assert client.post(f"/drafts/{draft.id}/approve").status_code == 409


def test_draft_edit_before_approval(db_path: Path) -> None:
    draft = create_draft(Draft(draft_type=DraftType.EMAIL, body="Old text"), db_path=db_path)
    client = _client(db_path)
    res = client.post(f"/drafts/{draft.id}/edit", data={"body": "New text", "subject": "Hello"})
    assert res.status_code == 200
    stored = list_drafts(db_path=db_path)[0]
    assert stored.body == "New text" and stored.subject == "Hello"
    assert "draft.edit" in _audit_actions(db_path)


def test_brief_does_not_queue_duplicate_drafts(db_path: Path) -> None:
    first = add_lead(Lead(name="Due One", next_action_date="2026-12-18"), db_path=db_path)
    second = add_lead(Lead(name="Due Two", next_action_date="2026-12-19"), db_path=db_path)

    r1 = generate_morning_brief(as_of="2026-12-19", save_draft=True, use_llm=False, ics_paths=[], db_path=db_path)
    r2 = generate_morning_brief(as_of="2026-12-19", save_draft=True, use_llm=False, ics_paths=[], db_path=db_path)
    r3 = generate_morning_brief(as_of="2026-12-19", save_draft=True, use_llm=False, ics_paths=[], db_path=db_path)

    assert r1.saved_draft is not None and r1.saved_draft.lead_id == first.id
    assert r2.saved_draft is not None and r2.saved_draft.lead_id == second.id
    assert r3.saved_draft is None and "already has an unsent draft" in (r3.draft_skipped_reason or "")
    assert len(list_drafts(db_path=db_path)) == 2


def test_brief_post_redirects_and_flash_shows_once(db_path: Path) -> None:
    add_lead(Lead(name="Due", next_action_date="2026-12-18"), db_path=db_path)
    client = _client(db_path, ics_paths=[], as_of="2026-12-19")
    res = client.post("/brief/draft", follow_redirects=False)
    assert res.status_code == 303
    location = res.headers["location"]
    page = client.get(location)
    assert "Queued draft #1" in page.text
    assert "Queued draft #1" not in client.get(location).text  # flash consumed


# --- Security -------------------------------------------------------------------------------


def test_host_and_origin_guards(db_path: Path) -> None:
    lead = add_lead(Lead(name="Target"), db_path=db_path)
    client = _client(db_path)

    assert client.get("/crm", headers={"Host": "evil.example"}).status_code == 400
    blocked = client.post(f"/crm/{lead.id}/delete", headers={"Origin": "https://evil.example"})
    assert blocked.status_code == 403
    blocked_fetch = client.post(f"/crm/{lead.id}/delete", headers={"Sec-Fetch-Site": "cross-site"})
    assert blocked_fetch.status_code == 403
    assert len(list_leads(db_path=db_path)) == 1

    page = client.get("/crm")
    assert page.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]

    ok = client.post(
        f"/crm/{lead.id}/delete",
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
    )
    assert ok.status_code == 200
    assert list_leads(db_path=db_path) == []


def test_default_allowed_hosts_are_localhost_only(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DESKPILOT_ALLOWED_HOSTS", raising=False)
    client = _client(db_path)
    assert client.get("/").status_code == 400  # TestClient's Host: testserver is not localhost
    assert client.get("/", headers={"Host": "127.0.0.1:8765"}).status_code == 200


def test_knowledge_refuses_root_and_home(db_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing"):
        add_watched_folder("/", db_path=db_path)
    with pytest.raises(ValueError, match="Refusing"):
        add_watched_folder(str(Path.home()), db_path=db_path)


# --- Lead data quality ----------------------------------------------------------------------


def test_duplicate_detection_and_contact_validation(db_path: Path) -> None:
    lead = add_lead(
        Lead(name="Priya Nair", company="Acme Labs", email="Priya@Acme.io", linkedin_url="https://www.linkedin.com/in/priya/"),
        db_path=db_path,
    )
    with pytest.raises(DuplicateLeadError) as exc:
        add_lead(Lead(name="P N", email="priya@acme.io"), db_path=db_path)
    assert exc.value.existing_id == lead.id
    with pytest.raises(DuplicateLeadError):
        add_lead(Lead(name="Other", linkedin_url="linkedin.com/in/priya?trk=abc"), db_path=db_path)
    with pytest.raises(DuplicateLeadError):
        add_lead(Lead(name=" priya  nair ", company="ACME LABS"), db_path=db_path)

    with pytest.raises(ValueError, match="http"):
        add_lead(Lead(name="Bad Link", linkedin_url="javascript:alert(1)"), db_path=db_path)
    with pytest.raises(ValueError, match="email"):
        add_lead(Lead(name="Bad Mail", email="nope"), db_path=db_path)

    other = add_lead(Lead(name="Second", email="second@x.io"), db_path=db_path)
    with pytest.raises(DuplicateLeadError):
        update_lead(other.id, email="priya@acme.io", db_path=db_path)  # type: ignore[arg-type]

    client = _client(db_path)
    res = client.post("/crm/leads", data={"name": "Dup", "email": "PRIYA@acme.io"})
    assert res.status_code == 400
    assert "Duplicate lead" in res.text


def test_update_lead_clears_fields_and_web_semantics(db_path: Path) -> None:
    lead = add_lead(
        Lead(name="Clear Me", company="C", next_action_date="2026-12-20", deal_value=5000, offer=Offer.CONSULTING),
        db_path=db_path,
    )
    cleared = update_lead(lead.id, next_action_date=None, deal_value=None, db_path=db_path)  # type: ignore[arg-type]
    assert cleared.next_action_date is None and cleared.deal_value is None
    assert cleared.company == "C" and cleared.offer == Offer.CONSULTING

    client = _client(db_path)
    # Field present but blank clears; absent fields are kept.
    client.post(f"/crm/{lead.id}/edit", data={"company": "", "deal_value": "12,500"})
    after = get_lead(lead.id, db_path=db_path)  # type: ignore[arg-type]
    assert after.company is None
    assert after.deal_value == 12500
    assert after.offer == Offer.CONSULTING

    with get_connection(db_path) as conn:
        payloads = [json.loads(r["payload_json"]) for r in conn.execute("SELECT payload_json FROM audit_log WHERE action='lead.update'")]
    assert payloads[-1]["fields"] == ["company", "deal_value"]


def test_lead_detail_page_and_touch_route(db_path: Path) -> None:
    lead = add_lead(Lead(name="Detail Person", company="D", email="d@d.io"), db_path=db_path)
    client = _client(db_path, as_of="2026-12-19")
    page = client.get(f"/crm/{lead.id}")
    assert page.status_code == 200 and "Log Activity" in page.text

    res = client.post(
        f"/crm/{lead.id}/touch",
        data={"direction": "inbound", "channel": "email", "summary": "Wants a demo", "next_url": f"/crm/{lead.id}"},
    )
    assert res.status_code == 200
    assert "Logged reply" in res.text and "Wants a demo" in res.text
    assert get_lead(lead.id, db_path=db_path).stage == LeadStage.REPLIED  # type: ignore[arg-type]

    bad = client.post(f"/crm/{lead.id}/touch", data={"direction": "sideways", "next_url": f"/crm/{lead.id}"})
    assert bad.status_code == 400
    assert client.get("/crm/9999").status_code == 404


def test_crm_search_offer_filter_and_accounts_view(db_path: Path) -> None:
    add_lead(Lead(name="A1", company="Acme", offer=Offer.PRODUCT, deal_value=100, pain_point="manual reporting"), db_path=db_path)
    add_lead(Lead(name="A2", company="acme ", offer=Offer.CONSULTING, deal_value=50), db_path=db_path)
    add_lead(Lead(name="B1", company="Beta"), db_path=db_path)
    client = _client(db_path)
    assert "A1" in client.get("/crm?q=reporting").text and "B1" not in client.get("/crm?q=reporting").text
    consulting = client.get("/crm?offer=Consulting").text
    assert "A2" in consulting and ">A1<" not in consulting
    accounts = client.get("/crm?view=accounts").text
    assert "Accounts (2)" in accounts and "150" in accounts


# --- CSV import / export --------------------------------------------------------------------

LINKEDIN_EXPORT = """Notes:
"When exporting your connection data, you may notice that some of the email addresses are missing."

First Name,Last Name,URL,Email Address,Company,Position,Connected On
Meera,Iyer,https://www.linkedin.com/in/meera-iyer,,Kite Systems,CTO,12 Dec 2026
Arjun,Das,https://www.linkedin.com/in/arjundas,arjun@flow.io,FlowOps,VP Engineering,01 Nov 2026
Meera,Iyer,https://www.linkedin.com/in/meera-iyer/,,Kite Systems,CTO,12 Dec 2026
"""


def test_linkedin_connections_import_dry_run_and_duplicates(db_path: Path) -> None:
    preview = import_leads_csv(LINKEDIN_EXPORT, dry_run=True, db_path=db_path)
    assert preview.detected_format == "linkedin_connections"
    assert preview.total_rows == 3 and preview.would_create == 3
    assert list_leads(db_path=db_path) == []

    report = import_leads_csv(LINKEDIN_EXPORT, db_path=db_path)
    assert len(report.created) == 2
    assert len(report.duplicates) == 1  # repeated row within the same file
    leads = {lead.name: lead for lead in list_leads(db_path=db_path)}
    assert leads["Meera Iyer"].source == "LinkedIn"
    assert leads["Meera Iyer"].role == "CTO"
    assert "connected on 12 Dec 2026" in (leads["Meera Iyer"].notes or "")
    assert leads["Arjun Das"].email == "arjun@flow.io"

    again = import_leads_csv(LINKEDIN_EXPORT, db_path=db_path)
    assert again.created == [] and len(again.duplicates) == 3
    assert "lead.import" in _audit_actions(db_path)


def test_generic_csv_import_errors_and_export_is_formula_safe(db_path: Path) -> None:
    text = (
        "Name,Company,Stage,Offer,Deal Value,Next Action Date,Email\n"
        "Good One,G1,Discovery,consulting,\"₹2,50,000\",2026-12-24,good@g1.io\n"
        "Bad Stage,G2,Negotiating,,,,\n"
        "=HYPERLINK(\"http://x\"),G3,,,,,\n"
    )
    report = import_leads_csv(text, db_path=db_path)
    assert len(report.created) == 2
    assert len(report.errors) == 1 and "Unknown stage" in report.errors[0].reason
    good = next(l for l in list_leads(db_path=db_path) if l.name == "Good One")
    assert good.stage == LeadStage.DISCOVERY and good.offer == Offer.CONSULTING
    assert good.deal_value == 250000

    exported = export_leads_csv(db_path=db_path)
    rows = list(csv.DictReader(io.StringIO(exported)))
    names = {row["name"] for row in rows}
    assert "'=HYPERLINK(\"http://x\")" in names  # neutralized for spreadsheets
    assert rows[0]["deal_value"] == "250000.0"


def test_web_import_and_export_routes(db_path: Path) -> None:
    client = _client(db_path)
    res = client.post(
        "/crm/import",
        files={"file": ("connections.csv", LINKEDIN_EXPORT.encode("utf-8"), "text/csv")},
        data={"dry_run": "1"},
    )
    assert res.status_code == 200 and "dry run" in res.text and list_leads(db_path=db_path) == []
    client.post("/crm/import", files={"file": ("c.csv", LINKEDIN_EXPORT.encode("utf-8"), "text/csv")})
    assert len(list_leads(db_path=db_path)) == 2
    export = client.get("/crm/export.csv")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    assert "Meera Iyer" in export.text


# --- Calendar -------------------------------------------------------------------------------

CAL = (
    "BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
    "BEGIN:VEVENT\r\nUID:standup\r\nDTSTART;TZID=America/New_York:20261201T090000\r\n"
    "DTEND;TZID=America/New_York:20261201T093000\r\nRRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR,SA\r\n"
    "SUMMARY:NY standup\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nUID:cancel\r\nDTSTART:20261219T050000Z\r\nSTATUS:CANCELLED\r\nSUMMARY:Cancelled call\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nUID:offsite\r\nDTSTART;VALUE=DATE:20261218\r\nDTEND;VALUE=DATE:20261221\r\nSUMMARY:Offsite\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nUID:early\r\nDTSTART:20261218T200000Z\r\nDTEND:20261218T203000Z\r\n"
    "SUMMARY:Discovery: Kite Systems\r\nORGANIZER;CN=Me:mailto:me@mycompany.com\r\n"
    "ATTENDEE;CN=Meera Iyer:mailto:meera@kitesystems.io\r\nATTENDEE;CN=Colleague:mailto:pal@mycompany.com\r\n"
    "ATTENDEE:mailto:someone@gmail.com\r\nEND:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)


def test_calendar_recurrence_timezones_cancellations_multiday(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_TIMEZONE", "Asia/Kolkata")
    events = parse_ics_events(CAL, "2026-12-19")
    summaries = [e.summary for e in events]
    assert summaries == ["Offsite", "Discovery: Kite Systems", "NY standup"]
    assert "Cancelled call" not in summaries
    by_name = {e.summary: e for e in events}
    assert format_event_time(by_name["NY standup"]) == "19:30–20:00"  # 09:00 EST -> IST
    assert format_event_time(by_name["Discovery: Kite Systems"]) == "01:30–02:00"  # 20:00Z on 18th -> IST 19th
    assert by_name["Offsite"].all_day is True

    monkeypatch.setenv("DESKPILOT_TIMEZONE", "UTC")
    utc_names = [e.summary for e in parse_ics_events(CAL, "2026-12-19")]
    assert "Discovery: Kite Systems" not in utc_names  # it is still the 18th in UTC


def test_malformed_calendar_is_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    bad = tmp_path / "bad.ics"
    bad.write_text("BEGIN:VCALENDAR\nTHIS IS NOT ICS\n", encoding="utf-8")
    good = tmp_path / "good.ics"
    good.write_text(CAL, encoding="utf-8")
    events = load_calendar_events("2026-12-19", ics_paths=[bad, good])
    assert any(e.summary == "NY standup" for e in events)


def test_calendar_attendees_become_lead_candidates(tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_OWNER_EMAILS", "me@mycompany.com")
    ics = tmp_path / "cal.ics"
    ics.write_text(CAL, encoding="utf-8")
    add_lead(Lead(name="Known", email="someone@gmail.com"), db_path=db_path)

    candidates = find_calendar_lead_candidates(as_of=date(2026, 12, 19), ics_paths=[ics], db_path=db_path)
    assert [c.email for c in candidates] == ["meera@kitesystems.io"]
    assert candidates[0].name == "Meera Iyer" and candidates[0].company == "Kitesystems"

    report = import_calendar_leads(candidates, db_path=db_path)
    assert len(report.created) == 1
    created = get_lead(report.created[0], db_path=db_path)
    assert created.stage == LeadStage.DISCOVERY and created.source == "Calendar"

    client = _client(db_path, ics_paths=[ics], as_of="2026-12-19")
    assert "No new external attendees" in client.get("/crm/import/calendar").text


# --- Scorecard outcomes & timezone ----------------------------------------------------------


def test_scorecard_outcomes_pipeline_and_offers(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_WEEKLY_OUTREACH_TARGET", "14")
    today = to_local_date(datetime.now(timezone.utc).isoformat())
    a = add_lead(Lead(name="A", offer=Offer.PRODUCT, deal_value=1000), db_path=db_path)
    b = add_lead(Lead(name="B", offer=Offer.CONSULTING, deal_value=5000), db_path=db_path)
    c = add_lead(Lead(name="C", offer=Offer.CONSULTING, deal_value=2000), db_path=db_path)

    for lead in (a, b, c):
        record_touch(lead.id, direction="outbound", db_path=db_path)  # type: ignore[arg-type]
    record_touch(b.id, direction="inbound", db_path=db_path)  # type: ignore[arg-type]
    update_lead(b.id, stage="Discovery", db_path=db_path)  # type: ignore[arg-type]
    update_lead(c.id, stage="Closed", db_path=db_path)  # type: ignore[arg-type]

    s = compute_scorecard(days=7, as_of=today, db_path=db_path)
    assert s.outreach_sent == 3 and s.outreach_target == 14
    assert s.leads_contacted == 3 and s.replies_received == 1
    assert s.reply_rate == pytest.approx(1 / 3)
    assert s.stage_entries["Replied"] == 1  # auto-advance on reply
    assert s.discovery_calls == 1 and s.deals_won == 1 and s.won_value == 2000
    assert s.open_leads == 2 and s.open_pipeline_value == 6000
    assert s.pipeline_by_stage["Discovery"] == {"count": 1, "value": 5000.0}
    assert s.by_offer["Consulting"]["won_value"] == 2000
    assert s.by_offer["Product"]["open"] == 1

    page = _client(db_path).get("/scorecard")
    assert "Reply Rate" in page.text and "33%" in page.text and "Product vs Consulting" in page.text

    res = CliRunner().invoke(cli_app, ["scorecard", "--db", str(db_path)])
    assert res.exit_code == 0 and "| Outreach sent (target 14) | 3 |" in res.stdout


def test_local_timezone_dates_for_windows(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_TIMEZONE", "Asia/Kolkata")
    add_lead(Lead(name="Late", created_at="2026-12-18T20:00:00+00:00"), db_path=db_path)  # 01:30 IST on 19th
    assert compute_scorecard(days=1, as_of="2026-12-19", db_path=db_path).leads_added == 1
    monkeypatch.setenv("DESKPILOT_TIMEZONE", "UTC")
    assert compute_scorecard(days=1, as_of="2026-12-19", db_path=db_path).leads_added == 0


# --- LLM ------------------------------------------------------------------------------------


def test_reasoning_blocks_are_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    assert strip_reasoning("<think>plan it</think>\n\nHi Asha") == "Hi Asha"
    assert strip_reasoning("plan...</think>Hello") == "Hello"
    assert strip_reasoning("<think>never closed") == ""

    class _Resp:
        def __init__(self, body: str) -> None:
            self._body = body.encode()

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    payload = json.dumps({"choices": [{"message": {"content": "<think>x</think>Final answer"}}]})
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(payload))
    assert LocalLLMClient(base_url="http://x").generate("s", "u") == "Final answer"


# --- Knowledge base -------------------------------------------------------------------------


def test_background_index_job_and_pruning(tmp_path: Path, db_path: Path) -> None:
    folder = tmp_path / "kb"
    folder.mkdir()
    (folder / "keep.md").write_text("# Keep\nonboarding handoff playbook", encoding="utf-8")
    doomed = folder / "doomed.md"
    doomed.write_text("# Doomed\nobsolete pricing sheet", encoding="utf-8")

    watched = add_watched_folder(folder, db_path=db_path)
    job = start_index_job(watched.id, db_path=db_path, background=True)
    for _ in range(100):
        refreshed = list_watched_folders(db_path=db_path)[0]
        if refreshed.latest_job and refreshed.latest_job.status == "done":
            break
        time.sleep(0.05)
    assert refreshed.latest_job is not None and refreshed.latest_job.id == job.id
    assert refreshed.latest_job.status == "done"
    assert refreshed.document_count == 2
    assert search_local_docs("obsolete", db_path=db_path)

    doomed.unlink()
    rerun = start_index_job(watched.id, db_path=db_path, background=False)
    assert rerun.summary is not None and rerun.summary["removed"] == 1
    assert search_local_docs("obsolete", db_path=db_path) == []
    assert list_watched_folders(db_path=db_path)[0].document_count == 1


def test_web_search_can_be_disabled(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_WEB_SEARCH_ENABLED", "false")
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    with pytest.raises(WebSearchError, match="disabled"):
        search_web("anything", db_path=db_path)


# --- CLI ------------------------------------------------------------------------------------


def test_cli_touch_update_import_export_send_and_backup(tmp_path: Path, db_path: Path) -> None:
    runner = CliRunner()
    db = str(db_path)

    res = runner.invoke(cli_app, ["lead", "add", "--name", "Cli Lead", "--offer", "Consulting", "--deal-value", "900", "--next-action-date", "2026-12-20", "--db", db])
    assert res.exit_code == 0, res.stdout
    dup = runner.invoke(cli_app, ["lead", "add", "--name", "cli lead", "--db", db])
    assert dup.exit_code == 0  # no company -> name alone is not a duplicate key

    res = runner.invoke(cli_app, ["lead", "touch", "1", "--direction", "inbound", "--channel", "email", "--summary", "Replied", "--db", db])
    assert res.exit_code == 0 and "[Replied]" in res.stdout

    res = runner.invoke(cli_app, ["lead", "update", "1", "--clear", "next_action_date", "--company", "NewCo", "--db", db])
    assert res.exit_code == 0
    lead = get_lead(1, db_path=db_path)
    assert lead.next_action_date is None and lead.company == "NewCo"

    res = runner.invoke(cli_app, ["lead", "show", "1", "--db", db])
    assert res.exit_code == 0 and "<- received via email: Replied" in res.stdout

    csv_file = tmp_path / "conn.csv"
    csv_file.write_text(LINKEDIN_EXPORT, encoding="utf-8")
    res = runner.invoke(cli_app, ["lead", "import", str(csv_file), "--dry-run", "--db", db])
    assert res.exit_code == 0 and "Would create: 3" in res.stdout
    res = runner.invoke(cli_app, ["lead", "import", str(csv_file), "--db", db])
    assert "Created: 2" in res.stdout

    out = tmp_path / "out" / "leads.csv"
    res = runner.invoke(cli_app, ["lead", "export", "--out", str(out), "--db", db])
    assert res.exit_code == 0 and "Meera Iyer" in out.read_text(encoding="utf-8")

    draft = create_draft(Draft(lead_id=1, draft_type=DraftType.EMAIL, body="Hi"), db_path=db_path)
    res = runner.invoke(cli_app, ["draft", "send", str(draft.id), "--db", db])
    assert res.exit_code == 1 and "cannot move" in res.output
    runner.invoke(cli_app, ["draft", "approve", str(draft.id), "--db", db])
    res = runner.invoke(cli_app, ["draft", "send", str(draft.id), "--db", db])
    assert res.exit_code == 0 and "Next follow-up for Cli Lead" in res.stdout

    backups = tmp_path / "bk"
    res = runner.invoke(cli_app, ["backup", "--dir", str(backups), "--keep", "1", "--db", db])
    assert res.exit_code == 0 and "integrity ok" in res.stdout
    files = list(backups.glob("deskpilot-*.db"))
    assert len(files) == 1
    with sqlite3.connect(files[0]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 4


# --- Second-pass hardening -------------------------------------------------------------------


def test_v2_database_gets_match_keys_backfilled(tmp_path: Path) -> None:
    path = tmp_path / "v2.db"
    init_db(path)
    with get_connection(path) as conn:
        conn.execute(
            "INSERT INTO leads (name, company, email, linkedin_url, stage) VALUES (?, ?, ?, ?, 'Connected')",
            ("Old Lead", "OldCo", "Old@Example.com", "https://www.linkedin.com/in/old-lead/"),
        )
        conn.execute("UPDATE leads SET email_key = NULL, linkedin_key = NULL, name_company_key = NULL")
        conn.execute("PRAGMA user_version = 2")
    init_db(path)
    with get_connection(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        row = conn.execute("SELECT email_key, linkedin_key, name_company_key FROM leads").fetchone()
    assert row["email_key"] == "old@example.com"
    assert row["linkedin_key"] and "old-lead" in row["linkedin_key"]
    assert row["name_company_key"]
    with pytest.raises(DuplicateLeadError):
        add_lead(Lead(name="Someone Else", email="old@example.com"), db_path=path)


def test_duplicate_keys_follow_updates(db_path: Path) -> None:
    lead = add_lead(Lead(name="Asha", company="Acme", email="asha@acme.com"), db_path=db_path)
    update_lead(lead.id, email="asha@newco.com", db_path=db_path)
    # Old address is free again; the new one is taken.
    add_lead(Lead(name="Other Person", email="asha@acme.com"), db_path=db_path)
    with pytest.raises(DuplicateLeadError):
        add_lead(Lead(name="Third", email="ASHA@newco.com"), db_path=db_path)


def test_bulk_import_is_fast(db_path: Path) -> None:
    rows = ["Name,Company,Email"] + [f"Person {i},Company {i % 50},p{i}@example.com" for i in range(1500)]
    started = time.perf_counter()
    report = import_leads_csv("\n".join(rows), db_path=db_path)
    elapsed = time.perf_counter() - started
    assert len(report.created) == 1500
    assert elapsed < 5, f"import took {elapsed:.1f}s"
    again = import_leads_csv("\n".join(rows[:11]), db_path=db_path)
    assert len(again.duplicates) == 10 and not again.created


def test_search_treats_like_wildcards_literally(db_path: Path) -> None:
    add_lead(Lead(name="Plain Name"), db_path=db_path)
    add_lead(Lead(name="under_score"), db_path=db_path)
    add_lead(Lead(name="Hundred 100%"), db_path=db_path)
    assert [lead.name for lead in list_leads(query="_", db_path=db_path)] == ["under_score"]
    assert [lead.name for lead in list_leads(query="%", db_path=db_path)] == ["Hundred 100%"]


def test_future_touch_is_rejected(db_path: Path) -> None:
    lead = add_lead(Lead(name="Futuristic"), db_path=db_path)
    future = (datetime.now(timezone.utc) + timedelta(days=3)).date().isoformat()
    with pytest.raises(ValueError, match="future"):
        record_touch(lead.id, direction="outbound", channel="email", occurred_at=future, db_path=db_path)
    assert list_touches(lead.id, db_path=db_path) == []


def test_unsafe_linkedin_url_is_not_rendered_as_link(db_path: Path) -> None:
    lead = add_lead(Lead(name="Legacy Link"), db_path=db_path)
    with get_connection(db_path) as conn:  # simulate a pre-validation legacy row
        conn.execute("UPDATE leads SET linkedin_url = 'javascript:alert(1)' WHERE id = ?", (lead.id,))
    html = _client(db_path).get(f"/crm/{lead.id}").text
    assert 'href="javascript:' not in html
    assert "javascript:alert(1)" in html


def test_add_form_is_repopulated_after_error_and_zero_deal_value(db_path: Path) -> None:
    client = _client(db_path)
    existing = add_lead(Lead(name="Known", email="known@example.com"), db_path=db_path)
    resp = client.post(
        "/crm/leads",
        data={"name": "Typed Name", "company": "TypedCo", "email": "known@example.com", "notes": "keep me", "stage": "Replied"},
    )
    assert resp.status_code == 400
    assert 'value="Typed Name"' in resp.text and "keep me" in resp.text
    assert f'href="/crm/{existing.id}"' in resp.text
    assert '<option value="Replied" selected' in resp.text

    resp = client.post("/crm/leads", data={"name": "Free Pilot", "deal_value": "0"}, follow_redirects=False)
    assert resp.status_code == 303
    pilot = [lead for lead in list_leads(db_path=db_path) if lead.name == "Free Pilot"][0]
    assert pilot.deal_value == 0


def test_crm_pagination(db_path: Path) -> None:
    import_leads_csv("\n".join(["Name"] + [f"Lead {i:03d}" for i in range(130)]), db_path=db_path)
    client = _client(db_path)
    first = client.get("/crm").text
    assert "Page 1 of 2" in first and "page=2" in first
    second = client.get("/crm?page=2").text
    assert "Page 2 of 2" in second
    assert client.get("/crm?page=abc").status_code == 200
    assert "Page 2 of 2" in client.get("/crm?page=99").text


def test_brief_snooze_moves_followup(db_path: Path) -> None:
    today_str = datetime.now(timezone.utc).date().isoformat()
    lead = add_lead(Lead(name="Due Today", next_action_date=today_str), db_path=db_path)
    client = _client(db_path)
    page = client.get("/").text
    assert "Snooze 3d" in page
    target = (date.fromisoformat(today_str) + timedelta(days=3)).isoformat()
    resp = client.post(
        f"/crm/{lead.id}/edit",
        data={"next_url": "/", "snooze": "1", "next_action_date": target},
        follow_redirects=False,
    )
    assert resp.status_code == 303 and resp.headers["location"].startswith("/?")
    updated = get_lead(lead.id, db_path=db_path)
    assert updated.next_action_date == target
    assert updated.name == "Due Today"  # other fields untouched
    assert "Snoozed follow-up" in client.get(resp.headers["location"]).text


def test_task_edit_route_and_tool(db_path: Path) -> None:
    from deskpilot.tools import add_task, list_tasks
    from deskpilot.models import Task

    task = add_task(Task(title="Write case study", goal="Credibility", due_date="2026-12-30"), db_path=db_path)
    client = _client(db_path)
    assert f'/tasks/{task.id}/edit' in client.get("/tasks").text
    resp = client.post(
        f"/tasks/{task.id}/edit",
        data={"title": "Write product case study", "goal": "", "due_date": "", "priority": "High"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    edited = [t for t in list_tasks(db_path=db_path) if t.id == task.id][0]
    assert edited.title == "Write product case study"
    assert edited.goal is None and edited.due_date is None
    assert edited.priority.value == "High"
    assert "task.update" in _audit_actions(db_path)
    assert client.post("/tasks/9999/edit", data={"title": "x"}).status_code == 404
    assert client.post(f"/tasks/{task.id}/edit", data={"title": "x", "due_date": "not-a-date"}).status_code == 400


def test_web_search_drops_non_http_urls(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    payload = json.dumps(
        {
            "results": [
                {"url": "javascript:alert(1)", "title": "bad", "content": "x"},
                {"url": "https://example.com/good", "title": "good", "content": "y"},
            ]
        }
    ).encode()

    class _Resp(io.BytesIO):
        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp(payload))
    result = search_web("deskpilot test", api_key="dummy", db_path=db_path)
    assert [item.url for item in result.results] == ["https://example.com/good"]


def test_calendar_parse_is_cached_until_file_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import deskpilot.calendar_ics as cal

    ics = tmp_path / "cal.ics"
    body = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:a\r\nSUMMARY:{s}\r\n"
        "DTSTART:20261220T090000Z\r\nDTEND:20261220T093000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    ics.write_text(body.format(s="First"))
    calls = {"n": 0}
    real = cal.Calendar.from_ical

    def counting(text: str) -> object:
        calls["n"] += 1
        return real(text)

    monkeypatch.setattr(cal.Calendar, "from_ical", staticmethod(counting))
    assert [e.summary for e in load_calendar_events("2026-12-20", ics_paths=[ics])] == ["First"]
    load_calendar_events("2026-12-20", ics_paths=[ics])
    assert calls["n"] == 1
    ics.write_text(body.format(s="Second, longer title"))
    assert [e.summary for e in load_calendar_events("2026-12-20", ics_paths=[ics])] == ["Second, longer title"]
    assert calls["n"] == 2


def test_init_repairs_stale_match_keys(db_path: Path) -> None:
    lead = add_lead(Lead(name="Hand Edited", email="first@example.com"), db_path=db_path)
    with get_connection(db_path) as conn:  # e.g. edited by an older DeskPilot still running
        conn.execute("UPDATE leads SET email = 'second@example.com' WHERE id = ?", (lead.id,))
    init_db(db_path)
    with pytest.raises(DuplicateLeadError):
        add_lead(Lead(name="Another", email="second@example.com"), db_path=db_path)
