"""Unit tests for weekday injection, weekly sales scorecard, and local .ics calendar sync."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deskpilot.brief import generate_morning_brief
from deskpilot.calendar_ics import format_event_time, load_calendar_events, parse_ics_events
from deskpilot.cli import app
from deskpilot.db import init_db
from deskpilot.models import (
    Draft,
    DraftStatus,
    DraftType,
    Lead,
    LeadStage,
    Task,
    TaskPriority,
    TaskStatus,
)
from deskpilot.tools import add_lead, add_task, compute_scorecard, create_draft


class _CaptureLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.system_prompt = ""
        self.user_prompt = ""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self.response


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def test_exact_weekday_injected_into_deterministic_and_llm_brief(db_path: Path) -> None:
    det = generate_morning_brief(as_of="2026-12-19", use_llm=False, db_path=db_path)
    assert "# Daily Sales Morning Brief — Saturday, 2026-12-19" in det.markdown

    llm = _CaptureLLM("# Daily Sales Morning Brief — Saturday, 2026-12-19\nFocus on replies.")
    enriched = generate_morning_brief(
        as_of="2026-12-19",
        use_llm=True,
        llm=llm,
        db_path=db_path,
    )
    assert enriched.used_llm is True
    assert "do not alter or guess the weekday" in llm.system_prompt.lower()
    assert "Saturday, 2026-12-19" in llm.user_prompt
    assert "do not alter or guess the weekday" in llm.user_prompt.lower()
    assert "## Today's Calendar" in llm.user_prompt


def test_compute_scorecard_7_day_window_and_cli(db_path: Path) -> None:
    # In-window leads (2026-12-13 through 2026-12-19 inclusive)
    l1 = add_lead(
        Lead(name="Asha", stage=LeadStage.CONNECTED, created_at="2026-12-13T09:00:00+00:00"),
        db_path=db_path,
    )
    l2 = add_lead(
        Lead(name="Vikram", stage=LeadStage.REPLIED, created_at="2026-12-16T10:00:00+00:00"),
        db_path=db_path,
    )
    add_lead(
        Lead(name="Meera", stage=LeadStage.DISCOVERY, created_at="2026-12-19T08:00:00+00:00"),
        db_path=db_path,
    )
    # Out-of-window lead
    add_lead(
        Lead(name="Old Lead", stage=LeadStage.CLOSED, created_at="2026-12-12T23:59:59+00:00"),
        db_path=db_path,
    )

    # In-window drafts
    create_draft(
        Draft(
            lead_id=l1.id,
            draft_type=DraftType.EMAIL,
            body="Email 1",
            status=DraftStatus.APPROVED,
            created_at="2026-12-14T10:00:00+00:00",
        ),
        db_path=db_path,
    )
    create_draft(
        Draft(
            lead_id=l2.id,
            draft_type=DraftType.EMAIL,
            body="Email 2",
            status=DraftStatus.SENT,
            created_at="2026-12-15T10:00:00+00:00",
        ),
        db_path=db_path,
    )
    create_draft(
        Draft(
            lead_id=l2.id,
            draft_type=DraftType.LINKEDIN_DM,
            body="DM 1",
            status=DraftStatus.PENDING_APPROVAL,
            created_at="2026-12-18T10:00:00+00:00",
        ),
        db_path=db_path,
    )
    # Out-of-window draft
    create_draft(
        Draft(
            draft_type=DraftType.LINKEDIN_POST,
            body="Old post",
            status=DraftStatus.SENT,
            created_at="2026-12-10T10:00:00+00:00",
        ),
        db_path=db_path,
    )

    # In-window tasks
    add_task(
        Task(title="Call Vikram", status=TaskStatus.DONE, created_at="2026-12-17T09:00:00+00:00"),
        db_path=db_path,
    )
    add_task(
        Task(
            title="Prep proposal",
            priority=TaskPriority.HIGH,
            status=TaskStatus.IN_PROGRESS,
            created_at="2026-12-18T09:00:00+00:00",
        ),
        db_path=db_path,
    )
    add_task(
        Task(title="Await reply", status=TaskStatus.WAITING, created_at="2026-12-19T07:00:00+00:00"),
        db_path=db_path,
    )
    # Out-of-window task
    add_task(
        Task(title="Old task", status=TaskStatus.DONE, created_at="2026-12-01T07:00:00+00:00"),
        db_path=db_path,
    )

    summary = compute_scorecard(days=7, as_of="2026-12-19", db_path=db_path)
    assert summary.start_date == "2026-12-13"
    assert summary.end_date == "2026-12-19"
    assert summary.leads_added == 3
    assert summary.leads_by_stage == {
        "Connected": 1,
        "Replied": 1,
        "Discovery": 1,
        "Proposal": 0,
        "Closed": 0,
        "Lost": 0,
    }
    assert summary.drafts_created == 3
    assert summary.drafts_approved == 1
    assert summary.drafts_sent == 1
    assert summary.drafts_pending == 1
    assert summary.drafts_rejected == 0
    assert summary.drafts_by_type["email"] == 2
    assert summary.drafts_by_type["linkedin_dm"] == 1
    assert summary.drafts_by_type["linkedin_post"] == 0
    assert summary.tasks_completed == 1
    assert summary.tasks_open == 2

    with pytest.raises(ValueError):
        compute_scorecard(days=0, db_path=db_path)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["scorecard", "--days", "7", "--as-of", "2026-12-19", "--db", str(db_path)],
    )
    assert res.exit_code == 0
    assert "# Sales Scorecard (7-day window: 2026-12-13 to 2026-12-19)" in res.stdout
    assert "| Total added | 3 |" in res.stdout
    assert "| Completed (Done) | 1 |" in res.stdout


def test_ics_parsing_sorting_unfolding_and_missing_files(
    tmp_path: Path,
    db_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ics_one = tmp_path / "work.ics"
    ics_one.write_text(
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "DTSTART:20261219T143000\r\n"
        "DTEND:20261219T151500\r\n"
        "SUMMARY:Discovery call with Acme\\, Q1\r\n"
        "  followed by pricing\r\n"
        "LOCATION:Zoom Room 1\r\n"
        "DESCRIPTION:Review rollout\\nCheck timeline\r\n"
        "BEGIN:VALARM\r\n"
        "DESCRIPTION:Ignored alarm text\r\n"
        "END:VALARM\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "DTSTART:20261220T100000\r\n"
        "DTEND:20261220T103000\r\n"
        "SUMMARY:Tomorrow meeting\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "DTSTART;VALUE=DATE:20261219\r\n"
        "SUMMARY:Board prep deadline\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n",
        encoding="utf-8",
    )

    ics_two = tmp_path / "personal.ics"
    ics_two.write_text(
        "BEGIN:VCALENDAR\n"
        "BEGIN:VEVENT\n"
        "DTSTART:20261219T090000Z\n"
        "DTEND:20261219T093000Z\n"
        "SUMMARY:Morning standup\n"
        "END:VEVENT\n"
        "END:VCALENDAR\n",
        encoding="utf-8",
    )

    # Direct parser check
    parsed = parse_ics_events(ics_one.read_text(encoding="utf-8"), "2026-12-19")
    assert len(parsed) == 2
    assert parsed[0].summary == "Board prep deadline"
    assert parsed[0].all_day is True
    assert format_event_time(parsed[0]) == "All day"
    assert parsed[1].summary == "Discovery call with Acme, Q1 followed by pricing"
    assert parsed[1].location == "Zoom Room 1"
    assert parsed[1].description == "Review rollout\nCheck timeline"

    # Missing file skips gracefully with warning while valid files still load
    missing = tmp_path / "does_not_exist.ics"
    with caplog.at_level(logging.WARNING, logger="deskpilot.calendar_ics"):
        events = load_calendar_events("2026-12-19", ics_paths=[missing, ics_one, ics_two])
    assert len(events) == 3
    assert [e.summary for e in events] == [
        "Board prep deadline",
        "Morning standup",
        "Discovery call with Acme, Q1 followed by pricing",
    ]
    assert format_event_time(events[1]) == "09:00–09:30"  # local time (DESKPILOT_TIMEZONE=UTC in tests)
    assert any("not found" in rec.message for rec in caplog.records)

    # Unconfigured env var returns empty list cleanly
    monkeypatch.delenv("DESKPILOT_CALENDAR_ICS", raising=False)
    assert load_calendar_events("2026-12-19") == []

    # Brief places Today's Calendar right before Due Follow-Ups
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "brief",
            "--no-llm",
            "--as-of",
            "2026-12-19",
            "--ics",
            str(ics_one),
            "--ics",
            str(ics_two),
            "--ics",
            str(missing),
            "--db",
            str(db_path),
        ],
    )
    assert res.exit_code == 0
    cal_idx = res.stdout.index("## Today's Calendar (3)")
    due_idx = res.stdout.index("## Due Follow-Ups")
    assert cal_idx < due_idx
    assert "Morning standup" in res.stdout
    assert "Tomorrow meeting" not in res.stdout
