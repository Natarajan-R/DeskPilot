"""Phase 1 unit tests for DeskPilot foundation and data layer."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from deskpilot.cli import app
from deskpilot.db import get_connection, init_db
from deskpilot.memory import load_memory
from deskpilot.models import (
    AuditLogEntry,
    Document,
    DocumentType,
    Draft,
    DraftStatus,
    DraftType,
    Lead,
    LeadStage,
    QueryCacheEntry,
    Task,
    TaskPriority,
    TaskStatus,
)
from deskpilot.tools import (
    add_lead,
    add_task,
    create_draft,
    get_cached_query,
    list_due_followups,
    list_leads,
    list_pending_drafts,
    list_tasks,
    save_cached_query,
    update_draft_status,
    update_lead_stage,
)

EXPECTED_TABLES = {
    "leads",
    "drafts",
    "documents",
    "doc_chunks",
    "doc_chunks_fts",
    "query_cache",
    "tasks",
    "audit_log",
}


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def _fetch_audit_actions(db_path: Path) -> list[str]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT action FROM audit_log ORDER BY id ASC").fetchall()
    return [row["action"] for row in rows]


def test_init_db_is_idempotent_and_enables_pragmas(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deskpilot.db"
    first = init_db(path)
    second = init_db(path)

    assert first == path
    assert second == path
    assert path.exists()

    with get_connection(path) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            ).fetchall()
        }
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]

    assert EXPECTED_TABLES.issubset(tables)
    assert fk_enabled == 1
    assert journal_mode.lower() == "wal"


def test_foreign_keys_enforced(db_path: Path) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        create_draft(
            Draft(lead_id=999, draft_type=DraftType.EMAIL, body="Hello"),
            db_path=db_path,
        )

    assert _fetch_audit_actions(db_path) == []


def test_pydantic_rejects_invalid_enums_dates_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Lead(name="Asha", stage="InvalidStage")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Lead(name="Asha", next_action_date="2026-02-30")

    with pytest.raises(ValidationError):
        Lead(name="Asha", next_action_date="2026-1-5")

    with pytest.raises(ValidationError):
        Lead(name="Asha", last_contact_at="not-a-date")

    with pytest.raises(ValidationError):
        Lead(name="Asha", unknown_field="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Draft(draft_type="sms", body="hi")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Draft(draft_type=DraftType.EMAIL, status="Drafted", body="hi")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Task(title="Send proposal", priority="Urgent")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Task(title="Send proposal", status="Blocked")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Task(title="Send proposal", due_date="19/12/2026")

    with pytest.raises(ValidationError):
        Document(
            file_path="/tmp/book.pdf",
            doc_type=DocumentType.BOOK,
            sha256_hash="not-a-valid-sha256",
        )

    with pytest.raises(ValidationError):
        QueryCacheEntry(query_text="pricing", summary="notes", ttl_days=-1)

    entry = AuditLogEntry(action="lead.add", payload_json=json.dumps({"lead_id": 1}))
    assert entry.action == "lead.add"


def test_crm_drafts_tasks_and_audit_log_on_every_mutation(db_path: Path) -> None:
    lead_due = add_lead(
        Lead(
            name="Priya Nair",
            company="Acme Labs",
            role="VP Operations",
            stage=LeadStage.CONNECTED,
            next_action_date="2026-12-18",
        ),
        db_path=db_path,
    )
    lead_future = add_lead(
        Lead(
            name="Rohan Mehta",
            company="Northstar",
            stage=LeadStage.REPLIED,
            next_action_date="2026-12-25",
        ),
        db_path=db_path,
    )
    lead_closed = add_lead(
        Lead(
            name="Maya Rao",
            stage=LeadStage.CONNECTED,
            next_action_date="2026-12-10",
        ),
        db_path=db_path,
    )

    assert lead_due.id is not None
    assert lead_future.id is not None
    assert lead_closed.id is not None

    updated = update_lead_stage(
        lead_due.id,
        LeadStage.REPLIED,
        last_contact_at="2026-12-19T09:00:00+00:00",
        db_path=db_path,
    )
    assert updated.stage == LeadStage.REPLIED
    assert updated.last_contact_at == "2026-12-19T09:00:00+00:00"

    update_lead_stage(lead_closed.id, LeadStage.CLOSED, db_path=db_path)

    with pytest.raises(LookupError):
        update_lead_stage(9999, LeadStage.DISCOVERY, db_path=db_path)

    due = list_due_followups("2026-12-19", db_path=db_path)
    assert [item.id for item in due] == [lead_due.id]
    assert len(list_leads(db_path=db_path)) == 3

    draft = create_draft(
        Draft(
            lead_id=lead_due.id,
            draft_type=DraftType.LINKEDIN_DM,
            subject="Follow-up",
            body="Quick follow-up on ops handoffs.",
        ),
        db_path=db_path,
    )
    assert draft.id is not None
    assert draft.status == DraftStatus.PENDING_APPROVAL
    assert len(list_pending_drafts(db_path=db_path)) == 1

    approved = update_draft_status(draft.id, DraftStatus.APPROVED, db_path=db_path)
    assert approved.status == DraftStatus.APPROVED
    assert list_pending_drafts(db_path=db_path) == []

    with pytest.raises(LookupError):
        update_draft_status(9999, DraftStatus.REJECTED, db_path=db_path)

    task = add_task(
        Task(
            goal="Q4 Sales",
            title="Prepare discovery agenda",
            due_date="2026-12-20",
            priority=TaskPriority.HIGH,
            status=TaskStatus.TODO,
        ),
        db_path=db_path,
    )
    assert task.id is not None
    assert len(list_tasks(status=TaskStatus.TODO, goal="Q4 Sales", db_path=db_path)) == 1
    assert list_tasks(status=TaskStatus.DONE, db_path=db_path) == []

    assert _fetch_audit_actions(db_path) == [
        "lead.add",
        "lead.add",
        "lead.add",
        "lead.update_stage",
        "lead.update_stage",
        "draft.create",
        "draft.update_status",
        "task.add",
    ]


def test_query_cache_ttl_expiry_and_no_duplicates(db_path: Path) -> None:
    base_time = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)

    saved_first = save_cached_query(
        QueryCacheEntry(
            query_text="  Pricing   Discovery Calls ",
            summary="First summary",
            sources_json=json.dumps(["https://example.com/1"]),
            ttl_days=7,
            created_at=base_time.isoformat(),
        ),
        db_path=db_path,
    )
    assert saved_first.query_text == "pricing discovery calls"

    # Before expiry: cache hit regardless of casing or extra whitespace
    hit = get_cached_query(
        "PRICING discovery   calls",
        now=base_time + timedelta(days=6, hours=23),
        db_path=db_path,
    )
    assert hit is not None
    assert hit.summary == "First summary"

    # At/after expiry: cache miss
    expired = get_cached_query(
        "pricing discovery calls",
        now=base_time + timedelta(days=7),
        db_path=db_path,
    )
    assert expired is None

    # Zero TTL expires immediately
    save_cached_query(
        QueryCacheEntry(
            query_text="ephemeral query",
            summary="Short-lived",
            ttl_days=0,
            created_at=base_time.isoformat(),
        ),
        db_path=db_path,
    )
    assert get_cached_query("ephemeral query", now=base_time, db_path=db_path) is None

    # Upsert equivalent query produces zero duplicates
    saved_second = save_cached_query(
        QueryCacheEntry(
            query_text="PRICING DISCOVERY CALLS",
            summary="Updated summary",
            sources_json=json.dumps(["https://example.com/2"]),
            ttl_days=14,
            created_at=(base_time + timedelta(days=8)).isoformat(),
        ),
        db_path=db_path,
    )
    assert saved_second.id == saved_first.id
    assert saved_second.summary == "Updated summary"

    refreshed = get_cached_query(
        "pricing discovery calls",
        now=base_time + timedelta(days=15),
        db_path=db_path,
    )
    assert refreshed is not None
    assert refreshed.summary == "Updated summary"

    with get_connection(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM query_cache WHERE query_text = ?",
            ("pricing discovery calls",),
        ).fetchone()[0]
    assert count == 1

    assert _fetch_audit_actions(db_path) == [
        "cache.save",
        "cache.save",
        "cache.save",
    ]


def test_memory_loader_reads_and_handles_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.md"
    assert load_memory(missing) == ""

    mem_file = tmp_path / "memory.md"
    mem_file.write_text("  # Goals\n- Close 3 pilots.\n  ", encoding="utf-8")
    assert load_memory(mem_file) == "# Goals\n- Close 3 pilots."


def test_cli_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli.db"

    assert runner.invoke(app, ["init", "--db", str(db_file)]).exit_code == 0

    add_lead_res = runner.invoke(
        app,
        [
            "lead",
            "add",
            "--name",
            "Arjun Dev",
            "--company",
            "SignalOps",
            "--next-action-date",
            "2026-12-01",
            "--db",
            str(db_file),
        ],
    )
    assert add_lead_res.exit_code == 0
    assert "Arjun Dev" in add_lead_res.stdout

    bad_stage = runner.invoke(
        app,
        ["lead", "add", "--name", "Bad", "--stage", "Nope", "--db", str(db_file)],
    )
    assert bad_stage.exit_code == 1

    list_res = runner.invoke(app, ["lead", "list", "--db", str(db_file)])
    assert list_res.exit_code == 0
    assert "Arjun Dev" in list_res.stdout

    due_res = runner.invoke(
        app,
        ["lead", "due", "--as-of", "2026-12-19", "--db", str(db_file)],
    )
    assert due_res.exit_code == 0
    assert "Arjun Dev" in due_res.stdout

    draft_res = runner.invoke(app, ["draft", "list", "--db", str(db_file)])
    assert draft_res.exit_code == 0
    assert "No pending drafts." in draft_res.stdout

    add_task_res = runner.invoke(
        app,
        [
            "task",
            "add",
            "--title",
            "Follow up with SignalOps",
            "--goal",
            "Outbound",
            "--priority",
            "High",
            "--db",
            str(db_file),
        ],
    )
    assert add_task_res.exit_code == 0

    list_task_res = runner.invoke(app, ["task", "list", "--db", str(db_file)])
    assert list_task_res.exit_code == 0
    assert "Follow up with SignalOps" in list_task_res.stdout

