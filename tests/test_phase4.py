"""Phase 4 tests for the local FastAPI + HTMX web dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from deskpilot.cli import app as cli_app
from deskpilot.db import get_connection, init_db
from deskpilot.indexer import index_folders
from deskpilot.llm import LLMError
from deskpilot.models import (
    Draft,
    DraftStatus,
    DraftType,
    Lead,
    LeadStage,
    Task,
    TaskStatus,
)
from deskpilot.tools import (
    add_lead,
    add_task,
    clean_excerpt_text,
    create_draft,
    delete_draft,
    delete_lead,
    delete_task,
    list_drafts,
    list_leads,
    list_pending_drafts,
    list_tasks,
    list_watched_folders,
    search_local_docs,
    search_web,
    update_lead,
)
from deskpilot.web import create_app


class _FakeLLM:
    def __init__(self, response: str | Exception) -> None:
        self._response = response

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _fetch_audit_actions(db_path: Path) -> list[str]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT action FROM audit_log ORDER BY id ASC").fetchall()
    return [row["action"] for row in rows]


def _seed_env(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "web.db"
    init_db(db_path)

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    pdf_path = docs_dir / "ops_book.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Calm onboarding handoffs cut manual reporting for operations leads.")
    doc.set_metadata({"title": "Ops Handbook"})
    doc.save(pdf_path)
    doc.close()
    index_folders([docs_dir], doc_type="book", db_path=db_path)

    ics_path = tmp_path / "today.ics"
    ics_path.write_text(
        "BEGIN:VCALENDAR\n"
        "BEGIN:VEVENT\n"
        "DTSTART:20261219T100000\n"
        "DTEND:20261219T103000\n"
        "SUMMARY:Acme discovery call\n"
        "LOCATION:Local Meet\n"
        "END:VEVENT\n"
        "END:VCALENDAR\n",
        encoding="utf-8",
    )
    return db_path, ics_path


def test_all_five_routes_return_200_and_render_brief_context(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    add_lead(
        Lead(
            name="Riya Sen",
            company="Helios",
            stage=LeadStage.REPLIED,
            pain_point="manual reporting",
            next_action_date="2026-12-18",
            last_contact_at="2026-12-10T09:00:00+00:00",
            created_at="2026-12-16T09:00:00+00:00",
        ),
        db_path=db_path,
    )

    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    for route in ("/", "/crm", "/drafts", "/tasks", "/scorecard"):
        res = client.get(route)
        assert res.status_code == 200, f"{route} returned {res.status_code}"

    home = client.get("/")
    assert "Saturday, 2026-12-19" in home.text
    assert "Acme discovery call" in home.text
    assert "Riya Sen" in home.text
    assert "Ops Handbook" in home.text

    # Static CSS loads locally with zero external requests
    css = client.get("/static/styles.css")
    assert css.status_code == 200


def test_brief_llm_regenerate_and_offline_fallback(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)

    online_client = TestClient(
        create_app(
            db_path=db_path,
            ics_paths=[ics_path],
            as_of="2026-12-19",
            llm=_FakeLLM("LLM priority: prepare for Acme discovery call."),
        )
    )
    ok_res = online_client.post("/brief/llm")
    assert ok_res.status_code == 200
    assert "LLM priority: prepare for Acme discovery call." in ok_res.text

    offline_client = TestClient(
        create_app(
            db_path=db_path,
            ics_paths=[ics_path],
            as_of="2026-12-19",
            llm=_FakeLLM(LLMError("Ollama is offline")),
        )
    )
    fb_res = offline_client.post("/brief/llm")
    assert fb_res.status_code == 200
    assert "Ollama is offline" in fb_res.text
    assert "Deterministic offline view" in fb_res.text

    draft_res = offline_client.post("/brief/draft")
    assert draft_res.status_code == 200
    assert "Pending Approval" in draft_res.text
    assert len(list_pending_drafts(db_path=db_path)) == 1


def test_crm_drafts_tasks_mutations_audit_and_scorecard(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    # Invalid lead date returns 400
    bad_lead = client.post(
        "/crm/leads",
        data={"name": "Bad Lead", "next_action_date": "2026-02-30"},
    )
    assert bad_lead.status_code == 400

    # Add lead via form POST
    add_res = client.post(
        "/crm/leads",
        data={
            "name": "Dev Kapoor",
            "company": "PulseOps",
            "role": "CTO",
            "stage": "Connected",
            "pain_point": "manual reporting",
            "next_action_date": "2026-12-19",
        },
        follow_redirects=True,
    )
    assert add_res.status_code == 200
    assert "Dev Kapoor" in add_res.text

    leads = list_leads(db_path=db_path)
    assert len(leads) == 1
    lead_id = leads[0].id
    assert lead_id is not None

    # Update lead stage inline
    stage_res = client.post(
        f"/crm/leads/{lead_id}/stage",
        data={"stage": "Replied"},
        follow_redirects=True,
    )
    assert stage_res.status_code == 200
    assert list_leads(db_path=db_path)[0].stage == LeadStage.REPLIED

    filtered = client.get("/crm?stage=Replied")
    assert filtered.status_code == 200
    assert "Dev Kapoor" in filtered.text
    empty_filtered = client.get("/crm?stage=Proposal")
    assert "Dev Kapoor" not in empty_filtered.text

    # Add drafts and approve / reject via buttons
    d_approve = create_draft(
        Draft(
            lead_id=lead_id,
            draft_type=DraftType.EMAIL,
            subject="Follow-up email",
            body="Body to approve",
            citations_json=json.dumps(
                [{"title": "Ops Handbook", "file_path": "/ops.pdf", "page_number": 1}]
            ),
        ),
        db_path=db_path,
    )
    d_reject = create_draft(
        Draft(
            lead_id=lead_id,
            draft_type=DraftType.LINKEDIN_DM,
            subject="Cold DM",
            body="Body to reject",
        ),
        db_path=db_path,
    )

    drafts_page = client.get("/drafts")
    assert "Body to approve" in drafts_page.text
    assert "Ops Handbook p.1" in drafts_page.text

    app_res = client.post(f"/drafts/{d_approve.id}/approve", follow_redirects=True)
    assert app_res.status_code == 200
    assert "Body to approve" not in app_res.text

    rej_res = client.post(f"/drafts/{d_reject.id}/reject", follow_redirects=True)
    assert rej_res.status_code == 200
    assert list_pending_drafts(db_path=db_path) == []

    # Add task and mark Done
    task_res = client.post(
        "/tasks",
        data={
            "title": "Send PulseOps deck",
            "goal": "Q4 Sales",
            "due_date": "2026-12-20",
            "priority": "High",
        },
        follow_redirects=True,
    )
    assert task_res.status_code == 200
    assert "Send PulseOps deck" in task_res.text
    tasks = list_tasks(db_path=db_path)
    assert len(tasks) == 1
    task_id = tasks[0].id
    assert task_id is not None

    done_res = client.post(f"/tasks/{task_id}/done", follow_redirects=True)
    assert done_res.status_code == 200
    assert list_tasks(db_path=db_path)[0].status == TaskStatus.DONE

    # Scorecard reflects exact counts. The actions above were stamped with the real clock, so read
    # the scorecard as of today rather than the pinned demo date (otherwise it fails from 2026-12-20).
    live = TestClient(create_app(db_path=db_path, ics_paths=[ics_path]))
    scorecard = live.get("/scorecard?days=7")
    assert scorecard.status_code == 200
    assert "<td>Replied</td><td class=\"num\">1</td>" in scorecard.text
    assert "<td>Approved</td><td class=\"num\">1</td>" in scorecard.text
    assert "<td>Rejected</td><td class=\"num\">1</td>" in scorecard.text
    assert "<td>Done</td><td class=\"num\">1</td>" in scorecard.text

    # Audit log captured every mutation
    actions = _fetch_audit_actions(db_path)
    assert "lead.add" in actions
    assert "lead.update_stage" in actions
    assert "draft.create" in actions
    assert actions.count("draft.update_status") == 2
    assert "task.add" in actions
    assert "task.update_status" in actions

    # Check approved/rejected values directly in SQLite
    with get_connection(db_path) as conn:
        statuses = {
            row["id"]: row["status"]
            for row in conn.execute("SELECT id, status FROM drafts").fetchall()
        }
    assert statuses[d_approve.id] == DraftStatus.APPROVED.value
    assert statuses[d_reject.id] == DraftStatus.REJECTED.value


def test_cli_serve_defaults_to_localhost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(web_app: Any, host: str, port: int) -> None:
        captured["host"] = host
        captured["port"] = port

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    db_file = tmp_path / "serve.db"
    runner = CliRunner()
    res = runner.invoke(cli_app, ["serve", "--db", str(db_file)])

    assert res.exit_code == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8765
    assert "http://127.0.0.1:8765" in res.stdout


def test_delete_lead_cascades_drafts_and_audits(tmp_path: Path) -> None:
    db_path, _ = _seed_env(tmp_path)
    lead = add_lead(
        Lead(name="Asha Menon", company="ClearOps"),
        db_path=db_path,
    )
    assert lead.id is not None
    create_draft(
        Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, subject="S1", body="B1"),
        db_path=db_path,
    )
    create_draft(
        Draft(lead_id=lead.id, draft_type=DraftType.FOLLOW_UP, subject="S2", body="B2"),
        db_path=db_path,
    )

    removed_drafts = delete_lead(lead.id, db_path=db_path)
    assert removed_drafts == 2
    assert list_leads(db_path=db_path) == []
    assert list_pending_drafts(db_path=db_path) == []

    with get_connection(db_path) as conn:
        audit_row = conn.execute(
            "SELECT action, payload_json FROM audit_log WHERE action = 'lead.delete'"
        ).fetchone()
    assert audit_row is not None
    payload = json.loads(audit_row["payload_json"])
    assert payload["name"] == "Asha Menon"
    assert payload["company"] == "ClearOps"
    assert payload["removed_drafts"] == 2

    with pytest.raises(ValueError, match="Lead 9999"):
        delete_lead(9999, db_path=db_path)
    with pytest.raises(ValueError, match="Task 9999"):
        delete_task(9999, db_path=db_path)
    with pytest.raises(ValueError, match="Draft 9999"):
        delete_draft(9999, db_path=db_path)


def test_web_delete_routes_confirmation_and_404s(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    lead = add_lead(Lead(name="Tara Singh", company="NorthGrid"), db_path=db_path)
    draft = create_draft(
        Draft(lead_id=lead.id, draft_type=DraftType.EMAIL, subject="Intro", body="Hello"),
        db_path=db_path,
    )
    task = add_task(Task(title="Send recap"), db_path=db_path)
    assert lead.id is not None and draft.id is not None and task.id is not None

    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    # Confirm prompts use data-confirm handled by /static/app.js (strict CSP, zero inline JS)
    assert 'data-confirm="' in client.get("/crm").text
    assert 'data-confirm="' in client.get("/drafts").text
    assert 'data-confirm="' in client.get("/tasks").text
    assert "window.confirm(" in client.get("/static/app.js").text

    # Non-existent IDs return 404
    assert client.post("/crm/9999/delete").status_code == 404
    assert client.post("/drafts/9999/delete").status_code == 404
    assert client.post("/tasks/9999/delete").status_code == 404

    # Delete draft via web POST
    d_res = client.post(f"/drafts/{draft.id}/delete", follow_redirects=True)
    assert d_res.status_code == 200
    assert list_pending_drafts(db_path=db_path) == []

    # Delete task via web POST
    t_res = client.post(f"/tasks/{task.id}/delete", follow_redirects=True)
    assert t_res.status_code == 200
    assert list_tasks(db_path=db_path) == []

    # Delete lead via web POST
    l_res = client.post(f"/crm/{lead.id}/delete", follow_redirects=True)
    assert l_res.status_code == 200
    assert list_leads(db_path=db_path) == []

    actions = _fetch_audit_actions(db_path)
    assert "draft.delete" in actions
    assert "task.delete" in actions
    assert "lead.delete" in actions


def test_cli_delete_commands_and_abort(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_del.db"
    init_db(db_path)
    lead = add_lead(Lead(name="Omar Khan", company="DevLoop"), db_path=db_path)
    draft = create_draft(
        Draft(lead_id=lead.id, draft_type=DraftType.LINKEDIN_DM, body="Hi Omar"),
        db_path=db_path,
    )
    task = add_task(Task(title="Call Omar"), db_path=db_path)
    runner = CliRunner()

    # Declining prompt aborts cleanly without deleting
    abort_res = runner.invoke(
        cli_app,
        ["lead", "delete", str(lead.id), "--db", str(db_path)],
        input="n\n",
    )
    assert abort_res.exit_code == 0
    assert "Aborted." in abort_res.stdout
    assert len(list_leads(db_path=db_path)) == 1

    # --yes deletes draft, task, then lead
    assert runner.invoke(
        cli_app, ["draft", "delete", str(draft.id), "--yes", "--db", str(db_path)]
    ).exit_code == 0
    assert runner.invoke(
        cli_app, ["task", "delete", str(task.id), "--yes", "--db", str(db_path)]
    ).exit_code == 0
    assert runner.invoke(
        cli_app, ["lead", "delete", str(lead.id), "--yes", "--db", str(db_path)]
    ).exit_code == 0

    assert list_leads(db_path=db_path) == []
    assert list_tasks(db_path=db_path) == []
    assert list_pending_drafts(db_path=db_path) == []

    # Missing ID exits with code 1
    assert runner.invoke(
        cli_app, ["lead", "delete", "9999", "--yes", "--db", str(db_path)]
    ).exit_code == 1


def test_clean_excerpt_text_and_search_snippets(tmp_path: Path) -> None:
    raw = "\uf0b7 First  [discovery]\n\n\ufffd\x07\uf0b7\uf0b7  second\titem\ue001end"
    cleaned = clean_excerpt_text(raw)
    assert "\uf0b7" not in cleaned
    assert "\ufffd" not in cleaned
    assert "\ue001" not in cleaned
    assert "\x07" not in cleaned
    assert "[discovery]" in cleaned
    assert "• First [discovery]" in cleaned
    assert "second item end" in cleaned

    # Verify already-indexed dirty chunks are cleaned at query time without re-indexing
    db_path = tmp_path / "dirty_chunks.db"
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (file_path, title, doc_type, sha256_hash, page_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("/tmp/dirty.pdf", "Dirty PDF", "book", "a" * 64, 1),
        )
        doc_id = int(cur.lastrowid)
        dirty_text = "\uf0b7\ufffd Reduce handoff noise\x07   during review."
        c_cur = conn.execute(
            "INSERT INTO doc_chunks (document_id, page_number, chunk_text) VALUES (?, ?, ?)",
            (doc_id, 1, dirty_text),
        )
        conn.execute(
            "INSERT INTO doc_chunks_fts(rowid, chunk_text) VALUES (?, ?)",
            (int(c_cur.lastrowid), dirty_text),
        )

    hits = search_local_docs("review", db_path=db_path)
    assert len(hits) == 1
    assert "\uf0b7" not in hits[0].snippet
    assert "\ufffd" not in hits[0].snippet
    assert "[review]" in hits[0].snippet
    assert "• Reduce handoff noise during [review]." in hits[0].snippet


def test_drafts_history_filter_and_mark_sent(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    lead = add_lead(Lead(name="Sara Ali", company="TraceHub"), db_path=db_path)
    draft = create_draft(
        Draft(
            lead_id=lead.id,
            draft_type=DraftType.EMAIL,
            subject="Pilot invite",
            body="Ready to share the pilot checklist.",
            status=DraftStatus.APPROVED,
        ),
        db_path=db_path,
    )
    create_draft(
        Draft(
            lead_id=lead.id,
            draft_type=DraftType.LINKEDIN_DM,
            subject="Still pending",
            body="Pending body.",
            status=DraftStatus.PENDING_APPROVAL,
        ),
        db_path=db_path,
    )
    assert draft.id is not None
    assert len(list_drafts(db_path=db_path)) == 2
    assert len(list_drafts(status=DraftStatus.APPROVED, db_path=db_path)) == 1

    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    # Default view shows Pending Approval only
    default_page = client.get("/drafts")
    assert default_page.status_code == 200
    assert "Pending body." in default_page.text
    assert "Ready to share the pilot checklist." not in default_page.text

    # Approved filter shows Copy button, Mark Sent button, and selectable <pre>
    approved_page = client.get("/drafts?status=Approved")
    assert approved_page.status_code == 200
    assert "Ready to share the pilot checklist." in approved_page.text
    assert "Mark Sent" in approved_page.text
    assert "Copy" in approved_page.text
    assert "<pre class=\"draft-body\"" in approved_page.text

    # Invalid filter returns 400
    assert client.get("/drafts?status=Bogus").status_code == 400

    # Mark Sent transitions status to Sent and logs draft.update_status
    send_res = client.post(f"/drafts/{draft.id}/send", follow_redirects=True)
    assert send_res.status_code == 200
    assert list_drafts(status=DraftStatus.SENT, db_path=db_path)[0].id == draft.id
    assert "draft.update_status" in _fetch_audit_actions(db_path)

    sent_page = client.get("/drafts?status=Sent")
    assert "Ready to share the pilot checklist." in sent_page.text
    assert client.get("/drafts?status=all").status_code == 200
    assert client.post("/drafts/9999/send").status_code == 404


def test_update_lead_and_web_edit_route(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    lead = add_lead(
        Lead(name="Karan Bose", company="OpsDesk", stage=LeadStage.CONNECTED),
        db_path=db_path,
    )
    assert lead.id is not None

    with pytest.raises(ValueError, match="Lead 9999"):
        update_lead(9999, notes="nope", db_path=db_path)

    updated = update_lead(
        lead.id,
        pain_point="slow customer handoffs",
        next_action_date="2026-12-22",
        notes="Asked for architecture brief",
        db_path=db_path,
    )
    assert updated.pain_point == "slow customer handoffs"
    assert updated.next_action_date == "2026-12-22"
    assert updated.notes == "Asked for architecture brief"

    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )
    assert "<details class=\"edit-details\">" in client.get("/crm").text

    # Invalid date returns 400
    assert (
        client.post(f"/crm/{lead.id}/edit", data={"next_action_date": "2026-02-30"}).status_code
        == 400
    )
    # Missing lead returns 404
    assert client.post("/crm/9999/edit", data={"notes": "missing"}).status_code == 404

    # Edit lead via web POST
    edit_res = client.post(
        f"/crm/{lead.id}/edit",
        data={
            "name": "Karan Bose",
            "company": "OpsDesk Labs",
            "pain_point": "weekly manual reporting",
            "next_action_date": "2026-12-28",
            "notes": "Follow up after holiday break",
        },
        follow_redirects=True,
    )
    assert edit_res.status_code == 200
    refreshed = list_leads(db_path=db_path)[0]
    assert refreshed.company == "OpsDesk Labs"
    assert refreshed.pain_point == "weekly manual reporting"
    assert refreshed.next_action_date == "2026-12-28"
    assert refreshed.notes == "Follow up after holiday break"

    actions = _fetch_audit_actions(db_path)
    assert actions.count("lead.update") == 2


def test_knowledge_tab_add_index_search_and_delete(tmp_path: Path) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    # GET /knowledge returns 200 and nav tab sits between Tasks and Scorecard
    page = client.get("/knowledge")
    assert page.status_code == 200
    tasks_pos = page.text.index('href="/tasks"')
    knowledge_pos = page.text.index('href="/knowledge"')
    scorecard_pos = page.text.index('href="/scorecard"')
    assert tasks_pos < knowledge_pos < scorecard_pos

    # Non-existent folder produces clean inline error banner (HTTP 400) without crashing
    missing_dir = tmp_path / "does_not_exist"
    bad_res = client.post(
        "/knowledge/add",
        data={"path": str(missing_dir), "label": "Missing"},
    )
    assert bad_res.status_code == 400
    assert "Folder does not exist" in bad_res.text

    # Add a valid temporary folder containing a sample PDF and text file
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    (ref_dir / "notes.txt").write_text(
        "Negotiation leverage comes from verified pilot metrics.",
        encoding="utf-8",
    )
    sample_pdf = ref_dir / "guide.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 72), "Enterprise procurement favors annual security playbooks.")
    doc.set_metadata({"title": "Security Playbook"})
    doc.save(sample_pdf)
    doc.close()

    add_res = client.post(
        "/knowledge/add",
        data={"path": str(ref_dir), "label": "Resumes & Books"},
    )
    assert add_res.status_code == 200
    assert "Resumes &amp; Books" in add_res.text
    assert "Indexed: 2" in add_res.text

    folders = list_watched_folders(db_path=db_path)
    assert len(folders) == 1
    folder = folders[0]
    assert folder.label == "Resumes & Books"
    assert folder.document_count == 2
    assert folder.chunk_count >= 2
    assert folder.last_indexed_at is not None

    # Duplicate add returns 400 cleanly
    dup_res = client.post(
        "/knowledge/add",
        data={"path": str(ref_dir), "label": "Duplicate"},
    )
    assert dup_res.status_code == 400
    assert "already watched" in dup_res.text

    # Quick Search returns cleaned excerpt with page citation
    search_res = client.get("/knowledge?q=procurement")
    assert search_res.status_code == 200
    assert "Security Playbook</strong> p.1" in search_res.text
    assert "[procurement]" in search_res.text

    # Re-index skips unchanged files
    reindex_res = client.post(f"/knowledge/{folder.id}/index")
    assert reindex_res.status_code == 200
    assert "Skipped: 2" in reindex_res.text
    assert client.post("/knowledge/9999/index").status_code == 404

    # Delete removes watched folder cleanly while preserving indexed searchability
    assert client.post("/knowledge/9999/delete").status_code == 404
    del_res = client.post(f"/knowledge/{folder.id}/delete", follow_redirects=True)
    assert del_res.status_code == 200
    assert list_watched_folders(db_path=db_path) == []
    assert len(search_local_docs("procurement", db_path=db_path)) == 1

    actions = _fetch_audit_actions(db_path)
    assert "folder.add" in actions
    assert "folder.delete" in actions
    assert "index.run" in actions


def test_web_search_tavily_cache_and_knowledge_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, ics_path = _seed_env(tmp_path)
    http_calls: list[dict[str, Any]] = []

    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float) -> _FakeResponse:
        body = json.loads(req.data.decode("utf-8"))
        http_calls.append(
            {
                "url": req.full_url,
                "timeout": timeout,
                "headers": dict(req.header_items()),
                "body": body,
            }
        )
        return _FakeResponse(
            json.dumps(
                {
                    "results": [
                        {
                            "title": "AIOps Pricing Benchmark",
                            "url": "https://example.com/aiops-pricing",
                            "content": "Median platform cost\uf0b7 dropped 18% in 2026.",
                        }
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    base_time = datetime(2026, 12, 19, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Missing API key on /knowledge shows warning while preserving local search results
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    client = TestClient(
        create_app(db_path=db_path, ics_paths=[ics_path], as_of="2026-12-19")
    )

    # Default search (no web=1) never triggers HTTP calls
    local_only = client.get("/knowledge?q=manual%20reporting")
    assert local_only.status_code == 200
    assert "Ops Handbook" in local_only.text
    assert "Web Results (Cached)" not in local_only.text
    assert http_calls == []

    # Opt-in web search without key warns cleanly and still shows local results
    no_key_res = client.get("/knowledge?q=manual%20reporting&web=1")
    assert no_key_res.status_code == 200
    assert "Ops Handbook" in no_key_res.text
    assert "TAVILY_API_KEY" in no_key_res.text
    assert "Web Results (Cached)" in no_key_res.text
    assert http_calls == []

    # 2. First search_web call hits mocked Tavily, caches in query_cache, logs search.web
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    first = search_web("  AIOps Pricing   2026 ", now=base_time, ttl_hours=24, db_path=db_path)
    assert first.cached is False
    assert len(http_calls) == 1
    assert http_calls[0]["url"] == "https://api.tavily.com/search"
    assert "api_key" not in http_calls[0]["body"]
    assert http_calls[0]["headers"]["Authorization"] == "Bearer test-tavily-key"
    assert first.results[0].url == "https://example.com/aiops-pricing"
    assert "\uf0b7" not in first.results[0].snippet

    with get_connection(db_path) as conn:
        cache_count = conn.execute(
            "SELECT COUNT(*) FROM query_cache WHERE query_text = ?",
            ("aiops pricing 2026",),
        ).fetchone()[0]
    assert cache_count == 1
    assert "search.web" in _fetch_audit_actions(db_path)

    # 3. Second identical call returns cached result with zero extra HTTP calls
    second = search_web(
        "aiops pricing 2026",
        now=base_time + timedelta(hours=12),
        ttl_hours=24,
        db_path=db_path,
    )
    assert second.cached is True
    assert len(http_calls) == 1
    assert second.results[0].title == "AIOps Pricing Benchmark"

    # 4. /knowledge?q=...&web=1 serves cached web results with badge and clickable URL
    ui_res = client.get("/knowledge?q=aiops%20pricing%202026&web=1")
    assert ui_res.status_code == 200
    assert 'href="https://example.com/aiops-pricing"' in ui_res.text
    assert "AIOps Pricing Benchmark" in ui_res.text
    assert "Cached" in ui_res.text
    assert len(http_calls) == 1

    # 5. Once ttl_hours expires, a fresh HTTP call is made
    expired = search_web(
        "aiops pricing 2026",
        now=base_time + timedelta(hours=25),
        ttl_hours=24,
        db_path=db_path,
    )
    assert expired.cached is False
    assert len(http_calls) == 2

