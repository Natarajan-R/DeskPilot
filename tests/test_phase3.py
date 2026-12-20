"""Phase 3 unit tests for local LLM adapter, Morning Brief, and approval gate."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from typer.testing import CliRunner

from deskpilot.brief import find_stale_leads, generate_morning_brief
from deskpilot.cli import app
from deskpilot.db import get_connection, init_db
from deskpilot.indexer import index_folders
from deskpilot.llm import LLMError, LocalLLMClient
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
from deskpilot.tools import (
    add_lead,
    add_task,
    create_draft,
    list_pending_drafts,
    sanitize_fts_query,
    search_router,
)


class FakeLLM:
    """In-memory mock implementing the LLMClient protocol."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLM ran out of responses")
        return self._responses.pop(0)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def _fetch_audit_actions(db_path: Path) -> list[str]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT action FROM audit_log ORDER BY id ASC").fetchall()
    return [row["action"] for row in rows]


def _seed_corpus(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "onboarding_playbook.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Automated onboarding checklists reduce manual reporting for support teams.",
    )
    doc.set_metadata({"title": "Onboarding Playbook"})
    doc.save(pdf_path)
    doc.close()


def test_local_llm_client_mocked_http_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKPILOT_LLM_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("DESKPILOT_LLM_MODEL", "qwen2.5:7b")

    captured: dict[str, Any] = {}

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
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(
            json.dumps({"choices": [{"message": {"content": "  Draft reply  "}}]}).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    client = LocalLLMClient(timeout=15.0)
    output = client.generate("sys prompt", "user prompt", temperature=0.1)

    assert output == "Draft reply"
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["timeout"] == 15.0
    assert captured["body"]["model"] == "qwen2.5:7b"
    assert captured["body"]["temperature"] == 0.1
    assert captured["body"]["messages"] == [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "user prompt"},
    ]

    def _failing_urlopen(*args: object, **kwargs: object) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _failing_urlopen)
    with pytest.raises(LLMError, match="Could not reach local LLM"):
        client.generate("sys", "user")

    def _empty_urlopen(*args: object, **kwargs: object) -> _FakeResponse:
        return _FakeResponse(json.dumps({"choices": [{"message": {"content": "   "}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", _empty_urlopen)
    with pytest.raises(LLMError, match="empty content"):
        client.generate("sys", "user")


def test_find_stale_leads_respects_threshold_and_stage(db_path: Path) -> None:
    stale_by_contact = add_lead(
        Lead(
            name="Stale Contact",
            stage=LeadStage.REPLIED,
            last_contact_at="2026-12-10T10:00:00+00:00",
            created_at="2026-12-01T10:00:00+00:00",
        ),
        db_path=db_path,
    )
    stale_by_created = add_lead(
        Lead(
            name="Never Contacted",
            stage=LeadStage.CONNECTED,
            created_at="2026-12-14T08:00:00+00:00",
        ),
        db_path=db_path,
    )
    add_lead(
        Lead(
            name="Fresh Contact",
            stage=LeadStage.DISCOVERY,
            last_contact_at="2026-12-15T09:00:00+00:00",
            created_at="2026-12-01T09:00:00+00:00",
        ),
        db_path=db_path,
    )
    add_lead(
        Lead(
            name="Closed Old",
            stage=LeadStage.CLOSED,
            last_contact_at="2026-11-01T09:00:00+00:00",
        ),
        db_path=db_path,
    )
    add_lead(
        Lead(
            name="Lost Old",
            stage=LeadStage.LOST,
            last_contact_at="2026-11-01T09:00:00+00:00",
        ),
        db_path=db_path,
    )

    stale = find_stale_leads(as_of="2026-12-19", stale_days=5, db_path=db_path)
    assert [lead.id for lead in stale] == [stale_by_contact.id, stale_by_created.id]

    with pytest.raises(ValueError):
        find_stale_leads(as_of="2026-12-19", stale_days=-1, db_path=db_path)


def test_deterministic_brief_rag_citations_and_pending_draft(
    tmp_path: Path,
    db_path: Path,
) -> None:
    corpus_dir = tmp_path / "docs"
    _seed_corpus(corpus_dir)
    index_folders([corpus_dir], doc_type="book", db_path=db_path)

    memory_file = tmp_path / "memory.md"
    memory_file.write_text("# Rules\n- Never auto-send outreach.\n", encoding="utf-8")

    lead = add_lead(
        Lead(
            name="Ananya Iyer",
            company="CloudPulse",
            stage=LeadStage.REPLIED,
            pain_point="customer onboarding",
            next_action_date="2026-12-18",
            last_contact_at="2026-12-12T10:00:00+00:00",
        ),
        db_path=db_path,
    )
    add_task(
        Task(
            title="Send case study",
            goal="Q4 Pipeline",
            due_date="2026-12-19",
            priority=TaskPriority.HIGH,
            status=TaskStatus.TODO,
        ),
        db_path=db_path,
    )
    add_task(
        Task(title="Completed task", status=TaskStatus.DONE),
        db_path=db_path,
    )

    result = generate_morning_brief(
        as_of="2026-12-19",
        stale_days=5,
        save_draft=True,
        use_llm=False,
        memory_path=memory_file,
        db_path=db_path,
    )

    assert result.used_llm is False
    assert "# Daily Sales Morning Brief — Saturday, 2026-12-19" in result.markdown
    assert "Ananya Iyer" in result.markdown
    assert "Send case study" in result.markdown
    assert "Completed task" not in result.markdown
    assert "Onboarding Playbook p.1" in result.markdown
    assert "memory.md" in result.markdown

    assert len(result.citations) == 1
    assert result.citations[0]["title"] == "Onboarding Playbook"
    assert result.citations[0]["page_number"] == 1

    assert result.saved_draft is not None
    assert result.saved_draft.status == DraftStatus.PENDING_APPROVAL
    assert result.saved_draft.lead_id == lead.id
    assert result.saved_draft.citations_json is not None
    saved_citations = json.loads(result.saved_draft.citations_json)
    assert saved_citations[0]["title"] == "Onboarding Playbook"
    assert saved_citations[0]["page_number"] == 1

    assert "draft.create" in _fetch_audit_actions(db_path)


def test_brief_with_mocked_llm_uses_memory_and_rag(tmp_path: Path, db_path: Path) -> None:
    corpus_dir = tmp_path / "docs"
    _seed_corpus(corpus_dir)
    index_folders([corpus_dir], doc_type="book", db_path=db_path)

    memory_file = tmp_path / "memory.md"
    memory_file.write_text("# Rules\n- Keep messages under 40 words.\n", encoding="utf-8")

    add_lead(
        Lead(
            name="Vikram Rao",
            company="OpsGrid",
            pain_point="manual reporting",
            next_action_date="2026-12-19",
            created_at="2026-12-01T10:00:00+00:00",
        ),
        db_path=db_path,
    )

    fake_llm = FakeLLM(
        responses=[
            "# Brief\nPrioritize Vikram Rao at OpsGrid.",
            "Hi Vikram, saw manual reporting is top of mind. Worth a quick 10-minute chat?",
        ]
    )

    result = generate_morning_brief(
        as_of="2026-12-19",
        save_draft=True,
        use_llm=True,
        llm=fake_llm,
        memory_path=memory_file,
        db_path=db_path,
    )

    assert result.used_llm is True
    assert result.markdown == "# Brief\nPrioritize Vikram Rao at OpsGrid."
    assert len(fake_llm.calls) == 2
    assert "Keep messages under 40 words." in fake_llm.calls[0]["user_prompt"]
    assert "Onboarding Playbook" in fake_llm.calls[0]["user_prompt"]
    assert "Onboarding Playbook" in fake_llm.calls[1]["user_prompt"]

    assert result.saved_draft is not None
    assert result.saved_draft.status == DraftStatus.PENDING_APPROVAL
    assert "Hi Vikram" in result.saved_draft.body
    assert result.saved_draft.citations_json is not None


def test_cli_brief_offline_and_draft_approval_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli_p3.db"
    mem_file = tmp_path / "memory.md"
    mem_file.write_text("- Stay concise.\n", encoding="utf-8")
    init_db(db_file)

    lead = add_lead(
        Lead(
            name="Neha Shah",
            company="MetricFlow",
            pain_point="pipeline visibility",
            next_action_date="2026-12-18",
            last_contact_at="2026-12-10T09:00:00+00:00",
        ),
        db_path=db_file,
    )

    # --no-llm works completely offline and queues a Pending Approval draft
    brief_res = runner.invoke(
        app,
        [
            "brief",
            "--no-llm",
            "--save-draft",
            "--as-of",
            "2026-12-19",
            "--memory",
            str(mem_file),
            "--db",
            str(db_file),
        ],
    )
    assert brief_res.exit_code == 0
    assert "Neha Shah" in brief_res.stdout
    assert "as Pending Approval." in brief_res.stdout

    # Without --no-llm, offline LLM failure exits cleanly with tip
    def _offline_generate(self: Any, *args: Any, **kwargs: Any) -> str:
        raise LLMError("Local LLM offline")

    monkeypatch.setattr(LocalLLMClient, "generate", _offline_generate)
    offline_res = runner.invoke(app, ["brief", "--db", str(db_file)])
    assert offline_res.exit_code == 1
    assert "--no-llm" in offline_res.output

    # Add two more pending drafts to test approve, reject, and interactive review
    d_approve = create_draft(
        Draft(
            lead_id=lead.id,
            draft_type=DraftType.EMAIL,
            subject="Intro",
            body="Email body 1",
            citations_json=json.dumps([{"title": "Playbook", "file_path": "/a.pdf", "page_number": 3}]),
        ),
        db_path=db_file,
    )
    d_reject = create_draft(
        Draft(
            lead_id=lead.id,
            draft_type=DraftType.LINKEDIN_DM,
            subject="DM",
            body="DM body 2",
        ),
        db_path=db_file,
    )
    d_skip = create_draft(
        Draft(
            lead_id=lead.id,
            draft_type=DraftType.FOLLOW_UP,
            subject="Later",
            body="Skip body 3",
        ),
        db_path=db_file,
    )

    # Direct approve / reject commands
    app_res = runner.invoke(app, ["draft", "approve", str(d_approve.id), "--db", str(db_file)])
    assert app_res.exit_code == 0
    assert "Approved" in app_res.stdout

    rej_res = runner.invoke(app, ["draft", "reject", str(d_reject.id), "--db", str(db_file)])
    assert rej_res.exit_code == 0
    assert "Rejected" in rej_res.stdout

    missing_res = runner.invoke(app, ["draft", "approve", "9999", "--db", str(db_file)])
    assert missing_res.exit_code == 1

    # Interactive review remaining 2 pending drafts (brief draft + d_skip): approve first, skip second
    review_res = runner.invoke(
        app,
        ["draft", "review", "--db", str(db_file)],
        input="a\ns\n",
    )
    assert review_res.exit_code == 0
    assert "Skip body 3" in review_res.stdout
    assert "-> Approved" in review_res.stdout
    assert "skipped" in review_res.stdout

    remaining = list_pending_drafts(db_path=db_file)
    assert [draft.id for draft in remaining] == [d_skip.id]

    actions = _fetch_audit_actions(db_file)
    assert actions.count("draft.update_status") == 3


def test_brief_uses_any_match_mode_while_router_keeps_all(
    tmp_path: Path,
    db_path: Path,
) -> None:
    corpus_dir = tmp_path / "docs"
    _seed_corpus(corpus_dir)
    index_folders([corpus_dir], doc_type="book", db_path=db_path)

    pain_point = "slow onboarding and manual reporting for the team"
    assert sanitize_fts_query(pain_point, match_mode="any") == (
        '"slow" OR "onboarding" OR "manual" OR "reporting" OR "team"'
    )
    assert sanitize_fts_query("and the for with of to in a an", match_mode="any") == ""
    assert "AND" in sanitize_fts_query(pain_point, match_mode="all")

    add_lead(
        Lead(
            name="Kiran Patel",
            company="StackWatch",
            pain_point=pain_point,
            next_action_date="2026-12-19",
        ),
        db_path=db_path,
    )

    brief = generate_morning_brief(
        as_of="2026-12-19",
        use_llm=False,
        db_path=db_path,
    )
    assert len(brief.citations) == 1
    assert brief.citations[0]["title"] == "Onboarding Playbook"
    assert brief.citations[0]["page_number"] == 1

    # With no cached web result, the router falls back to the closest partial local matches
    # (questions rarely contain every word of a passage); exact matches and the cache still come first.
    router_res = search_router(pain_point, db_path=db_path)
    assert router_res.source == "local"
    assert router_res.local_results[0].title == "Onboarding Playbook"

