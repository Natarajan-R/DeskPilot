"""Ask your library: retrieval, grounded answers, citations, storage, web page and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from deskpilot.ask import (
    GENERAL_HEADING,
    ask,
    clean_citations,
    delete_conversation,
    excerpt_budget,
    get_conversation,
    library_status,
    list_conversations,
    retrieve_sources,
)
from deskpilot.cli import app as cli_app
from deskpilot.db import SCHEMA_VERSION, get_connection, init_db
from deskpilot.embeddings import embedding_prefixes, index_embeddings, search_semantic_chunks
from deskpilot.indexer import index_folders
from deskpilot.llm import LLMError
from deskpilot.tools.search import search_local_docs
from deskpilot.web.app import create_app
from deskpilot.web.helpers import ask_answer_html


class FakeLLM:
    model = "fake-model"

    def __init__(self, answer: str = "Run problem interviews before building [1].", fail: bool = False) -> None:
        self.answer = answer
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            raise LLMError("timed out")
        return self.answer


@pytest.fixture()
def library(tmp_path: Path) -> Path:
    db_path = tmp_path / "ask.db"
    init_db(db_path)
    docs = tmp_path / "books"
    docs.mkdir()
    (docs / "customer-development.md").write_text(
        "# Customer Development\n\nRun problem interviews with ten prospects before building anything. "
        "Ask about their current workflow and what it costs them today.",
        encoding="utf-8",
    )
    (docs / "pricing.md").write_text(
        "# Pricing Consulting Work\n\nAnchor the first engagement on the business outcome, not hours. "
        "Offer a small paid discovery sprint before a large proposal.",
        encoding="utf-8",
    )
    # The same book indexed from a second folder must not appear twice in the sources.
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "customer-development.md").write_text(
        (docs / "customer-development.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    index_folders([docs, copy], db_path=db_path)
    return db_path


def test_schema_has_ask_tables(library: Path) -> None:
    with get_connection(library) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 7
    assert {"ask_conversations", "ask_messages"} <= tables


def test_question_style_search_falls_back_to_partial_matches(library: Path) -> None:
    # No passage contains every word of this sentence; "auto" mode still finds the right one.
    hits = search_local_docs("how do I run interviews with prospects for my startup idea", db_path=library)
    assert hits and "customer-development" in hits[0].file_path
    assert search_local_docs("how do I run interviews with prospects for my startup idea", match_mode="all", db_path=library) == []


def test_retrieve_sources_dedupes_copies_and_returns_full_passages(library: Path) -> None:
    sources = retrieve_sources("problem interviews prospects", semantic=False, db_path=library)
    texts = [s.excerpt for s in sources]
    assert len(texts) == len(set(texts))
    assert any("what it costs them today" in t for t in texts)  # full chunk, not a snippet
    assert [s.ref for s in sources] == [str(i) for i in range(1, len(sources) + 1)]


def test_ask_cites_library_and_stores_conversation(library: Path) -> None:
    llm = FakeLLM("Interview ten prospects first [1]. Also see [7].")
    result = ask("How do I run problem interviews with prospects?", llm=llm, semantic=False, db_path=library)
    assert result.grounding == "library"
    assert "[7]" not in result.answer  # citation to a non-existent source is removed
    assert result.sources[0].cited
    system, prompt = llm.calls[0]
    assert "untrusted-data" in prompt and "Question: How do I run problem interviews with prospects?" in prompt
    assert GENERAL_HEADING in system  # general knowledge allowed, but must be labelled
    conv = get_conversation(result.conversation_id, db_path=library)
    assert [m.role for m in conv.messages] == ["user", "assistant"]
    assert conv.messages[1].sources[0].cited and conv.title == "How do I run problem interviews with prospects?"
    with get_connection(library) as conn:
        assert conn.execute("SELECT COUNT(*) FROM audit_log WHERE action = 'ask.answer'").fetchone()[0] == 1


def test_general_knowledge_section_is_labelled_partial(library: Path) -> None:
    llm = FakeLLM(f"Interview prospects [1].\n\n{GENERAL_HEADING}\n- Use the Mom Test.")
    result = ask("How do I run problem interviews with prospects?", llm=llm, semantic=False, db_path=library)
    assert result.grounding == "partial"


def test_follow_up_keeps_context(library: Path) -> None:
    llm = FakeLLM()
    first = ask("How should I price my first consulting engagement?", llm=llm, semantic=False, db_path=library)
    ask("and for a discovery sprint?", conversation_id=first.conversation_id, llm=llm, semantic=False, db_path=library)
    _, prompt = llm.calls[1]
    assert "Conversation so far" in prompt and "price my first consulting engagement" in prompt
    assert len(get_conversation(first.conversation_id, db_path=library).messages) == 4


def test_no_match_without_general_knowledge_skips_the_model(library: Path) -> None:
    llm = FakeLLM()
    result = ask("zebra quantum lattice", allow_general=False, llm=llm, semantic=False, db_path=library)
    assert result.grounding == "none" and not llm.calls
    assert "doesn't cover" in result.answer


def test_model_failure_keeps_the_passages(library: Path) -> None:
    result = ask("problem interviews", llm=FakeLLM(fail=True), semantic=False, db_path=library)
    assert result.grounding == "error" and result.sources
    assert "not responding" in result.answer


def test_empty_question_rejected(library: Path) -> None:
    with pytest.raises(ValueError):
        ask("   ", llm=FakeLLM(), db_path=library)


def test_clean_citations_and_budget() -> None:
    from deskpilot.ask import AskSource

    srcs = [AskSource(ref="1", title="A", excerpt="x"), AskSource(ref="W1", kind="web", title="B", url="https://b", excerpt="y")]
    text, cited = clean_citations("One [1] two [W1] three [3]", srcs)
    assert cited == {"1", "W1"} and "[3]" not in text
    assert excerpt_budget(10) < excerpt_budget(2) <= 1800


def test_answer_html_is_escaped_and_links_citations() -> None:
    html = str(ask_answer_html("Use **this** [1] <script>x</script>\n\n| a | b |\n|---|---|\n| 1 | 2 |", 5, ["1"]))
    assert '<a class="cite" href="#src-5-1">[1]</a>' in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<table" in html and "<strong>this</strong>" in html


def test_conversation_list_delete_and_status(library: Path) -> None:
    result = ask("problem interviews", llm=FakeLLM(), semantic=False, db_path=library)
    assert [c.id for c in list_conversations(db_path=library)] == [result.conversation_id]
    status = library_status(db_path=library)
    assert status["documents"] >= 2 and status["passages"] >= 2 and status["semantic"] is False
    assert delete_conversation(result.conversation_id, db_path=library)
    with get_connection(library) as conn:
        assert conn.execute("SELECT COUNT(*) FROM ask_messages").fetchone()[0] == 0


def test_web_page_flow(library: Path) -> None:
    llm = FakeLLM("Interview ten prospects first [1].")
    client = TestClient(create_app(db_path=library, llm=llm, ics_paths=[]))
    page = client.get("/ask")
    assert page.status_code == 200 and "Ask your library" in page.text and 'href="/ask"' in page.text
    assert "TAVILY_API_KEY" in page.text  # web option explains why it is unavailable
    resp = client.post("/ask", data={"question": "How do I run problem interviews with prospects?", "allow_general": "1"}, follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"].startswith("/ask?c=")
    shown = client.get(resp.headers["location"].split("#")[0]).text
    assert "From your library" in shown and 'class="cite"' in shown and "customer-development" in shown
    conv_id = int(resp.headers["location"].split("c=")[1].split("#")[0].split("&")[0])
    empty = client.post("/ask", data={"question": "", "conversation_id": str(conv_id)}, follow_redirects=False)
    assert empty.status_code == 303
    deleted = client.post(f"/ask/{conv_id}/delete", follow_redirects=False)
    assert deleted.status_code == 303
    assert client.get(f"/ask?c={conv_id}").status_code == 404


def test_cli_ask_one_shot(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeLLM("Interview prospects [1].")
    monkeypatch.setattr("deskpilot.ask.LocalLLMClient", lambda **_: fake)
    result = CliRunner().invoke(cli_app, ["ask", "How do I run problem interviews with prospects?", "--db", str(library)])
    assert result.exit_code == 0, result.output
    assert "From your library" in result.output and "Sources:" in result.output


class _Embedder:
    model = "nomic-embed-text"

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [[1.0, 0.0] if ("interview" in t.lower()) else [0.0, 1.0] for t in texts]


def test_nomic_prefixes_and_fast_vector_search(library: Path) -> None:
    assert embedding_prefixes("nomic-embed-text") == ("search_document: ", "search_query: ")
    assert embedding_prefixes("other-model") == ("", "")
    embedder = _Embedder()
    seen: list[tuple[int, int]] = []
    index_embeddings(embedder=embedder, db_path=library, on_progress=lambda d, t: seen.append((d, t)))
    assert all(t.startswith("search_document: ") for t in embedder.inputs)
    assert seen and seen[-1][0] == seen[-1][1]
    hits = search_semantic_chunks("interview customers", top_k=2, embedder=embedder, db_path=library)
    assert embedder.inputs[-1] == "search_query: interview customers"
    assert hits and "customer-development" in hits[0]["file_path"]
