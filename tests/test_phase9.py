"""Phase 9 tests: CSP hardening, race/symlink fixes, schema v6, and hybrid semantic search."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from deskpilot.cli import app as cli_app
from deskpilot.db import SCHEMA_VERSION, get_connection, init_db
from deskpilot.embeddings import (
    EmbeddingError,
    LocalEmbeddingClient,
    cosine_similarity,
    index_embeddings,
    pack_vector,
    rrf_fuse,
    unpack_vector,
)
from deskpilot.indexer import index_folders
from deskpilot.models import Lead
from deskpilot.tools import (
    FolderBusyError,
    add_lead,
    add_watched_folder,
    list_leads,
    list_watched_folders,
    remove_watched_folder,
    search_local_docs,
)
from deskpilot.tools.search import SearchResult
from deskpilot.web import create_app


class _FakeEmbedder:
    """Deterministic toy embedder mapping text concepts to orthogonal axes."""

    model = "toy-embed-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            pricing = 1.0 if any(w in low for w in ("cost", "pricing", "budget", "pushback")) else 0.0
            onboard = 1.0 if any(w in low for w in ("handoff", "onboarding", "checklist", "kickoff")) else 0.0
            norm = math.sqrt(pricing * pricing + onboard * onboard) or 1.0
            vectors.append([pricing / norm, onboard / norm])
        return vectors


class _OfflineEmbedder:
    model = "toy-embed-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingError("embedding server offline")


def test_strict_csp_header_and_no_inline_event_handlers(tmp_path: Path) -> None:
    db_path = tmp_path / "csp.db"
    init_db(db_path)
    add_lead(Lead(name="Priya Nair", company="Acme"), db_path=db_path)
    client = TestClient(create_app(db_path=db_path, as_of="2026-12-19"))

    inline_handler_re = re.compile(r"\bon(?:submit|click|change|input|load|error)=", re.IGNORECASE)
    for route in ("/", "/crm", "/campaigns", "/drafts", "/tasks", "/knowledge", "/scorecard"):
        res = client.get(route)
        assert res.status_code == 200
        csp = res.headers["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
        assert "object-src 'none'" in csp
        assert "base-uri 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert not inline_handler_re.search(res.text), f"Inline JS handler found on {route}"
        assert "/static/app.js" in res.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "data-confirm" in js.text
    assert "data-copy-target" in js.text
    assert "data-autosubmit" in js.text


def test_remove_watched_folder_refused_while_job_active(tmp_path: Path) -> None:
    db_path = tmp_path / "busy.db"
    init_db(db_path)
    folder_dir = tmp_path / "books"
    folder_dir.mkdir()
    folder = add_watched_folder(folder_dir, label="Books", db_path=db_path)

    client = TestClient(create_app(db_path=db_path, as_of="2026-12-19"))
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO index_jobs (folder_id, status, created_at) VALUES (?, 'running', '2026-12-19T10:00:00+00:00')",
            (folder.id,),
        )

    with pytest.raises(FolderBusyError, match="running"):
        remove_watched_folder(folder.id, db_path=db_path)
    assert len(list_watched_folders(db_path=db_path)) == 1

    web_res = client.post(f"/knowledge/{folder.id}/delete", follow_redirects=True)
    assert web_res.status_code == 200
    assert "Cannot remove watched folder" in web_res.text
    assert len(list_watched_folders(db_path=db_path)) == 1

    with get_connection(db_path) as conn:
        conn.execute("UPDATE index_jobs SET status = 'done' WHERE folder_id = ?", (folder.id,))

    remove_watched_folder(folder.id, db_path=db_path)
    assert list_watched_folders(db_path=db_path) == []


def test_replaced_symlink_escaping_root_is_pruned(tmp_path: Path) -> None:
    db_path = tmp_path / "symlink.db"
    init_db(db_path)
    watched = tmp_path / "watched"
    watched.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive outside secret token", encoding="utf-8")

    note = watched / "note.txt"
    note.write_text("original allowed note token", encoding="utf-8")
    assert index_folders([watched], db_path=db_path).indexed == 1
    assert len(search_local_docs("allowed", db_path=db_path)) == 1

    note.unlink()
    note.symlink_to(outside)

    summary = index_folders([watched], db_path=db_path)
    assert summary.removed == 1
    assert search_local_docs("allowed", db_path=db_path) == []
    assert search_local_docs("sensitive", db_path=db_path) == []


def test_schema_v5_upgrades_to_v6_with_doc_embeddings(tmp_path: Path) -> None:
    db_path = tmp_path / "v5.db"
    init_db(db_path)
    lead = add_lead(Lead(name="Kiran Dev", company="GridOps"), db_path=db_path)
    with get_connection(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS doc_embeddings")
        conn.execute("PRAGMA user_version = 5")

    init_db(db_path)
    assert SCHEMA_VERSION >= 6
    assert [item.id for item in list_leads(db_path=db_path)] == [lead.id]

    with get_connection(db_path) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'doc_embeddings'"
        ).fetchone()
    assert version >= 6
    assert table is not None


def test_vector_helpers_rrf_and_local_embedding_client(monkeypatch: pytest.MonkeyPatch) -> None:
    vec = [0.25, -0.5, 0.75]
    unpacked = unpack_vector(pack_vector(vec))
    assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(vec, unpacked, strict=True))
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    r1 = SearchResult(document_id=1, chunk_id=10, file_path="/a.md", snippet="a", score=1.0)
    r2 = SearchResult(document_id=2, chunk_id=20, file_path="/b.md", snippet="b", score=0.9)
    r3 = SearchResult(document_id=3, chunk_id=30, file_path="/c.md", snippet="c", score=0.8)
    fused = rrf_fuse([[r1, r2], [r2, r3]], top_k=3)
    assert fused[0].chunk_id == 20  # appears in both lists

    class _FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        # Intentionally return index 1 before index 0 to verify ordering
        return _FakeResponse(
            json.dumps(
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    client = LocalEmbeddingClient(base_url="http://127.0.0.1:11434/v1/", model="nomic-embed-text")
    out = client.embed(["first", "second"])
    assert captured["url"] == "http://127.0.0.1:11434/v1/embeddings"
    assert captured["body"] == {"model": "nomic-embed-text", "input": ["first", "second"]}
    assert out == [[1.0, 0.0], [0.0, 1.0]]


def test_hybrid_semantic_search_finds_paraphrases_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "hybrid.db"
    init_db(db_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sales.md").write_text(
        "# Objection Guide\n\nWhen buyers question cost and budget pushback, anchor on ROI.",
        encoding="utf-8",
    )
    (docs / "ops.md").write_text(
        "# Onboarding Guide\n\nAutomated handoff checklists reduce delays for new customers.",
        encoding="utf-8",
    )
    index_folders([docs], db_path=db_path)

    embedder = _FakeEmbedder()
    first = index_embeddings(embedder=embedder, db_path=db_path)
    assert first.embedded == 2
    assert first.skipped == 0
    assert first.dims == 2

    second = index_embeddings(embedder=embedder, db_path=db_path)
    assert second.embedded == 0
    assert second.skipped == 2

    with get_connection(db_path) as conn:
        actions = [
            row["action"]
            for row in conn.execute("SELECT action FROM audit_log ORDER BY id ASC").fetchall()
        ]
    assert actions.count("embeddings.index") == 2

    # Pure FTS5 misses paraphrase ("pricing" is not in sales.md)
    assert search_local_docs("pricing", db_path=db_path) == []

    # Hybrid semantic search finds Objection Guide via cosine similarity + RRF
    hits = search_local_docs("pricing", semantic=True, embedder=embedder, db_path=db_path)
    assert len(hits) >= 1
    assert hits[0].title == "Objection Guide"

    # Graceful fallback to FTS5 when embedding endpoint is offline
    fallback = search_local_docs("handoff", semantic=True, embedder=_OfflineEmbedder(), db_path=db_path)
    assert len(fallback) == 1
    assert fallback[0].title == "Onboarding Guide"

    # CLI embed & search --semantic smoke test
    monkeypatch.setattr("deskpilot.embeddings.LocalEmbeddingClient", lambda **kw: _FakeEmbedder())
    runner = CliRunner()
    emb_res = runner.invoke(cli_app, ["embed", "--db", str(db_path)])
    assert emb_res.exit_code == 0
    assert "Model: toy-embed-v1" in emb_res.stdout

    srch_res = runner.invoke(cli_app, ["search", "pricing", "--semantic", "--db", str(db_path)])
    assert srch_res.exit_code == 0
    assert "Objection Guide" in srch_res.stdout


def test_pre_migration_backup_runs_integrity_check_and_index_lock_file(tmp_path: Path) -> None:
    import sqlite3

    from deskpilot.db import backup_before_migration

    db_path = tmp_path / "mig.db"
    init_db(db_path)
    add_lead(Lead(name="Verify Backup", company="SafeOps"), db_path=db_path)

    with get_connection(db_path) as conn:
        copy_path = backup_before_migration(conn, 5, 6)
    assert copy_path is not None and copy_path.exists()
    with sqlite3.connect(copy_path) as check_conn:
        assert check_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("cross process lock test", encoding="utf-8")
    assert index_folders([docs], db_path=db_path).indexed == 1
    lock_file = tmp_path / ".mig.index.lock"
    assert lock_file.exists()


def test_browser_form_post_with_null_origin_is_allowed_when_same_origin(tmp_path: Path) -> None:
    """Chrome may send 'Origin: null' on same-origin form posts; Sec-Fetch-Site decides."""
    from fastapi.testclient import TestClient

    from deskpilot.web import create_app

    db = tmp_path / "t.db"
    init_db(db)
    client = TestClient(create_app(db_path=db, ics_paths=[]))
    ok = client.post("/tasks", data={"title": "From a real browser"}, follow_redirects=False,
                     headers={"Origin": "null", "Sec-Fetch-Site": "same-origin"})
    assert ok.status_code == 303
    assert client.get("/tasks").headers["referrer-policy"] == "same-origin"
    forged = client.post("/tasks", data={"title": "x"}, headers={"Origin": "null"}, follow_redirects=False)
    assert forged.status_code == 403
    cross = client.post("/tasks", data={"title": "x"}, follow_redirects=False,
                        headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})
    assert cross.status_code == 403
