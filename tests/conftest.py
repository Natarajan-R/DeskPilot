"""Shared pytest configuration: deterministic timezone, host allowlist, and inline indexing."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _deskpilot_test_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    # Never read the real ./backups folder; give each test a fresh, recent backup marker so
    # "no recent backup" warnings only appear in tests that ask for them.
    backups = Path(tmp_path_factory.mktemp("backups"))
    (backups / "deskpilot-2000-01-01_000000.db").write_bytes(b"")
    monkeypatch.setenv("DESKPILOT_BACKUP_DIR", str(backups))
    # Fixed timezone so local-date logic (stale leads, scorecard windows, calendar) is deterministic.
    monkeypatch.setenv("DESKPILOT_TIMEZONE", "UTC")
    # Starlette's TestClient sends Host: testserver; production defaults allow localhost only.
    monkeypatch.setenv("DESKPILOT_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver")
    # Run Knowledge Base indexing jobs inline so tests can assert on results immediately.
    monkeypatch.setenv("DESKPILOT_BACKGROUND_INDEXING", "false")
    for name in (
        "DESKPILOT_FOLLOWUP_DAYS",
        "DESKPILOT_OWNER_EMAILS",
        "DESKPILOT_WEEKLY_OUTREACH_TARGET",
        "DESKPILOT_WEB_SEARCH_ENABLED",
        "DESKPILOT_EMBED_ENABLED",
        "DESKPILOT_EMBED_BASE_URL",
        "DESKPILOT_EMBED_MODEL",
        "DESKPILOT_EMBED_DOC_PREFIX",
        "DESKPILOT_EMBED_QUERY_PREFIX",
        "DESKPILOT_LLM_CONTEXT",
        "DESKPILOT_ASK_TIMEOUT",
        "TAVILY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
