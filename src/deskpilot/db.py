"""SQLite database connection, versioned schema migrations, time helpers, and audit logging."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import date, datetime, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_DB_PATH = Path("data/deskpilot.db")
DEFAULT_BUSY_TIMEOUT_SECONDS = 30.0

# Base (version 1) schema. Every statement is idempotent so it is safe on any existing database;
# later changes are applied by the numbered migrations below and tracked via PRAGMA user_version.
SCHEMA_SQL = """
-- 1. Mini CRM (Leads & Pipeline)
CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    company TEXT,
    role TEXT,
    linkedin_url TEXT,
    email TEXT,
    source TEXT,
    stage TEXT NOT NULL DEFAULT 'Connected'
        CHECK (stage IN ('Connected', 'Replied', 'Discovery', 'Proposal', 'Closed', 'Lost')),
    pain_point TEXT,
    next_action_date TEXT,
    last_contact_at TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Outreach & Content Drafts (Human-in-the-Loop Gate)
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER REFERENCES leads(id) ON DELETE SET NULL,
    draft_type TEXT NOT NULL
        CHECK (draft_type IN ('linkedin_dm', 'email', 'follow_up', 'linkedin_post', 'call_script')),
    subject TEXT,
    body TEXT NOT NULL,
    citations_json TEXT,
    status TEXT NOT NULL DEFAULT 'Pending Approval'
        CHECK (status IN ('Pending Approval', 'Approved', 'Sent', 'Rejected')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Local Document & Web-PDF Index
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE NOT NULL,
    title TEXT,
    doc_type TEXT
        CHECK (doc_type IS NULL OR doc_type IN ('book', 'web_pdf', 'note')),
    sha256_hash TEXT NOT NULL,
    page_count INTEGER,
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER,
    chunk_text TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunks_fts USING fts5(
    chunk_text,
    content='doc_chunks',
    content_rowid='id'
);

-- 4. Web Query Cache DB
CREATE TABLE IF NOT EXISTS query_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_text TEXT UNIQUE NOT NULL,
    summary TEXT NOT NULL,
    sources_json TEXT,
    ttl_days INTEGER NOT NULL DEFAULT 7 CHECK (ttl_days >= 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 5. Tasks & Weekly Scorecard Goals
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT,
    title TEXT NOT NULL,
    due_date TEXT,
    priority TEXT NOT NULL DEFAULT 'Medium'
        CHECK (priority IN ('Low', 'Medium', 'High')),
    status TEXT NOT NULL DEFAULT 'Todo'
        CHECK (status IN ('Todo', 'In Progress', 'Waiting', 'Done')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. Audit Log
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL,
    payload_json TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 7. Watched Knowledge Base Folders
CREATE TABLE IF NOT EXISTS watched_folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    label TEXT,
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_indexed_at TEXT
);
"""


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_column_if_missing(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    if column not in _column_names(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _migration_2(conn: sqlite3.Connection) -> None:
    """Deal tracking, interaction history (touches), background index jobs, and indexes."""
    _add_column_if_missing(conn, "leads", "deal_value", "REAL CHECK (deal_value IS NULL OR deal_value >= 0)")
    _add_column_if_missing(conn, "leads", "expected_close_date", "TEXT")
    _add_column_if_missing(
        conn,
        "leads",
        "offer",
        "TEXT CHECK (offer IS NULL OR offer IN ('Product', 'Consulting'))",
    )
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS touches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
            occurred_at TEXT NOT NULL,
            channel TEXT NOT NULL
                CHECK (channel IN ('linkedin', 'email', 'call', 'meeting', 'other')),
            direction TEXT NOT NULL CHECK (direction IN ('outbound', 'inbound')),
            summary TEXT,
            draft_id INTEGER REFERENCES drafts(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS index_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            folder_id INTEGER NOT NULL REFERENCES watched_folders(id) ON DELETE CASCADE,
            status TEXT NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued', 'running', 'done', 'failed')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            started_at TEXT,
            finished_at TEXT,
            summary_json TEXT,
            error TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_touches_lead ON touches(lead_id, occurred_at);
        CREATE INDEX IF NOT EXISTS idx_touches_occurred ON touches(occurred_at);
        CREATE INDEX IF NOT EXISTS idx_leads_email ON leads(email);
        CREATE INDEX IF NOT EXISTS idx_leads_linkedin ON leads(linkedin_url);
        CREATE INDEX IF NOT EXISTS idx_leads_next_action ON leads(next_action_date);
        CREATE INDEX IF NOT EXISTS idx_drafts_lead_status ON drafts(lead_id, status);
        CREATE INDEX IF NOT EXISTS idx_audit_action_created ON audit_log(action, created_at);
        CREATE INDEX IF NOT EXISTS idx_doc_chunks_document ON doc_chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_index_jobs_folder ON index_jobs(folder_id, id);
        """
    )


def refresh_lead_match_keys(conn: sqlite3.Connection) -> int:
    """Recompute duplicate-detection keys where they are missing or stale; return rows fixed.

    Runs at every init so rows written by an older DeskPilot (or by hand) stay detectable.
    """
    from deskpilot.tools.crm import lead_match_keys  # local import: avoids a circular import

    fixed = 0
    rows = conn.execute(
        "SELECT id, email, linkedin_url, name, company, email_key, linkedin_key, name_company_key FROM leads"
    ).fetchall()
    for row in rows:
        keys = lead_match_keys(row[1], row[2], row[3], row[4])
        if tuple(keys) != (row[5], row[6], row[7]):
            conn.execute(
                "UPDATE leads SET email_key = ?, linkedin_key = ?, name_company_key = ? WHERE id = ?",
                (*keys, row[0]),
            )
            fixed += 1
    return fixed


def _migration_3(conn: sqlite3.Connection) -> None:
    """Indexed duplicate-detection keys on leads (email, LinkedIn profile, name+company)."""

    _add_column_if_missing(conn, "leads", "email_key", "TEXT")
    _add_column_if_missing(conn, "leads", "linkedin_key", "TEXT")
    _add_column_if_missing(conn, "leads", "name_company_key", "TEXT")
    refresh_lead_match_keys(conn)
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_leads_email_key ON leads(email_key);
        CREATE INDEX IF NOT EXISTS idx_leads_linkedin_key ON leads(linkedin_key);
        CREATE INDEX IF NOT EXISTS idx_leads_name_company_key ON leads(name_company_key);
        """
    )


def _migration_4(conn: sqlite3.Connection) -> None:
    """Next-step text on leads, reusable message snippets, and a recycle bin for undoing deletes."""
    _add_column_if_missing(conn, "leads", "next_step", "TEXT")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS snippets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS trash (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL CHECK (kind IN ('lead', 'draft', 'task')),
            label TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            deleted_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_trash_kind_deleted ON trash(kind, deleted_at);
        """
    )


def _migration_5(conn: sqlite3.Connection) -> None:
    """Qualification factors, lost reasons, campaigns, touch context and account research reports."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            channel TEXT,
            offer TEXT CHECK (offer IS NULL OR offer IN ('Product', 'Consulting')),
            start_date TEXT,
            end_date TEXT,
            notes TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS account_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            model TEXT NOT NULL,
            used_web INTEGER NOT NULL DEFAULT 0,
            summary TEXT,
            facts_json TEXT NOT NULL DEFAULT '[]',
            hypotheses_json TEXT NOT NULL DEFAULT '[]',
            questions_json TEXT NOT NULL DEFAULT '[]',
            sources_json TEXT NOT NULL DEFAULT '[]',
            angle TEXT,
            status TEXT NOT NULL DEFAULT 'unreviewed'
                CHECK (status IN ('unreviewed', 'reviewed', 'rejected')),
            reviewed_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_account_reports_lead ON account_reports(lead_id, created_at);
        """
    )
    for column in ("fit_company", "fit_problem", "fit_authority", "fit_opportunity"):
        _add_column_if_missing(
            conn, "leads", column, f"INTEGER CHECK ({column} IS NULL OR {column} BETWEEN 0 AND 2)"
        )
    _add_column_if_missing(conn, "leads", "lost_reason", "TEXT")
    _add_column_if_missing(
        conn, "leads", "campaign_id", "INTEGER REFERENCES campaigns(id) ON DELETE SET NULL"
    )
    _add_column_if_missing(conn, "touches", "context", "TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_leads_campaign ON leads(campaign_id)")


def _migration_6(conn: sqlite3.Connection) -> None:
    """Optional local vector embeddings for hybrid semantic + FTS5 search."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS doc_embeddings (
            chunk_id INTEGER PRIMARY KEY REFERENCES doc_chunks(id) ON DELETE CASCADE,
            model TEXT NOT NULL,
            dims INTEGER NOT NULL CHECK (dims > 0),
            vector BLOB NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_doc_embeddings_model ON doc_embeddings(model);
        """
    )


def _migration_7(conn: sqlite3.Connection) -> None:
    """Saved "Ask your library" conversations: questions, grounded answers and their sources."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ask_conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ask_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES ask_conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            grounding TEXT CHECK (grounding IS NULL OR grounding IN ('library', 'partial', 'general', 'none', 'error')),
            model TEXT,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ask_messages_conversation ON ask_messages(conversation_id, id);
        CREATE INDEX IF NOT EXISTS idx_ask_conversations_updated ON ask_conversations(updated_at);
        """
    )


# Ordered (version, migration) pairs. Append new migrations; never edit applied ones.
MIGRATIONS: list[tuple[int, Callable[[sqlite3.Connection], None]]] = [
    (2, _migration_2),
    (3, _migration_3),
    (4, _migration_4),
    (5, _migration_5),
    (6, _migration_6),
    (7, _migration_7),
]
SCHEMA_VERSION = MIGRATIONS[-1][0]


def resolve_db_path(db_path: str | Path | None = None) -> str:
    """Resolve the database path from argument, env var, or default location."""
    if db_path is not None:
        return str(db_path)
    env_path = os.getenv("DESKPILOT_DB_PATH")
    if env_path:
        return env_path
    return str(DEFAULT_DB_PATH)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def local_tz() -> tzinfo:
    """Return the user's timezone: DESKPILOT_TIMEZONE (IANA name) or the system local zone."""
    name = os.getenv("DESKPILOT_TIMEZONE", "").strip()
    if name:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return datetime.now().astimezone().tzinfo or timezone.utc


def today_local() -> date:
    """Return today's date in the user's timezone."""
    return datetime.now(local_tz()).date()


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse a stored ISO date/datetime into an aware UTC datetime.

    Naive values (e.g. SQLite CURRENT_TIMESTAMP) are UTC by convention. Date-only values are
    interpreted as local midnight.
    """
    if not value:
        return None
    text = value.strip()
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        if len(normalized) == 10:
            day = date.fromisoformat(normalized)
            return datetime(day.year, day.month, day.day, tzinfo=local_tz()).astimezone(timezone.utc)
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_local_date(value: str | None) -> date | None:
    """Convert a stored ISO date/datetime into a calendar date in the user's timezone."""
    if not value:
        return None
    text = value.strip()
    if len(text) == 10:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    dt = parse_timestamp(text)
    return dt.astimezone(local_tz()).date() if dt is not None else None


def _configure_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {int(DEFAULT_BUSY_TIMEOUT_SECONDS * 1000)};")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a configured SQLite connection that commits on success and rolls back on error."""
    target = resolve_db_path(db_path)
    if target != ":memory:" and not target.startswith("file:"):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = _configure_connection(
        sqlite3.connect(target, timeout=DEFAULT_BUSY_TIMEOUT_SECONDS, check_same_thread=False)
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


PRE_MIGRATION_BACKUPS_KEPT = 3


def _database_file(conn: sqlite3.Connection) -> Path | None:
    for row in conn.execute("PRAGMA database_list").fetchall():
        if row[1] == "main" and row[2]:
            return Path(row[2])
    return None


def secure_file(path: Path) -> None:
    """Make a database/backup file readable by its owner only (best effort, POSIX)."""
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        pass


def backup_before_migration(conn: sqlite3.Connection, from_version: int, to_version: int) -> Path | None:
    """Copy an existing database next to itself before upgrading it; keep the newest few copies."""
    db_file = _database_file(conn)
    if db_file is None or not db_file.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = db_file.with_name(f"{db_file.stem}.pre-v{from_version}-to-v{to_version}-{stamp}.db")
    dst = sqlite3.connect(target)
    try:
        conn.backup(dst)
        check = str(dst.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        dst.close()
    secure_file(target)
    if check != "ok":
        target.unlink(missing_ok=True)
        raise RuntimeError(f"pre-migration backup integrity check failed: {check}")
    old = sorted(db_file.parent.glob(f"{db_file.stem}.pre-v*-to-v*-*.db"), key=lambda p: p.stat().st_mtime)
    for stale in old[:-PRE_MIGRATION_BACKUPS_KEPT]:
        stale.unlink(missing_ok=True)
    return target


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """Create the base schema and apply pending numbered migrations. Returns versions applied.

    An existing database (one that already has tables) is backed up next to itself first,
    so an upgrade can always be undone by copying that file back.
    """
    existing_tables = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'leads'"
    ).fetchone()[0]
    current = get_schema_version(conn)
    pending = [version for version, _ in MIGRATIONS if version > current]
    if existing_tables and pending:
        backup_before_migration(conn, current, pending[-1])
    conn.executescript(SCHEMA_SQL)
    applied: list[int] = []
    for version, migrate in MIGRATIONS:
        if version <= current:
            continue
        migrate(conn)
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()
        applied.append(version)
    conn.execute("PRAGMA foreign_keys = ON;")
    return applied


def init_schema(conn: sqlite3.Connection) -> None:
    """Idempotently initialize and migrate DeskPilot tables on an existing connection."""
    _configure_connection(conn)
    apply_migrations(conn)
    conn.commit()


def init_db(db_path: str | Path | None = None) -> Path:
    """Idempotently create, initialize, and migrate the DeskPilot SQLite database file."""
    target = resolve_db_path(db_path)
    with get_connection(target) as conn:
        apply_migrations(conn)
        refresh_lead_match_keys(conn)
    if target != ":memory:" and not target.startswith("file:"):
        secure_file(Path(target))
        try:
            os.chmod(Path(target).parent, 0o700)
        except OSError:
            pass
    return Path(target)


def write_audit_log(
    conn: sqlite3.Connection,
    action: str,
    payload: Mapping[str, Any] | None = None,
) -> int:
    """Record a mutating action inside the caller's database transaction."""
    payload_json = (
        json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, default=str)
        if payload is not None
        else None
    )
    cursor = conn.execute(
        """
        INSERT INTO audit_log (action, payload_json, created_at)
        VALUES (?, ?, ?)
        """,
        (action, payload_json, utc_now_iso()),
    )
    return int(cursor.lastrowid)
