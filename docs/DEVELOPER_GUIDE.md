# DeskPilot Developer Guide

This guide is for engineers who maintain or extend DeskPilot. It explains how the system is put together, how data moves through it, and the conventions every change must follow. For day-to-day *usage* (screens, commands, workflows) see the [User Guide](USER_GUIDE.md).

Version covered: **0.4.0** (schema version **5**).

---

## Table of contents

1. [What DeskPilot is (technically)](#1-what-deskpilot-is-technically)
2. [Design principles](#2-design-principles)
3. [Repository layout](#3-repository-layout)
4. [Architecture](#4-architecture)
5. [Data model and schema](#5-data-model-and-schema)
6. [Schema migrations](#6-schema-migrations)
7. [Core components](#7-core-components)
8. [Key data flows (sequence diagrams)](#8-key-data-flows-sequence-diagrams)
9. [Web layer internals](#9-web-layer-internals)
10. [Security model](#10-security-model)
11. [Time and timezones](#11-time-and-timezones)
12. [Concurrency model](#12-concurrency-model)
13. [Configuration reference](#13-configuration-reference)
14. [Testing](#14-testing)
15. [Development workflow](#15-development-workflow)
16. [Extending DeskPilot (recipes)](#16-extending-deskpilot-recipes)
17. [Operations: deployment, automation, backup](#17-operations-deployment-automation-backup)
18. [Known limitations and future work](#18-known-limitations-and-future-work)
19. [About the author](#19-about-the-author)

---

## 1. What DeskPilot is (technically)

DeskPilot is a **single-user, local-first** Python application: a sales "chief of staff" for a founder. It combines:

* a **mini CRM** (leads, stages, deal value, interaction history called *touches*),
* a **human-approved outreach queue** (drafts are never sent automatically),
* a **morning brief** that merges calendar, CRM, tasks and local-document excerpts, optionally rewritten by a **local LLM**,
* a **local knowledge base** (PDF/EPUB/Markdown/text indexed into SQLite FTS5),
* a **scorecard** that measures outcomes (outreach, replies, stage progress, pipeline value) plus an all-time **conversion funnel**, revenue by source and lost reasons,
* **decision support**: an explainable qualification score and priority bucket per lead, context-aware follow-up timing, a deterministic next-action recommendation, campaigns with per-campaign results, and LLM **account research** reports that separate cited facts from hypotheses.

Everything runs on the user's machine: one SQLite file, a local OpenAI-compatible LLM server (Ollama / llama.cpp), and optional, explicitly triggered web search (Tavily). There are two front ends over the same tool layer: a **Typer CLI** and a **FastAPI + Jinja2 dashboard**.

| Concern | Technology |
|---|---|
| Language | Python ≥ 3.11 (developed on 3.12) |
| Storage | SQLite (WAL mode, FTS5, `PRAGMA user_version` migrations) |
| Validation | Pydantic v2 models (`extra="forbid"`) |
| CLI | Typer |
| Web | FastAPI, Starlette, Jinja2 templates, plain CSS (no JS framework) |
| Documents | PyMuPDF (PDF/EPUB), plain-text readers |
| Calendar | `icalendar` + `recurring-ical-events`, `zoneinfo` / `tzdata` |
| LLM | Any OpenAI-compatible `/v1/chat/completions` endpoint, called via `urllib` |
| Web search | Tavily REST API via `urllib` (opt-in, cached) |
| Tests / lint | pytest, Starlette `TestClient` (needs `httpx2`), ruff |

---

## 2. Design principles

These are the rules the codebase is built around. New code should keep them true.

1. **Local-first and private.** No data leaves the machine except (a) calls to the user's own LLM endpoint and (b) web searches the user explicitly runs. The morning brief and timers never call the internet.
2. **Human in the loop.** The system drafts, the human approves and sends. There is no code path that sends a message. "Mark Sent" only *records* that the human sent it.
3. **One deterministic tool layer.** All business rules live in `deskpilot.tools.*` (plus `brief.py`, `indexer.py`, `calendar_ics.py`). The CLI and the web app are thin adapters. They parse input, call tools and render output, and never write SQL themselves.
4. **Every mutation is audited** in the same transaction (`write_audit_log`). The audit log is also a data source: the scorecard derives stage progress from it.
5. **The LLM is optional and untrusted.** Every feature works with `--no-llm`. The LLM only rewrites text, and its output is stripped of reasoning blocks and treated as a draft.
6. **Fail soft at the edges.** A malformed `.ics`, an unreadable PDF, a missing folder or an LLM timeout is logged or shown to the user, and never crashes the brief or the dashboard.
7. **Upgrades never lose data.** Schema changes go through numbered, additive migrations. Users upgrade by starting the app.

---

## 3. Repository layout

```
DeskPilot/
├── src/deskpilot/
│   ├── __init__.py          # __version__
│   ├── models.py            # Pydantic models, enums, field validators
│   ├── db.py                # connection, schema, migrations, time helpers, audit log
│   ├── memory.py            # loads memory.md (user's positioning/rules) as LLM context
│   ├── llm.py               # LocalLLMClient (OpenAI-compatible), strip_reasoning(), fence() for untrusted text
│   ├── embeddings.py        # optional local vector embeddings, numpy (or stdlib) similarity, Reciprocal Rank Fusion (RRF)
│   ├── ask.py               # "Ask your library": retrieval, grounded prompt, citation cleaning, saved conversations
│   ├── backup.py            # backup, backup status, restore, full JSON export
│   ├── calendar_ics.py      # .ics parsing: recurrence, timezones, attendees, cache
│   ├── indexer.py           # incremental document indexing → documents/doc_chunks/FTS5
│   ├── brief.py             # Morning Brief orchestration, meeting prep (+ optional draft generation)
│   ├── drafting.py          # on-demand drafts: a message for one lead, or a LinkedIn post on a topic
│   ├── notify.py            # desktop notification summary (notify-send / osascript)
│   ├── research.py          # account research reports (cited facts vs hypotheses), review status
│   ├── cli.py               # Typer CLI: `deskpilot ...`
│   ├── tools/
│   │   ├── __init__.py      # public tool API (re-exports)
│   │   ├── crm.py           # leads, duplicate keys, touches, follow-up rules (re-exports crm_accounts)
│   │   ├── crm_accounts.py  # company grouping, similar/email lookups, transactional lead merge
│   │   ├── drafts.py        # draft CRUD + approval state machine
│   │   ├── tasks.py         # task CRUD
│   │   ├── snippets.py      # reusable message snippets
│   │   ├── trash.py         # recycle bin: snapshot on delete, restore within 30 days
│   │   ├── attention.py     # counts for menu badges and notifications
│   │   ├── lead_io.py       # CSV import/export, calendar-attendee lead capture
│   │   ├── scorecard.py     # outcome metrics (rolling window, weekly trend)
│   │   ├── analytics.py     # all-time funnel, win rate, deal size, cycle, revenue by source, lost reasons
│   │   ├── qualification.py # explainable score (4 fit factors + engagement) and priority buckets
│   │   ├── followup.py      # touch-context rules, context inference, touch profiles, next-action recommendation
│   │   ├── campaigns.py     # campaign CRUD and per-campaign metrics
│   │   ├── knowledge.py     # watched folders + background index jobs (FolderBusyError delete guard)
│   │   ├── search.py        # FTS5 search (BM25) + optional hybrid RRF + search router
│   │   ├── cache.py         # query_cache helpers (web search cache)
│   │   └── web_search.py    # Tavily client (opt-in, Bearer auth, cached, URL-filtered)
│   └── web/
│       ├── __init__.py      # exports create_app
│       ├── app.py           # FastAPI app factory, strict CSP + Host/Origin middleware, core routes
│       ├── helpers.py       # stateless sorting, parsing, formatting, and config helpers
│       ├── routes/          # APIRouter modules (context, tasks, knowledge, scorecard, campaigns, ask)
│       ├── templates/       # Jinja2: base, brief, crm, lead, campaigns, calendar_import, drafts, tasks, knowledge, scorecard
│       └── static/          # styles.css, app.js (keeps CSP free of inline script handlers)
├── tests/                   # pytest suites (phase1 … phase9) + conftest.py
├── docs/                    # USER_GUIDE.md, DEVELOPER_GUIDE.md
├── CHANGELOG.md             # reference log of changes since v0.4.0
├── .github/workflows/ci.yml # ruff + pytest CI (Python 3.11 & 3.12)
├── memory.example.md        # template for the gitignored memory.md
├── .env.example             # template for the gitignored .env
└── pyproject.toml
```

Gitignored runtime state: `.env`, `memory.md`, `data/*.db*`, `backups/`, `briefs/`.

---

## 4. Architecture

### 4.1 Layered view

```mermaid
flowchart TB
    subgraph Interfaces
        CLI["cli.py<br/>Typer commands"]
        WEB["web/app.py<br/>FastAPI routes + Jinja2"]
        TIMER["systemd timers<br/>(brief, backup)"]
    end

    subgraph Orchestration
        BRIEF["brief.py<br/>generate_morning_brief"]
        DRAFTING["drafting.py<br/>lead drafts + posts"]
        RESEARCH["research.py<br/>account reports"]
        NOTIFY["notify.py<br/>desktop summary"]
        BACKUP["backup.py<br/>backup, restore, export"]
    end

    subgraph Tools["Tool layer (business rules)"]
        CRM["tools/crm.py"]
        DRAFTS["tools/drafts.py"]
        TASKS["tools/tasks.py"]
        LEADIO["tools/lead_io.py"]
        SCORE["tools/scorecard.py"]
        ANALYTICS["tools/analytics.py<br/>funnel"]
        QUAL["tools/qualification.py"]
        FOLLOW["tools/followup.py<br/>context rules, recommendations"]
        CAMP["tools/campaigns.py"]
        KNOW["tools/knowledge.py"]
        SEARCH["tools/search.py"]
        WEBS["tools/web_search.py + cache.py"]
    end

    subgraph Infrastructure
        DB["db.py<br/>connections, migrations,<br/>time helpers, audit"]
        MODELS["models.py<br/>Pydantic + enums"]
        CAL["calendar_ics.py"]
        IDX["indexer.py"]
        LLM["llm.py"]
        MEM["memory.py"]
    end

    subgraph External["Local / external resources"]
        SQLITE[("SQLite<br/>data/deskpilot.db")]
        ICS[/".ics files"/]
        DOCS[/"Watched folders<br/>PDF, EPUB, MD, TXT"/]
        MEMFILE[/"memory.md"/]
        OLLAMA["Local LLM server<br/>OpenAI-compatible"]
        TAVILY["Tavily API<br/>(opt-in only)"]
    end

    TIMER --> CLI
    CLI --> BRIEF
    WEB --> BRIEF
    CLI --> Tools
    WEB --> Tools
    BRIEF --> CRM & DRAFTS & TASKS & SEARCH
    CLI --> DRAFTING & NOTIFY
    WEB --> DRAFTING
    CLI --> RESEARCH & BACKUP
    WEB --> RESEARCH & BACKUP
    RESEARCH --> CRM & SEARCH & WEBS & QUAL
    RESEARCH --> LLM & MEM
    BRIEF --> QUAL & FOLLOW
    CRM --> FOLLOW
    CAMP --> QUAL & ANALYTICS
    DRAFTING --> CRM & DRAFTS & SEARCH
    DRAFTING --> LLM & MEM
    NOTIFY --> CAL & CRM
    BRIEF --> CAL & LLM & MEM
    LEADIO --> CRM
    LEADIO --> CAL
    DRAFTS --> CRM
    KNOW --> IDX
    Tools --> DB
    Tools --> MODELS
    DB --> SQLITE
    IDX --> DB
    IDX --> DOCS
    CAL --> ICS
    MEM --> MEMFILE
    LLM --> OLLAMA
    WEBS --> TAVILY
```

**Dependency rule:** arrows point downward only. `tools/*` never imports from `cli.py` or `web/`. Where two tool modules depend on each other (`drafts` → `crm._record_touch`, `db` → `crm.lead_match_keys`), the import is local to the function to avoid import cycles.

### 4.2 Runtime processes

| Process | Started by | Lifetime | What it does |
|---|---|---|---|
| Dashboard | `deskpilot serve` (uvicorn, one worker) | long-running | Serves the web UI; runs index jobs on daemon threads |
| Morning brief | `deskpilot-brief.timer` → `deskpilot brief --no-llm --save-draft`, then `deskpilot notify` | one-shot | Writes `briefs/YYYY-MM-DD.md`, queues ≤1 draft, shows a desktop notification |
| Backup | `deskpilot-backup.timer` → `deskpilot backup` | one-shot | Online SQLite backup + integrity check + rotation |
| CLI commands | the user | one-shot | Same tool layer as the dashboard |

All processes share the single SQLite file. WAL mode and a 30 s busy timeout make concurrent use by these processes safe (see [§12](#12-concurrency-model)).

---

## 5. Data model and schema

### 5.1 Entity-relationship diagram

```mermaid
erDiagram
    LEADS ||--o{ TOUCHES : "has history"
    LEADS ||--o{ DRAFTS : "target of"
    LEADS ||--o{ ACCOUNT_REPORTS : "researched in"
    CAMPAIGNS |o--o{ LEADS : "groups"
    DRAFTS |o--o{ TOUCHES : "sent as"
    WATCHED_FOLDERS ||--o{ INDEX_JOBS : "indexed by"
    DOCUMENTS ||--o{ DOC_CHUNKS : "split into"
    DOC_CHUNKS ||--|| DOC_CHUNKS_FTS : "external-content FTS5"

    LEADS {
        int id PK
        text name "NOT NULL"
        text company
        text role
        text email
        text linkedin_url
        text source
        text stage "Connected|Replied|Discovery|Proposal|Closed|Lost"
        text offer "Product|Consulting|NULL"
        real deal_value ">= 0"
        text expected_close_date "YYYY-MM-DD"
        text pain_point
        text next_action_date "YYYY-MM-DD (local)"
        text next_step "what to do next (v4)"
        text last_contact_at "ISO-8601 UTC"
        text notes
        int fit_company "0-2 or NULL (v5)"
        int fit_problem "0-2 or NULL (v5)"
        int fit_authority "0-2 or NULL (v5)"
        int fit_opportunity "0-2 or NULL (v5)"
        text lost_reason "only while Lost (v5)"
        int campaign_id FK "SET NULL (v5)"
        text email_key "dup key (v3)"
        text linkedin_key "dup key (v3)"
        text name_company_key "dup key (v3)"
        text created_at
    }
    TOUCHES {
        int id PK
        int lead_id FK "CASCADE"
        text occurred_at "ISO-8601 UTC"
        text channel "linkedin|email|call|meeting|other"
        text direction "outbound|inbound"
        text summary
        int draft_id FK "SET NULL"
        text context "asked_for_demo|deciding_later|... (v5)"
        text created_at
    }
    CAMPAIGNS {
        int id PK
        text name UK "NOCASE"
        text channel
        text offer "Product|Consulting|NULL"
        text start_date
        text end_date
        text notes
        text created_at
    }
    ACCOUNT_REPORTS {
        int id PK
        int lead_id FK "CASCADE"
        text created_at
        text model "LLM model or template"
        int used_web
        text summary
        text facts_json "text + source_ids"
        text hypotheses_json "text + basis"
        text questions_json
        text sources_json "id, kind, title, location, date"
        text angle
        text status "unreviewed|reviewed|rejected"
        text reviewed_at
    }
    DRAFTS {
        int id PK
        int lead_id FK "SET NULL"
        text draft_type "linkedin_dm|email|follow_up|linkedin_post|call_script"
        text subject
        text body
        text citations_json
        text status "Pending Approval|Approved|Sent|Rejected"
        text created_at
    }
    TASKS {
        int id PK
        text title
        text goal
        text due_date
        text priority "Low|Medium|High"
        text status "Todo|In Progress|Waiting|Done"
        text created_at
    }
    DOCUMENTS {
        int id PK
        text file_path UK
        text title
        text doc_type "book|web_pdf|note"
        text sha256_hash
        int page_count
        text indexed_at
    }
    DOC_CHUNKS {
        int id PK
        int document_id FK "CASCADE"
        int page_number
        text chunk_text
    }
    DOC_CHUNKS_FTS {
        text chunk_text "FTS5, content=doc_chunks"
    }
    WATCHED_FOLDERS {
        int id PK
        text path UK
        text label
        text added_at
        text last_indexed_at
    }
    INDEX_JOBS {
        int id PK
        int folder_id FK "CASCADE"
        text status "queued|running|done|failed"
        text started_at
        text finished_at
        text summary_json
        text error
    }
    QUERY_CACHE {
        int id PK
        text query_text UK "normalized"
        text summary
        text sources_json
        int ttl_days
        text created_at
    }
    AUDIT_LOG {
        int id PK
        text action
        text payload_json
        text created_at
    }
    SNIPPETS {
        int id PK
        text title
        text body
        text created_at
    }
    TRASH {
        int id PK
        text kind "lead|draft|task"
        text label
        text payload_json "row snapshot (+ touches, drafts, reports)"
        text deleted_at
    }
```

### 5.2 Table purposes and invariants

| Table | Purpose | Invariants enforced |
|---|---|---|
| `leads` | People and opportunities | `CHECK` on stage/offer/deal_value and fit factors (0–2); contact fields validated in Python; uniqueness by **match keys** (§7.2); `name` and `stage` cannot be cleared; `lost_reason` is cleared whenever the stage is not Lost (`_normalise_lost_reason`); `campaign_id` must exist (`_check_campaign`) |
| `touches` | Interaction history (the follow-up loop) | Not in the future (>12 h ahead rejected); inserting one updates `leads.last_contact_at` / `next_action_date` / `next_step` / stage in the same transaction |
| `campaigns` | Outreach efforts | Name unique ignoring case; end ≥ start; deleting one sets its leads' `campaign_id` to NULL |
| `account_reports` | LLM research reports | Every stored fact cites at least one known source id (enforced by `validate_report_payload` before insert); deleted with the lead, snapshotted into `trash` with it, moved by `merge_leads` |
| `drafts` | Outreach awaiting human approval | Status changes go through `ALLOWED_TRANSITIONS`; `Sent` is terminal |
| `tasks` | Founder's to-do list | Enum `CHECK`s |
| `documents`, `doc_chunks`, `doc_chunks_fts` | Knowledge base | `sha256_hash` drives incremental re-indexing; FTS rows are kept in sync manually by the indexer (external-content table) |
| `watched_folders`, `index_jobs` | Knowledge-base folders and their indexing runs | At most one queued/running job per folder |
| `query_cache` | Cached web-search results | TTL checked on read |
| `audit_log` | Append-only record of every mutation | Written in the same transaction as the change |
| `snippets` | Reusable message text | Title ≤ 200, body ≤ 4000 characters |
| `trash` | Recycle bin for deleted leads (with their touches and drafts), drafts and tasks | Snapshot written in the delete transaction; rows older than 30 days are purged on the next delete or listing; `kind` `CHECK` |

### 5.3 Pydantic models (`models.py`)

All models extend `_DeskPilotModel` (`extra="forbid"`, `str_strip_whitespace=True`). The important types:

* **Enums:** `LeadStage`, `Offer`, `TouchChannel`, `TouchDirection`, `TouchContext`, `ReportStatus`, `DraftType`, `DraftStatus`, `TaskPriority`, `TaskStatus`, `DocumentType`.
* **`Campaign`** model; `LOST_REASONS` (suggestions shown in the UI; free text is accepted); `FitScore` (int 0–2).
* **`ACTIVE_STAGES`:** Connected, Replied, Discovery, Proposal. Only these get automatic follow-up dates and count as open pipeline.
* **Annotated types** `IsoDate` / `IsoDateTime` validate strings without converting them, so values round-trip unchanged.
* **`validate_email_value` / `validate_url_value`:** shared validators. URLs must be `http(s)://`, and bare `linkedin.com/...` gets `https://` prefixed. Rows from older versions with invalid data still **load** (validators run on write paths), so old data never breaks a page.

### 5.4 Audit actions

| Area | Actions |
|---|---|
| Leads | `lead.add`, `lead.update` (changed fields only), `lead.update_stage`, `lead.delete`, `lead.import` |
| Touches | `touch.add` (with `context`) |
| Campaigns (v0.4) | `campaign.add` (with `via: import` when created by a CSV import), `campaign.update`, `campaign.delete` (detached lead count) |
| Account reports (v0.4) | `report.create` (model, used_web, fact/hypothesis counts), `report.review` (from → to), `report.delete` |
| Drafts | `draft.create`, `draft.update_status`, `draft.edit`, `draft.delete` |
| Tasks | `task.add`, `task.update`, `task.update_status`, `task.delete` |
| Leads (v0.3) | `lead.merge` (kept id, merged id, filled fields) |
| Snippets | `snippet.add`, `snippet.update`, `snippet.delete` |
| Recycle bin | `trash.restore` (kind, restored id) |
| Knowledge | `folder.add`, `folder.delete`, `index.run` |
| Web | `cache.save`, `search.web` |

The scorecard reads `lead.add` (initial stage) and `lead.update_stage` (`from_stage` → `to_stage`) to count **stage entries** in a time window. `tools/analytics.py` reads the same entries to compute the highest stage each lead **ever reached** (funnel) and the first date it moved to Closed (sales cycle); `lead.update_stage` also carries `lost_reason`. Removing or renaming these actions breaks the scorecard and the funnel.

---

## 6. Schema migrations

`db.py` holds the base schema (`SCHEMA_SQL`, version 1, fully idempotent `CREATE ... IF NOT EXISTS`) and an ordered list of migrations:

```python
MIGRATIONS = [
    (2, _migration_2),   # deal_value/expected_close_date/offer, touches, index_jobs, indexes
    (3, _migration_3),   # email_key/linkedin_key/name_company_key + backfill + indexes
    (4, _migration_4),   # leads.next_step, snippets, trash
    (5, _migration_5),   # campaigns, account_reports, leads.fit_* / lost_reason / campaign_id, touches.context
    (6, _migration_6),   # doc_embeddings (optional local vectors)
    (7, _migration_7),   # ask_conversations, ask_messages ("Ask your library")
]
SCHEMA_VERSION = MIGRATIONS[-1][0]
```

```mermaid
flowchart LR
    A["init_db()"] --> P{"existing DB with<br/>pending migrations?"}
    P -->|yes| Q["backup_before_migration()<br/>stem.pre-vX-to-vY-time.db"] --> B["executescript(SCHEMA_SQL)"]
    P -->|no| B
    B --> C{"PRAGMA user_version"}
    C -->|"< 2"| D["_migration_2"] --> E["user_version = 2; commit"]
    E --> F{"< 3?"}
    C -->|"= 2"| F
    F -->|yes| G["_migration_3"] --> H["user_version = 3; commit"]
    F -->|no| J{"< 4?"}
    H --> J
    J -->|yes| K["_migration_4"] --> L["user_version = 4; commit"]
    J -->|no| M{"< 5?"}
    L --> M
    M -->|yes| N["_migration_5"] --> O["user_version = 5; commit"] --> R{"< 7?"}
    M -->|no| R
    R -->|yes| S["_migration_6, _migration_7<br/>(same pattern)"] --> I["refresh_lead_match_keys()"]
    R -->|no| I
```

**When it runs:** `init_db()` is called by `deskpilot init`, by `deskpilot serve`, and by `create_app()`, so starting the dashboard upgrades the database.

**Safety copy first:** `apply_migrations()` checks whether the database already has a `leads` table and pending migrations. If so, `backup_before_migration()` copies it with the SQLite backup API to `<db dir>/<stem>.pre-v<from>-to-v<to>-<YYYYmmdd_HHMMSS>.db` (mode `600`), verifies `PRAGMA integrity_check` on the copy **before** any migration runs (unlinking and aborting if corrupted), and keeps the newest `PRE_MIGRATION_BACKUPS_KEPT` (3). A brand-new database gets no copy. After migrating, `init_db()` sets the database file to `600` and its folder to `700` (`secure_file`).

**Rules for adding a migration:**

1. Append `(N, _migration_N)`. Never edit a migration that has shipped.
2. Keep it **additive**: `_add_column_if_missing`, `CREATE TABLE/INDEX IF NOT EXISTS`. SQLite cannot easily drop or alter constraints; if you must, use the create-copy-rename pattern inside the migration.
3. Make it safe to re-run (a crash between the migration and the `user_version` bump must not corrupt anything).
4. Backfill derived data inside the migration.
5. Add a test that builds a database at version N-1, runs `init_db`, and checks that the data is preserved (see `test_migration_upgrades_v1_database_without_data_loss`, `test_v2_database_gets_match_keys_backfilled` and `test_v4_database_upgrades_to_v5_without_data_loss`). Assert `SCHEMA_VERSION >= N`, not `== N`, so the test survives later migrations.
6. New lead columns: add them to `_LEAD_DATA_COLUMNS` in `crm.py` (insert, update and merge all build their SQL from it), to `Lead`, `_row_to_lead`, `_EDITABLE_FIELDS` and `update_lead`'s keyword arguments.

`refresh_lead_match_keys()` also runs on **every** `init_db`. It recomputes duplicate keys that are missing or stale, so rows written by an older running process or edited by hand are still matched.

---

## 7. Core components

### 7.1 `db.py`: connections, time and audit

* `get_connection(db_path)` is a context manager that **commits on success and rolls back on any exception**. Every tool function opens its own short connection, which makes each tool call one transaction.
* Connection settings: `row_factory=sqlite3.Row`, `foreign_keys=ON`, `journal_mode=WAL`, `busy_timeout=30000`, `check_same_thread=False`.
* `resolve_db_path`: explicit argument, then `DESKPILOT_DB_PATH`, then `data/deskpilot.db`.
* Time helpers: `utc_now_iso`, `local_tz`, `today_local`, `parse_timestamp`, `to_local_date` (see [§11](#11-time-and-timezones)).
* `write_audit_log(conn, action, payload)` takes the **caller's connection**, so the audit row commits or rolls back together with the change.

### 7.2 `tools/crm.py`: leads and the follow-up loop

**The `UNSET` sentinel.** `update_lead(lead_id, **fields)` distinguishes three cases:

| Argument value | Meaning |
|---|---|
| `UNSET` (default, argument omitted) | keep the current value |
| `None` | clear the field (ignored for `name` and `stage`) |
| a value | validate and set |

The web edit route reads the raw form, because FastAPI turns blank optional fields into `None`. Fields that are present but blank become `None` (clear), and fields that are absent become `UNSET`.

**Duplicate detection.** `lead_match_keys(email, linkedin_url, name, company)` returns three normalized keys:

* `email_key`: the email, lower-cased and trimmed;
* `linkedin_key`: the URL without scheme, `www.`/`m.`/country prefix, query, fragment or trailing slash;
* `name_company_key`: `"name|company"` with lower-cased, whitespace-collapsed parts, and only when both are present.

The keys are stored in indexed columns (`_store_match_keys`) after every insert and update. `find_duplicate_lead` runs up to three indexed equality lookups, which keeps bulk imports roughly linear (3,000 rows ≈ 2 s). A match raises `DuplicateLeadError(message, existing_id)`, and the UI links to the existing lead.

**Search.** `list_leads(query=...)` uses `LIKE ... ESCAPE '\'` over name/company/email/role/pain point/notes, and the input passes through `escape_like`, so `%` and `_` match literally.

**The follow-up loop (`_record_touch`).** This is the heart of the CRM. In one transaction it:

```mermaid
flowchart TD
    A["record touch<br/>(direction, channel, occurred_at,<br/>summary, context)"] --> R{"context given?"}
    R -->|no| S["infer_context(summary)<br/>(may be None)"]
    R -->|yes| B
    S --> B{"occurred_at more than<br/>12 h in the future?"}
    B -->|yes| X["ValueError: rejected"]
    B -->|no| C["INSERT touches (with context)"]
    C --> D{"newest interaction?<br/>(occurred_at ≥ last_contact_at)"}
    D -->|no: back-dated| E["keep last_contact_at<br/>(next_action_date changes<br/>only if given explicitly)"]
    D -->|yes| F["last_contact_at = occurred_at"]
    F --> G{"explicit next_action_date given?"}
    G -->|yes| H["use it (None clears)"]
    G -->|no| I{"stage active?"}
    I -->|no| J["leave next_action_date"]
    I -->|yes| T{"context rule?"}
    T -->|yes| U["next = touch day + rule.days<br/>(None for not_interested)"]
    T -->|no| K{"direction"}
    K -->|outbound| L["next = touch day + FOLLOWUP_DAYS"]
    K -->|inbound| M["next = touch day (reply owed)"]
    H & J & L & M & E & U --> V["next_step = rule.next_step<br/>if empty or auto-set before"]
    V --> N{"inbound and stage == Connected?"}
    N -->|yes| O["stage = Replied<br/>+ audit lead.update_stage"]
    N -->|no| P["unchanged"]
    O & P --> Q["UPDATE leads; audit touch.add"]
```

Callers: `record_touch` (CLI `lead touch`, web "Log activity", "Followed up", "They replied"), and `update_draft_status(..., SENT)` in the same transaction as the status change. The context rules (`FOLLOWUP_RULES`), inference patterns and `AUTO_NEXT_STEPS` live in `tools/followup.py` (§7.14); `_record_touch` imports them locally.

**Due vs. stale** (used by the brief):

* *Due:* `next_action_date <= today_local()` (`list_due_followups`).
* *Stale:* active stage **and** no `next_action_date` **and** last contact (or creation) at least `stale_days` ago (`find_stale_leads` in `brief.py`). A lead with a scheduled follow-up is never stale, so it only ever appears once in the brief.

**Accounts.** `group_leads_by_company` builds the CRM "Accounts" view: open count, open value, won value and last contact per company.

### 7.3 `tools/drafts.py`: approval state machine

```mermaid
stateDiagram-v2
    [*] --> PendingApproval: create_draft
    PendingApproval --> Approved: approve
    PendingApproval --> Rejected: reject
    Approved --> Sent: mark sent (logs outbound touch)
    Approved --> Rejected: reject
    Approved --> PendingApproval: back to review
    Rejected --> PendingApproval: restore
    Sent --> [*]
```

* Illegal transitions raise `InvalidDraftTransitionError`. The web layer returns **409**.
* `update_draft_body` (audited as `draft.edit`) is allowed only before the draft is sent.
* `find_pending_draft(lead_id)` lets the brief skip leads that already have an unsent draft, so the daily timer never piles up duplicates.
* `default_channel_for(draft_type, email, linkedin)` picks the touch channel when a draft is marked sent and no channel was chosen.

### 7.4 `tools/lead_io.py`: lead capture and portability

* **CSV import** (`parse_leads_csv` → `import_leads`):
  * finds the header row, skipping LinkedIn's preamble lines in `Connections.csv`;
  * maps column names through `_HEADER_ALIASES` (`First Name` + `Last Name` are joined into `name`, `Position` maps to `role`, and so on);
  * reads flexible date formats (`_parse_flexible_date`) and money values with currency symbols (`₹ $ € £ INR USD`) and thousands separators removed (`_parse_money`);
  * imports each row inside a **SAVEPOINT**, so one bad row never aborts the batch. The report lists created rows, duplicates (both against existing leads and within the file) and errors. A dry run reports `would_create` and writes nothing.
* **CSV export** (`export_leads_csv`): fixed `EXPORT_COLUMNS`. Cells starting with `=`, `+`, `-`, `@`, tab or carriage return are prefixed with `'` (`_safe_cell`), which blocks spreadsheet formula injection.
* **Calendar capture** (`find_calendar_lead_candidates` → `import_calendar_leads`):
  * lists meeting attendees in a date window and skips the owner's addresses (`DESKPILOT_OWNER_EMAILS`), the owner's own non-free-mail domains, and anyone who is already a lead;
  * derives the company name from the email domain;
  * writes nothing until the user selects which candidates to import.

### 7.5 `tools/scorecard.py`: outcome metrics

`compute_scorecard(days, as_of)` covers a window of `[as_of - days + 1, as_of]` in **local dates** and returns `ScorecardSummary`:

| Metric | Source |
|---|---|
| `outreach_sent`, `outreach_target` (weekly target scaled to the window) | outbound touches; `DESKPILOT_WEEKLY_OUTREACH_TARGET` |
| `replies_received`, `reply_rate` | inbound touches; share of leads contacted in the window that replied after their first outbound touch |
| `stage_entries` (discovery calls, proposals, won, lost) | `audit_log` (`lead.add`, `lead.update_stage`) |
| `won_value`, open pipeline by stage | `leads.deal_value` |
| `by_offer` (Product vs Consulting) | `leads.offer` |
| legacy activity counts (leads added, drafts by type/status, tasks) | `created_at` columns |

`format_scorecard_markdown` renders the same data for the CLI.

### 7.6 `calendar_ics.py`: calendar

* `_load_calendar(path)` parses with `icalendar` and **caches** the parsed calendar keyed by `(resolved path, mtime_ns, size)`, guarded by a lock. Editing the file invalidates the cache.
* `_events_between` expands RRULE/RDATE/EXDATE and overridden instances via `recurring_ical_events` over a local-midnight window. It drops `STATUS:CANCELLED`, converts times to the local timezone, and handles all-day and multi-day events.
* `CalendarEvent` carries the summary, location, description, local start/end, an all-day flag and `attendees: list[CalendarAttendee]` (organizer included).
* `load_calendar_range` / `load_calendar_events` combine multiple files from `DESKPILOT_CALENDAR_ICS` (separated by `:` or `,`). Unreadable or malformed files are logged and skipped.

### 7.7 `indexer.py` + `tools/knowledge.py` + `tools/search.py`: knowledge base

* **Indexing** (`index_folders`):
  * walks `.pdf`, `.epub`, `.md` and `.txt` files (`os.walk` does not follow directory links; a *file* symlink whose resolved path is outside the watched folder is skipped with a warning, so links cannot pull outside files into the index), hashes each file with SHA-256, skips unchanged files, and re-chunks changed or new ones (`chunk_text` with size and overlap);
  * PDFs and EPUBs are read page by page through PyMuPDF; Markdown and text files are read whole;
  * commits **per file**, which keeps write locks short;
  * prunes documents whose files disappeared, but **only** for folders that are present, so an unmounted drive never wipes the index;
  * records zero-text PDFs (likely need OCR) and corrupt or encrypted files in `IndexSummary` without aborting.
* **FTS5 sync:** `doc_chunks_fts` is an *external-content* table. The indexer writes FTS rows on insert and issues the FTS `'delete'` command before removing chunks. Any new code that writes `doc_chunks` must do the same.
* **Watched folders:**
  * `add_watched_folder` refuses `/` and the home directory itself, which are too broad;
  * `start_index_job` inserts an `index_jobs` row and runs `_run_job` on a daemon thread. A process-wide `_JOB_LOCK` plus the "active job" check prevents two jobs for the same folder;
  * `_run_job` holds the global `_RUN_LOCK` while it works, so only **one** job indexes at a time across all folders; the others stay `queued` until their turn;
  * `recover_interrupted_jobs` (called by `create_app`) marks jobs left `queued`/`running` by a crash as `failed`.
* **Search** (`search_local_docs`): `sanitize_fts_query` turns arbitrary input into quoted FTS5 tokens joined with AND (`all`) or OR (`any`, with stopwords removed), so user text can never inject FTS syntax. Results are ranked by `bm25()` and snippets are cleaned for display. The default `match_mode="auto"` runs the strict `all` pass first and tops it up with `any` hits (deduplicated by chunk), so a question written as a sentence still finds passages. `search_router` tries strict local hits, then a cached web answer, then loose local hits, then reports a miss.
* **Semantic search** (`embeddings.py`, opt-in with `DESKPILOT_EMBED_ENABLED`): `deskpilot embed` calls an OpenAI-compatible `/embeddings` endpoint for chunks without a vector (resumable; `on_progress` reports progress) and stores packed float32 vectors in `doc_embeddings`. `embedding_prefixes(model)` adds the `search_document: ` / `search_query: ` task prefixes nomic models expect (override with `DESKPILOT_EMBED_DOC_PREFIX` / `_QUERY_PREFIX`). At query time, if numpy is available, all vectors for the model are loaded once into a unit-normalised matrix cached per (database, model) and refreshed when the row count or newest `created_at` changes; a matrix product plus `argpartition` returns the top hits in well under a second for hundreds of thousands of passages. Without numpy a pure-Python scan is used. `hybrid_search` fuses FTS5 and semantic rankings with RRF and falls back to FTS5 alone if the embedding server is down.

### 7.8 `tools/web_search.py` + `tools/cache.py`: opt-in web search

```mermaid
flowchart LR
    Q["search_web(query)"] --> N["normalize_query"]
    N --> C{"cache hit younger<br/>than TTL?"}
    C -->|yes| R1["return cached (cached=True)"]
    C -->|no| E{"DESKPILOT_WEB_SEARCH_ENABLED?"}
    E -->|false| X1["WebSearchError: disabled"]
    E -->|true| K{"TAVILY_API_KEY set?"}
    K -->|no| X2["WebSearchError: not configured"]
    K -->|yes| H["POST api.tavily.com/search"]
    H --> F["drop non-http(s) URLs<br/>clean snippets"]
    F --> S["save_cached_query + audit search.web"]
    S --> R2["return live results"]
```

Only the Knowledge page calls this, and only when the user ticks "include web". The brief never does.

### 7.9 `llm.py` + `memory.py`: local LLM

* `LLMClient` is a `Protocol` with a single method, `generate(system_prompt, user_prompt, temperature) -> str`. Tests inject fakes; production uses `LocalLLMClient`.
* `LocalLLMClient` reads `DESKPILOT_LLM_BASE_URL` / `_MODEL` / `_TIMEOUT` and POSTs to `{base}/chat/completions` with `urllib` (no SDK dependency).
* `strip_reasoning` removes `<think>…</think>` / `<thinking>` / `<reasoning>` blocks, a dangling leading `</think>`, and unclosed reasoning blocks. An answer that is all reasoning raises `LLMError`.
* **Prompt-injection hardening:** `fence(label, text)` wraps untrusted text in `<untrusted-data source="…">…</untrusted-data>` (neutralising any fence tags inside it), and `with_untrusted_rule(system_prompt)` appends `UNTRUSTED_DATA_RULE`, which tells the model to treat fenced text as information only. Every prompt builder (`brief.py`, `drafting.py`, `research.py`) fences lead records and notes, interaction history, calendar/CRM snapshots, KB excerpts and web results. Only `memory.md` and text typed by the founder are unfenced. New prompts **must** follow the same pattern; tests assert it.
* `load_memory()` reads `memory.md` (positioning, guardrails, tone, follow-up conventions). It is injected into both the brief and draft prompts and is never sent anywhere else.

### 7.10 `brief.py`: Morning Brief orchestration

`generate_morning_brief(as_of, stale_days, save_draft, use_llm, llm, ics_paths, memory_path, db_path)` returns a `MorningBriefResult` (markdown + the structured lists the dashboard renders):

1. Gather: memory, today's calendar events, due follow-ups, stale leads, open tasks, pending drafts.
2. RAG: use the first pain point found on a due lead, then on a stale lead, else a default outreach query (`_pick_rag_query`), then `search_local_docs(top_k=2, match_mode="any")`. The hits become citations.
3. Render the **deterministic** Markdown brief (`_render_deterministic_brief`). This is always available.
4. If `use_llm`: send memory plus the deterministic snapshot to the LLM, with an explicit date so the weekday is never guessed.
5. **Focus and recommendations:** one `touch_profiles()` scan, `qualify_leads` over active leads, then up to `FOCUS_LIMIT` (5) *Focus now* leads sorted by score then deal value (`FocusItem`), and a `Recommendation` for every due and stale lead (`recommendations`, keyed by lead id). Both are rendered in the Markdown ("## Focus Now", "  - do: …") and returned for the dashboard.
6. If `save_draft`: `_pick_draft_target` chooses the first due lead, else the first stale lead, skipping leads that already have a pending draft. Then `_build_draft` (LLM or template, including the last 5 touches as history) and `create_draft`. If nothing qualifies, `draft_skipped_reason` explains why.

6. **Meeting prep** (`build_meeting_prep`): attendee emails of today's events are matched to leads through the indexed `email_key` (`find_leads_by_emails`); each match carries the lead and its last 3 touches. It is rendered as a section in the Markdown and as cards on the dashboard.

### 7.11 `drafting.py`: on-demand drafts

* `generate_lead_draft(lead_id, draft_type, instructions, snippet_id, use_llm, llm, memory_path, db_path)` accepts `linkedin_dm`, `email`, `follow_up` or `call_script` (`LEAD_DRAFT_TYPES`). The prompt contains memory rules, the lead line (stage, pain point, **next step**), role and notes, the last 5 touches, up to 2 knowledge-base excerpts for the pain point, the optional snippet ("must include") and the founder's instructions, plus per-type guidance (`_TYPE_GUIDANCE`).
* `generate_post_draft(topic, instructions, ...)` grounds a LinkedIn post in up to 3 excerpts for the topic; its system prompt tells the model to respect memory guardrails.
* **Fallback:** with `use_llm=False`, or when the LLM raises `LLMError`, a per-type template is used and `DraftResult.warning` explains why. Drafting therefore always produces something reviewable.
* Both create a `Pending Approval` draft through `create_draft`. Nothing is sent.

### 7.12 Recycle bin, snippets, merge and attention counts

* **`tools/trash.py`:** `delete_lead`, `delete_draft` and `delete_task` call `snapshot_to_trash(conn, kind, label, payload)` inside their own transaction. Lead payloads hold the lead row plus its touches and drafts. `restore_from_trash` re-inserts rows, keeping original ids when free, re-links restored drafts and touches, refreshes duplicate keys, and refuses (`DuplicateLeadError`) if a matching lead now exists. Deleting a draft first clears `touches.draft_id` references.
* **`tools/snippets.py`:** CRUD with audit. Snippets can be passed to `generate_lead_draft(snippet_id=...)`.
* **`crm.merge_leads(keep_id, merge_id)`:** in one transaction it snapshots the merged lead to the trash, moves touches and drafts, fills empty fields (`_MERGE_FILL_FIELDS`), appends notes, takes the later `last_contact_at`, the earlier `next_action_date`, the more advanced stage (`_STAGE_RANK`; Lost never wins), the earlier `created_at`, refreshes keys and audits `lead.merge` (plus `lead.update_stage` when the stage changes). `find_similar_leads` suggests candidates: same name, same first name at the same company, or same email user name.
* **`tools/attention.py`:** `attention_counts(as_of)` runs four `COUNT(*)` queries (due follow-ups, pending drafts, approved-but-unsent drafts, overdue tasks). `render()` adds it to every page as `nav` (failures are swallowed so a badge can never break a page), and `notify.py` uses it for the desktop summary.
* **`tools/scorecard.compute_weekly_trend(weeks, as_of)`:** calls `compute_scorecard(7, as_of=week_end)` for each week, oldest first, returning `WeekPoint`s. It is cheap at founder scale; pre-aggregate if data grows large.

### 7.13 `notify.py`: desktop notification

`build_notification(as_of, ics_paths, db_path)` returns a title and a body such as "2 follow-ups due · 1 draft to review · 1 meeting (1 with leads)", plus the dashboard URL (`DESKPILOT_DASHBOARD_URL`). `send_desktop_notification` uses `notify-send` on Linux or `osascript` on macOS with a 10-second timeout, and returns `False` instead of raising when neither exists. The `notify` command prints the text in that case. Under systemd the user manager must have `DISPLAY` / `DBUS_SESSION_BUS_ADDRESS` (true on a normal desktop login).

---

### 7.14 `tools/followup.py`: context rules, profiles and recommendations

* **`FOLLOWUP_RULES`** maps each `TouchContext` to a `FollowupRule(label, days, next_step)`. Contexts where the founder owes the next move (asked for a demo / info, showed interest) are due the same day; contexts where the ball is in the lead's court are scheduled later (deciding later 28 d, not now 60 d); `not_interested` has `days=None`, which clears the follow-up. `CONTEXT_CHOICES` feeds the select boxes; `AUTO_NEXT_STEPS` lets `_record_touch` recognise a next step it wrote itself.
* **`infer_context(direction, summary, channel)`** tries ordered, conservative regexes (`_INBOUND_PATTERNS`, `_OUTBOUND_PATTERNS`; first match wins, "not interested" is checked before "interested"). A meeting/call outbound touch with a summary defaults to `meeting_held`. No match returns `None`, and the default rules apply. To add a phrase, extend a pattern and add a parametrised case to `test_infer_context`.
* **`touch_profiles()`** makes one ordered pass over all touches and returns a `TouchProfile` per lead (counts, meetings, last direction/time/context, last inbound time, `unanswered_outbound` since the last reply). Qualification, recommendations, campaign metrics and the brief all share it, so each page costs one touches scan.
* **`recommend_next_action(lead, profile, as_of)`** is a pure function returning `Recommendation(action, reason, due, urgent)`. Rule order: closed/lost → no touches → they wrote last → `MAX_UNANSWERED` (3) unanswered → last context's rule → proposal stale ≥ 7 d → overdue → due today → scheduled → nothing scheduled. The lead's own `next_step` is preferred as the action wherever it makes sense.

### 7.15 `tools/qualification.py`: explainable score and buckets

* `FACTORS` lists the four stored factors with their labels and the question to ask when unknown. `engagement_factor(profile, as_of)` computes the fifth (2 = 2+ replies, a call/meeting, or a reply within `RECENT_REPLY_DAYS` = 14; 1 = one older reply; 0 otherwise) with a human-readable detail.
* `qualify(lead, profile, as_of)` returns `Qualification(score, bucket, factors, reasons, unknown, questions)`. `score = Σ factor values × 10` (unknown = 0). Bucket order: not active → *Closed*; company or problem fit = 0 → *Deprioritise*; score < `DEPRIORITISE_SCORE` (30) with ≥ 4 factors known → *Deprioritise*; you messaged last and nothing is due → *Awaiting reply*; score ≥ `FOCUS_SCORE` (60), or ≥ 40 with engagement 2 or a follow-up due → *Focus now*; else *Nurture*. The first reason always explains the bucket.
* `qualify_leads(leads, as_of, profiles)` qualifies many leads with one profile scan. The score is computed on read, never stored, so changing the formula needs no migration.

### 7.16 `tools/analytics.py`: funnel and outcomes

* `highest_stage_reached()` combines each lead's current stage with every `lead.add` / `lead.update_stage` audit payload and returns the highest funnel rank (Connected 0 … Closed 4; Lost is not a rank). Leads that skipped a stage count as having passed it, so "reached" is cumulative.
* `compute_funnel()` returns `FunnelReport`: per-stage reached counts and `Rate(numerator, denominator)` conversions to the next stage; win rate over **won + lost only**; average won deal over won deals that have a value; average cycle from `created_at` (local date) to the first `to_stage = Closed` audit date; `SourceRow`s grouped case-insensitively by source; lost reasons with a separate "no reason" count. `Rate.describe()` renders "50% (1 of 2)" or "n/a (0 so far)" so the UI never shows a bare percentage. `format_funnel_markdown` is used by `deskpilot scorecard --funnel`.

### 7.17 `tools/campaigns.py`: campaigns

* CRUD with audit; names unique `COLLATE NOCASE`; `_clean` validates dates. `get_or_create_campaign_id(conn, name)` runs inside the CSV import transaction (per-row savepoint), so a failed row never leaves an orphan campaign and a dry run creates nothing.
* `delete_campaign` detaches leads explicitly (as well as the `ON DELETE SET NULL` foreign key) and reports how many.
* `campaign_metrics()` builds one `CampaignMetrics` per campaign plus an unassigned row: leads, contacted (≥ 1 outbound touch), replied (contacted and ≥ 1 inbound), qualified (reached Discovery or bucket *Focus now*), opportunities (reached Proposal), won/lost, won value, open pipeline. `reply_rate` and `win_rate` are `None` when their denominator is 0.

### 7.18 `research.py`: account intelligence reports

* `_gather_sources(lead, use_web)` builds a numbered source list: `CRM` (lead record; history is appended in the prompt), `K1…K5` from `search_local_docs(company + pain point, match_mode="any")`, and — only when `use_web` is true, web search is enabled and the lead has a company — `W1…W5` from `search_web(f"{company} company")`. **Only the company name leaves the machine**; `test_web_research_sends_only_the_company_name` guards this.
* The prompt fences every source body as untrusted data and asks for a JSON object (`summary`, `facts[{text, source_ids}]`, `hypotheses[{text, basis}]`, `questions`, `angle`). `_extract_json` tolerates code fences and surrounding prose.
* `validate_report_payload(data, source_ids)` is the safety net: facts whose `source_ids` contain no known id (or that are bare strings) are **moved to hypotheses** with the basis "Stated as a fact but not supported by a cited source"; blank items are dropped; lists are capped at `MAX_ITEMS`.
* On `LLMError`, unreadable JSON, or `use_llm=False`, `_template_payload` builds a report from CRM fields (cited `CRM`) and the qualification's open questions, and a warning says why.
* Reports are inserted as `unreviewed` with `model` (the client's `model` attribute, or `template`), `used_web`, and the full source list (id, kind, title, location, date, excerpt). `set_report_status` / `delete_account_report` audit their changes. `list_account_reports` returns newest first.

### 7.19 `ask.py`: "Ask your library"

* `retrieve_sources(question, history)`: hybrid search when embeddings are enabled (FTS5 `auto` otherwise), asking for `top_k × 3` candidates; reads the **full** chunk text; drops near-duplicates by a text fingerprint; keeps at most `MAX_PER_DOCUMENT` (3) passages per document and `top_k` (10) overall. A short follow-up (< 8 words) is searched together with the previous question.
* `excerpt_budget(count)` sizes each passage so prompt plus answer fit `DESKPILOT_LLM_CONTEXT` (default 8192 tokens, ~3.2 characters per token, 2,600 tokens reserved), capped at `EXCERPT_CHARS`.
* Optional `web_sources` (Tavily through `search_web`, cached) adds `W1…` sources; only the question text is sent.
* The system prompt (with `with_untrusted_rule`) requires `[n]` citations for every claim, forbids inventing sources, and asks the model to say when the library does not cover something. With `allow_general=True` the model may add training knowledge only under the heading `GENERAL_HEADING`; otherwise it must not. Passages are fenced with `fence()`; the last `HISTORY_TURNS` (3) exchanges are included.
* `clean_citations` removes references to sources that were not supplied. `_grounding` labels the answer `library`, `partial`, `general`, `none` or `error`.
* No sources and general knowledge off → a fixed "not covered" answer **without** calling the model. On `LLMError` the retrieved passages are still stored and shown with grounding `error`.
* Both messages are stored in `ask_messages` (sources as JSON, grounding, model) and audited as `ask.answer`; `delete_conversation` audits `ask.delete`. The client uses `DESKPILOT_ASK_TIMEOUT` (default 600 s) because large local models are slow.
* Web: `routes/ask.py` (`GET /ask?c=`, async `POST /ask` running `ask()` in a threadpool, `POST /ask/{id}/delete`). `helpers.ask_answer_html` escapes the model output **first**, then renders a safe Markdown subset (paragraphs, lists, headings, bold, code, tables, rules) and turns valid `[n]` into links to the source list. CLI: `deskpilot ask` (one-shot or interactive, `-c` to continue).

## 8. Key data flows (sequence diagrams)

### 8.1 Daily morning brief (timer)

```mermaid
sequenceDiagram
    autonumber
    participant T as systemd timer (07:30)
    participant CLI as deskpilot brief --no-llm --save-draft
    participant B as brief.py
    participant CAL as calendar_ics
    participant CRM as tools/crm
    participant S as tools/search
    participant D as tools/drafts
    participant DB as SQLite

    T->>CLI: start one-shot service
    CLI->>B: generate_morning_brief(save_draft=True, use_llm=False)
    B->>CAL: load_calendar_events(today_local)
    CAL-->>B: events (cached parse, local times)
    B->>CRM: list_due_followups / list_leads (stale)
    CRM->>DB: SELECT leads
    B->>S: search_local_docs(pain-point query)
    S->>DB: FTS5 MATCH + bm25
    B->>B: render deterministic markdown
    B->>D: find_pending_draft(lead) for each candidate
    alt eligible lead found
        B->>D: create_draft(template + touch history)
        D->>DB: INSERT drafts + audit draft.create
    else none eligible
        B-->>CLI: draft_skipped_reason
    end
    CLI-->>T: markdown → briefs/YYYY-MM-DD.md
```

### 8.2 Approve and send a draft (closing the loop)

```mermaid
sequenceDiagram
    autonumber
    actor U as User (browser)
    participant MW as Middleware (Host + Origin guards)
    participant R as POST /drafts/{id}/send
    participant D as drafts.update_draft_status
    participant C as crm._record_touch
    participant DB as SQLite (one transaction)

    U->>MW: POST /drafts/7/send (channel=email)
    MW->>MW: Host allowed? same-origin?
    MW->>R: pass
    R->>D: update_draft_status(7, SENT, channel)
    D->>DB: SELECT draft + check ALLOWED_TRANSITIONS
    D->>DB: UPDATE drafts.status + audit draft.update_status
    D->>C: _record_touch(outbound, email, draft_id=7)
    C->>DB: INSERT touches
    C->>DB: UPDATE leads (last_contact_at, next_action_date = +4d)
    C->>DB: audit touch.add
    DB-->>D: COMMIT (all or nothing)
    R-->>U: 303 → /drafts?m=<flash token>
    U->>R: GET /drafts?m=…
    R-->>U: page with "Marked sent" banner (token consumed)
```

### 8.3 Lead replies ("They replied")

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as POST /crm/{id}/touch
    participant C as crm.record_touch
    participant DB as SQLite

    U->>W: direction=inbound, channel=linkedin, next_url=/
    W->>C: record_touch(inbound)
    C->>DB: INSERT touches
    C->>DB: next_action_date = today (reply owed)
    alt stage == Connected
        C->>DB: stage = Replied + audit lead.update_stage
    end
    C->>DB: audit touch.add + COMMIT
    W-->>U: 303 → / (brief shows it under Due)
```

### 8.4 CSV import

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as POST /crm/import (async)
    participant TP as threadpool
    participant IO as lead_io
    participant CRM as crm
    participant DB as SQLite

    U->>W: upload file (≤5 MB), dry_run on/off
    W->>W: size check, decode utf-8-sig
    W->>TP: run_in_threadpool(import_leads_csv)
    TP->>IO: parse_leads_csv → detect LinkedIn vs generic
    loop each row
        IO->>DB: SAVEPOINT import_row
        IO->>CRM: _insert_lead → find_duplicate_lead (indexed keys)
        alt ok
            CRM->>DB: INSERT lead + match keys + audit lead.add
            IO->>DB: RELEASE SAVEPOINT
        else duplicate / invalid
            IO->>DB: ROLLBACK TO SAVEPOINT
        end
    end
    IO->>DB: audit lead.import + COMMIT
    W-->>U: CRM page with import report
```

### 8.5 Background knowledge-base indexing

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as POST /knowledge/{id}/index
    participant K as knowledge.start_index_job
    participant Th as daemon thread
    participant I as indexer.index_folders
    participant DB as SQLite

    U->>W: Index now
    W->>K: start_index_job(folder)
    K->>DB: active job for folder? (under _JOB_LOCK)
    alt already running
        K-->>W: existing job
    else
        K->>DB: INSERT index_jobs(queued)
        K->>Th: start _run_job
        K-->>W: job (queued)
    end
    W-->>U: 303 → /knowledge (auto-refresh while jobs active)
    Th->>DB: status = running
    loop each file
        Th->>I: hash → skip / extract → chunk → FTS
        I->>DB: commit per file
    end
    Th->>DB: status = done/failed, summary_json
```

### 8.6 Draft a message for one lead

```mermaid
sequenceDiagram
    autonumber
    actor U as User (lead page)
    participant W as POST /crm/{id}/draft
    participant G as drafting.generate_lead_draft
    participant DB as SQLite
    participant S as tools/search
    participant L as Local LLM

    U->>W: type=email, snippet, instructions, use_llm
    W->>G: generate_lead_draft(...)
    G->>DB: lead + last 5 touches + snippet
    G->>S: excerpts for the pain point
    alt use_llm
        G->>L: memory + lead + history + excerpts + snippet + instructions
        alt LLM ok
            L-->>G: message text
        else LLMError
            G->>G: template + warning
        end
    else offline
        G->>G: template + grounding note
    end
    G->>DB: create_draft (Pending Approval) + audit draft.create
    W-->>U: 303 → /drafts (notice, plus warning if the template was used)
```

### 8.7 Delete and restore (recycle bin)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant D as crm.delete_lead
    participant T as trash
    participant R as trash.restore_from_trash
    participant DB as SQLite

    U->>D: Delete lead 7
    D->>DB: SELECT lead, touches, drafts
    D->>T: snapshot_to_trash (same transaction, purge > 30 days)
    D->>DB: DELETE touches, drafts, lead + audit lead.delete
    U->>R: Restore (within 30 days)
    R->>DB: duplicate check on email / LinkedIn / name+company
    alt duplicate exists
        R-->>U: refused (DuplicateLeadError)
    else
        R->>DB: re-insert lead (original id), drafts, touches + match keys
        R->>DB: delete trash row + audit trash.restore
        R-->>U: 303 → /crm/7
    end
```

### 8.8 Account research report

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as POST /crm/{id}/research
    participant R as research.generate_account_report
    participant S as search_local_docs
    participant T as search_web (opt-in)
    participant L as Local LLM
    participant DB as SQLite

    U->>W: Research Account (web ticked or not)
    W->>R: lead_id, use_web, use_llm
    R->>DB: lead record + last 8 touches
    R->>S: company + pain point → K1..K5
    opt use_web and enabled and company set
        R->>T: "company name" only → W1..W5 (cached 24 h)
    end
    R->>L: fenced sources + JSON instructions
    alt valid JSON
        L-->>R: summary, facts, hypotheses, questions, angle
        R->>R: validate_report_payload: uncited facts → hypotheses
    else LLM error or unreadable answer
        R->>R: template report from CRM + open questions, warning
    end
    R->>DB: INSERT account_reports (unreviewed) + audit report.create
    W-->>U: 303 → /crm/{id}#research
    U->>DB: Mark reviewed / Reject (audit report.review)
```

### 8.9 Logging a reply with context

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as POST /crm/{id}/touch
    participant C as crm._record_touch
    participant F as followup rules
    participant DB as SQLite

    U->>W: inbound, summary "decide after Q1 budget", context Detect
    W->>C: record_touch(context=None, infer=True)
    C->>F: infer_context → deciding_later
    C->>DB: INSERT touch (context = deciding_later)
    C->>F: scheduled_followup → touch day + 28
    C->>DB: UPDATE lead: last contact, next action, next step, stage + audit
    W-->>U: 303 with "Context: deciding later. Next follow-up: …"
    Note over U,DB: Brief, CRM and lead page now show the recommendation from recommend_next_action
```

### 8.10a Ask your library

```mermaid
sequenceDiagram
    actor U as You
    participant R as routes/ask.py
    participant A as ask.py
    participant S as search (FTS5 + embeddings)
    participant L as Local LLM
    participant D as SQLite
    U->>R: POST /ask (question, allow_general, include_web)
    R->>A: ask() in threadpool
    A->>S: hybrid search (top_k × 3)
    S-->>A: ranked passages
    A->>D: full chunk text, dedupe, ≤3 per document
    A->>L: system rules + fenced passages + history + question
    L-->>A: answer with [n] citations
    A->>A: clean_citations, grounding label
    A->>D: store user + assistant messages, audit ask.answer
    R-->>U: 303 → /ask?c=ID#m{message}
```

### 8.10 Request lifecycle (any POST)

```mermaid
flowchart LR
    A[Browser] --> B["TrustedHostMiddleware<br/>bad Host → 400"]
    B --> C["same_origin_guard<br/>cross-site → 403"]
    C --> D["Route handler<br/>parse form"]
    D --> E["Tool call<br/>(one transaction)"]
    E -->|ok| F["303 redirect + flash token"]
    E -->|ValidationError / ValueError| G["re-render page<br/>400 + friendly_error"]
    E -->|LookupError| H[404]
    E -->|InvalidDraftTransitionError| I[409]
    F --> J["GET target → render<br/>pop flash → banner"]
    C --> K["Security headers added<br/>X-Frame-Options, CSP frame-ancestors,<br/>nosniff, Referrer-Policy same-origin"]
```

---

## 9. Web layer internals

### 9.1 App factory

`create_app(db_path, ics_paths, memory_path, llm, as_of, allowed_hosts, background_jobs)`:

1. `load_dotenv(override=False)`: real environment variables win over `.env`.
2. `init_db`, then `recover_interrupted_jobs`.
3. Build the FastAPI app with OpenAPI/docs **disabled** (it is not a public API).
4. Store configuration on `app.state`. Tests inject a fake `llm`, a fixed `as_of`, temporary `db_path`/`ics_paths`, and `background_jobs=False`.
5. Register middleware, static files, the Jinja environment (filters `event_time`, `ts`, `money`; globals `TouchChannel`, `TouchDirection`), then the routes.

### 9.2 Route map

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Morning brief dashboard (Followed up / They replied / Snooze 3d) |
| POST | `/brief/llm` | Generate the LLM brief (kept in `app.state.llm_brief`) |
| POST | `/brief/draft` | Queue one follow-up draft (LLM optional) |
| GET | `/crm` | Lead list (search, stage, offer, `bucket`, `campaign` (id or `none`), Accounts view, `sort` incl. `score` / `dir`, 100 per page) |
| GET | `/export.json` | Full JSON export of every business table |
| POST | `/crm/leads` | Add a lead (form repopulated on error, duplicate link) |
| GET | `/crm/export.csv` | Formula-safe CSV export |
| POST | `/crm/import` | CSV upload (≤5 MB, dry run by default) |
| GET/POST | `/crm/import/calendar` | List and import meeting attendees as leads |
| POST | `/crm/leads/{id}/stage` | Inline stage change; moving to Lost without `lost_reason` redirects to `/crm/{id}?lost=1` |
| GET | `/crm/{id}` | Lead detail with touches, drafts and full edit form |
| POST | `/crm/{id}/edit` | Full or partial edit incl. `campaign_id` and `lost_reason` (also used by Snooze, `next_url` `/crm…` or `/`) |
| POST | `/crm/{id}/touch` | Log activity (`context` optional; detected from the summary when blank) |
| POST | `/crm/{id}/qualify` | Save the four fit factors (blank = unknown; 400 on other values) |
| POST | `/crm/{id}/research` | Build an account report (`use_web`, `use_llm`) |
| POST | `/reports/{id}/status` · `/reports/{id}/delete` | Review or delete an account report |
| GET/POST | `/campaigns` | Campaign results table and create form |
| POST | `/campaigns/{id}/edit` · `/campaigns/{id}/delete` | Edit or delete a campaign (leads are kept) |
| POST | `/crm/{id}/delete` | Delete a lead (and its drafts and touches; restorable) |
| POST | `/crm/{id}/draft` | Draft a message for this lead (type, snippet, instructions, LLM on/off) |
| POST | `/crm/{id}/merge` | Merge another lead (`other_id`) into this one |
| POST | `/drafts/post` | Draft a LinkedIn post from a topic |
| POST | `/snippets` · `/snippets/{id}/edit` · `/snippets/{id}/delete` | Snippet library |
| POST | `/trash/{id}/restore` | Restore a deleted lead, draft or task (`next_url` allow-listed to `/crm`, `/drafts`, `/tasks`) |
| GET | `/drafts` | Approval queue |
| POST | `/drafts/{id}/approve` · `reject` · `restore` · `send` · `edit` · `delete` | Lifecycle actions (409 on an illegal transition) |
| GET/POST | `/tasks` | List / add tasks |
| POST | `/tasks/{id}/done` · `status` · `edit` · `delete` | Task actions |
| GET | `/knowledge` | Folders, jobs, local and optional web search |
| POST | `/knowledge/add` · `/knowledge/{id}/index` · `/knowledge/{id}/delete` | Folder management |
| GET | `/scorecard` | Outcome scorecard (`?days=`), weekly trend, all-time funnel, revenue by source, lost reasons |
| GET | `/ask` | Ask your library (`?c=` opens a saved conversation; 404 if unknown) |
| POST | `/ask` · `/ask/{id}/delete` | Ask a question (new or continued conversation) · delete a conversation |

### 9.3 Conventions

* **Post/Redirect/Get.** Every successful POST returns `303` to a GET page, so refreshing never repeats an action.
* **Flash messages.** `redirect(url, ok=..., error=..., warn=...)` stores the text server-side under a random token (`secrets.token_urlsafe`) in a bounded `OrderedDict` (at most 50 entries, guarded by a lock). Only the token travels in the URL (`?m=` / `?w=`), and it is consumed on first render. Messages therefore cannot be forged through the URL and do not reappear on refresh.
* **Validation errors re-render** the page with status **400** and a `friendly_error()` message that maps Pydantic field paths to human labels. The Add Lead form gets the submitted values back as `form`.
* **Redirect targets** (`next_url`) are allow-listed (`/crm…` or `/`) to prevent open redirects. `redirect()` appends its flash token correctly to URLs that already carry a query string or a `#fragment` (e.g. `/crm/7?lost=1`, `/crm/7#research`).
* **Async routes** (file upload, calendar import, edit) run blocking tool calls through `run_in_threadpool`, so the event loop is never blocked. Plain `def` routes already run in FastAPI's threadpool.
* **Templates** extend `base.html` (nav, notice/error/warning banners, `head_extra` block). Jinja autoescaping is on. Never use `|safe` on user or LLM data. Links built from stored URLs are only rendered for `http(s)` values.
* **No JavaScript dependencies.** Interactivity is plain forms, `<details>` for inline editors, `onchange="this.form.submit()"` with a `<noscript>` fallback, and a meta refresh while index jobs run.

---

## 10. Security model

DeskPilot assumes a **single trusted user on localhost**. The threats it defends against are other websites open in the same browser, and untrusted content (documents, calendar invites, LLM output, web results, CSV files).

| Threat | Defence | Where |
|---|---|---|
| DNS rebinding (a malicious site reads `127.0.0.1:8765`) | `TrustedHostMiddleware` with a localhost allow-list (`DESKPILOT_ALLOWED_HOSTS`) → 400 | `web/app.py` |
| CSRF (a malicious site POSTs to the dashboard) | Rejects POST/PUT/PATCH/DELETE when `Sec-Fetch-Site` is cross-site or `Origin` ≠ `Host` → 403 | `same_origin_guard` |
| Clickjacking | `X-Frame-Options: DENY`, `CSP frame-ancestors 'none'` | middleware |
| XSS through data | Jinja autoescape; URL validators reject `javascript:`/`data:`; templates only link `http(s)` URLs; web results filtered | `models.py`, templates, `web_search.py` |
| SQL injection | Parameterized queries everywhere; the only dynamic identifiers are fixed internal column names | tools |
| FTS query injection | `sanitize_fts_query` quotes every token | `search.py` |
| LIKE wildcard abuse | `escape_like` + `ESCAPE '\'` | `crm.py` |
| CSV formula injection | `_safe_cell` prefixes `'` | `lead_io.py` |
| Oversized uploads | 5 MB limit on CSV import | `/crm/import` |
| Indexing the whole disk | `/` and `$HOME` refused as watched folders | `knowledge.py` |
| Network exposure | Binds to `127.0.0.1` by default; `serve` warns on `0.0.0.0` | `cli.py` |
| Secrets in git | `.env`, `memory.md`, DB, backups and briefs are gitignored | `.gitignore` |
| LLM hallucination becoming action | LLM output is only ever a *draft*; nothing auto-sends | design |
| Prompt injection via notes, PDFs, calendar text or web results | Untrusted text fenced as `<untrusted-data>`; system prompt rule; drafts always need approval | `llm.fence`, prompt builders |
| Lead data leaking through web research | Account research sends only `"<company> company"` to Tavily, never names, emails, notes or history; web is opt-in per report | `research._gather_sources` |
| Model inventing facts in account reports | Facts must cite a source id that exists; uncited facts are demoted to hypotheses; reports start `unreviewed` | `research.validate_report_payload` |
| Symlink escape from a watched folder | Resolved path must stay under the folder | `indexer._iter_indexable_files` |
| Other local users reading data | DB, folder, backups and exports are `600`/`700`; timers run with `UMask=0077` | `db.secure_file`, `backup.py` |
| Losing data in an upgrade | Automatic pre-migration copy; restore command with safety copy | `db.backup_before_migration`, `backup.restore_backup` |

There is **no authentication**. Do not expose the dashboard beyond localhost without putting an authenticating reverse proxy in front of it and setting `DESKPILOT_ALLOWED_HOSTS`.

---

## 11. Time and timezones

* **Storage:** instants (`last_contact_at`, `occurred_at`, `created_at`, audit times) are ISO-8601 **UTC** strings. Calendar-style dates (`next_action_date`, `expected_close_date`, `due_date`) are plain **local** `YYYY-MM-DD`.
* **"Today":** `today_local()` uses `DESKPILOT_TIMEZONE` (an IANA name such as `Asia/Kolkata`), falling back to the system zone. This drives due follow-ups, staleness, scorecard windows and the calendar day.
* **Conversion:** `parse_timestamp` accepts `Z`, offsets, naive values (treated as UTC) and date-only values. `to_local_date` converts an instant to the user's local date. Always compare **local dates** to local dates.
* **Display:** the `ts` filter renders local `YYYY-MM-DD HH:MM`. Calendar times are shown in local time without a zone suffix.
* **Tests** pin `DESKPILOT_TIMEZONE=UTC` (see `conftest.py`) so results are deterministic. Tests that check timezone behaviour override it explicitly.

---

## 12. Concurrency model

* **Processes:** the dashboard, the timer jobs and ad-hoc CLI commands may all touch the database at the same time. SQLite **WAL** lets readers proceed during a write, and `busy_timeout=30s` makes writers wait instead of failing with `database is locked`.
* **Transactions are short:** one tool call is one connection and one transaction. The indexer commits per file. Bulk import uses one transaction with per-row savepoints, which is fast and still isolates failures.
* **Threads inside the dashboard:** uvicorn runs one process. Sync routes run in the threadpool, and index jobs run on daemon threads. Shared in-memory state is limited to: the flash store (locked), the calendar cache (locked), `_JOB_LOCK` for job creation, and `app.state.llm_brief` (last writer wins, which is harmless).
* **Indexing is serialised:** `_RUN_LOCK` serialises background index jobs inside the dashboard process, and `_cross_process_index_lock()` (`fcntl.flock` on an owner-only `.<db_stem>.index.lock` file in `indexer.py`) serialises indexing across separate OS processes such as CLI `deskpilot index` alongside the dashboard.
* **Crash safety:** an interrupted index job is marked failed at the next start. `deskpilot backup` uses SQLite's online backup API, which is consistent while the app runs.
* **Scaling note:** run the dashboard with a **single uvicorn worker**. Flash tokens and the LLM brief live in process memory, so several workers would not share them.

---

## 13. Configuration reference

Configuration comes from the environment, loaded from `.env` by `python-dotenv` without overriding variables already set. See `.env.example`.

| Variable | Default | Used by |
|---|---|---|
| `DESKPILOT_DB_PATH` | `data/deskpilot.db` | `db.resolve_db_path` |
| `DESKPILOT_BACKUP_DIR` | `backups` | `backup.backup_dir` (backup command, footer status, notification) |
| `DESKPILOT_MEMORY_PATH` | `memory.md` | `memory.load_memory` |
| `DESKPILOT_LLM_BASE_URL` | `http://localhost:11434/v1` | `LocalLLMClient` |
| `DESKPILOT_LLM_MODEL` | `llama3.1:8b` | `LocalLLMClient` |
| `DESKPILOT_LLM_TIMEOUT` | `60` (seconds) | `LocalLLMClient` |
| `DESKPILOT_CALENDAR_ICS` | (none) | `calendar_ics` (`:` or `,` separated) |
| `DESKPILOT_TIMEZONE` | system zone | `db.local_tz` |
| `DESKPILOT_OWNER_EMAILS` | (none) | calendar lead capture exclusions |
| `DESKPILOT_FOLLOWUP_DAYS` | `4` | outbound touch → next follow-up |
| `DESKPILOT_WEEKLY_OUTREACH_TARGET` | `10` | scorecard target |
| `DESKPILOT_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Host allow-list |
| `DESKPILOT_BACKGROUND_INDEXING` | `true` | index jobs on threads vs inline |
| `DESKPILOT_WEB_SEARCH_ENABLED` | `true` | master switch for live web search |
| `DESKPILOT_DASHBOARD_URL` | `http://127.0.0.1:8765/` | link shown in the desktop notification |
| `DESKPILOT_EMBED_ENABLED` | `false` | semantic search on/off |
| `DESKPILOT_EMBED_BASE_URL` | `http://127.0.0.1:11434/v1` | embeddings endpoint |
| `DESKPILOT_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `DESKPILOT_EMBED_TIMEOUT` | `60` (seconds) | per embedding request |
| `DESKPILOT_EMBED_DOC_PREFIX` / `_QUERY_PREFIX` | nomic: `search_document: ` / `search_query: ` | task prefixes |
| `DESKPILOT_LLM_CONTEXT` | `8192` (tokens) | Ask passage sizing |
| `DESKPILOT_ASK_TIMEOUT` | `600` (seconds) | Ask LLM client timeout |
| `TAVILY_API_KEY` | (none) | web search |

`create_app()` reads `.env` once at startup. Changing `.env` requires restarting the dashboard. CLI commands read it on every run.

---

## 14. Testing

### 14.1 Running

```bash
.venv/bin/python -m pytest -q            # full suite (167 tests, ~30–40 s)
.venv/bin/python -m pytest -q tests/test_phase5.py -k touch
.venv/bin/ruff check src tests           # lint (pyflakes + syntax)
```

### 14.2 Suite layout

| File | Focus |
|---|---|
| `test_phase1.py` | Schema and pragmas, foreign keys, model validation, CRUD + audit log, query cache TTL, memory loader, CLI end-to-end |
| `test_phase2.py` | Chunking, incremental indexing, zero-text/corrupt/encrypted PDFs, EPUB, unmounted folders, FTS ranking and safe queries, search router |
| `test_phase3.py` | LLM client (mocked HTTP), stale leads, deterministic and LLM briefs with RAG citations, CLI brief and draft approval |
| `test_phase3_5.py` | Exact weekday in briefs, 7-day scorecard, ICS parsing and missing files |
| `test_phase4.py` | Dashboard routes, mutations and audit, deletes and 404s, draft history, lead edit route, knowledge tab, Tavily cache, CLI `serve` defaults |
| `test_phase5.py` | Migrations, follow-up loop, draft transitions, security guards, duplicates, import/export, calendar capture, scorecard outcomes, background jobs, pagination, snooze, task edit, caches, performance |
| `test_phase7.py` | Owner-only permissions, pre-migration backup, symlink containment, backup status (footer, notification, CLI), backup → restore round trip, bad backup files, JSON export, one index job at a time, prompt fencing, recycle-bin wording |
| `test_phase8.py` | Follow-up context inference and rules, recommendations, qualification score and buckets, funnel/win rate/lost reasons, campaigns (CRUD, metrics, CSV import), account research (citation validation, template fallback, web sends only the company name), lost-reason prompt, migration 5, merge/trash of new data |
| `test_ask.py` | Schema v7, search fallback, retrieval (dedupe, full passages, per-document cap), citations, grounding, follow-ups, no-match short-circuit, model failure, HTML rendering and escaping, conversations, web flow, CLI, embedding prefixes, progress and numpy search |
| `test_phase6.py` | Schema v4, next step, lead drafts and posts (prompt contents, templates, LLM fallback), meeting prep, menu counts, sorting, notifications, weekly trend, merge, snippets, recycle bin, phone layout |

### 14.3 Conventions

* **Isolation:** each test gets a fresh `tmp_path` database through `init_db`. Tests never touch `data/deskpilot.db`.
* **`conftest.py`** (autouse) points `DESKPILOT_BACKUP_DIR` at a temporary folder holding a fresh marker backup (so the real `backups/` is never read and "no backup" warnings appear only in tests that ask for them), pins `DESKPILOT_TIMEZONE=UTC`, allows the `testserver` host, runs indexing inline, and clears personal settings (`OWNER_EMAILS`, `FOLLOWUP_DAYS`, …) so a developer's `.env` cannot change results.
* **Web tests** use `TestClient(create_app(db_path=...))`. Starlette's TestClient requires **`httpx2`** (installed with the `dev` extra). Use `follow_redirects=False` to assert on the `303` and the `Location` header.
* **No network:** the LLM is a fake object implementing `generate()`; web search patches `urllib.request.urlopen`.
* **Fixed dates:** pass `as_of=` to the brief, the scorecard and `create_app` rather than depending on the real clock.
* **Regression rule:** every bug fix gets a test that fails without the fix.

---

## 15. Development workflow

```bash
# one-time setup
python3 -m venv .venv
.venv/bin/pip install -e ".[web,dev]"
cp .env.example .env            # adjust LLM URL, timezone, owner emails
cp memory.example.md memory.md  # your positioning and rules
.venv/bin/deskpilot init

# daily loop
.venv/bin/deskpilot serve                 # no autoreload: restart after code changes
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
```

`deskpilot serve` has no autoreload option. After changing Python code or templates, restart it. To try a change against real data without risk, copy the database first:

```bash
sqlite3 data/deskpilot.db ".backup /tmp/dp-copy.db"
DESKPILOT_DB_PATH=/tmp/dp-copy.db .venv/bin/deskpilot serve --port 8766
```

**Before committing:**

1. Full test suite and ruff pass.
2. If the schema changed: a new migration plus an upgrade test, and `SCHEMA_VERSION` checked in tests.
3. If behaviour changed: update `docs/USER_GUIDE.md` (user-visible) and this guide (internals).
4. Bump `version` in `pyproject.toml` **and** `src/deskpilot/__init__.py` for releases.
5. Confirm no private files are staged (`.env`, `memory.md`, `data/`, `backups/`, `briefs/`).

---

## 16. Extending DeskPilot (recipes)

### 16.1 Add a field to leads

1. **Migration:** `_migration_N` with `_add_column_if_missing(conn, "leads", "industry", "TEXT")`, and append it to `MIGRATIONS`.
2. **Model:** add `industry: str | None = None` to `Lead`.
3. **CRM tool:** add it to `_row_to_lead` (use `_row_value` for tolerance), the INSERT in `_insert_lead`, `update_lead`'s parameters and update set, and `EXPORT_COLUMNS` / `_HEADER_ALIASES` in `lead_io.py`.
4. **Web:** add it to `_EDIT_FIELDS`, the Add Lead form (`crm.html`, with a `value="{{ form.industry or '' }}"` repopulation) and the lead page edit form.
5. **CLI:** add an option to `lead add` / `lead update`.
6. **Tests:** migration, round-trip, edit/clear semantics, CSV import/export.

### 16.2 Add a touch channel or a lead stage

Enums are mirrored by SQL `CHECK` constraints, so a new value needs a **table rebuild migration** (create the new table with the new CHECK, copy, drop, rename, recreate indexes) inside `_migration_N`, plus the enum change. For stages, also decide whether the stage belongs in `ACTIVE_STAGES` and how the scorecard should count it.

### 16.3 Add a page or route

1. Write the tool function first (business logic, transaction, audit) and export it from `tools/__init__.py`.
2. Add the route in `create_app`. GET renders via `render(request, "page.html", context)`, and POST validates, calls the tool and returns `redirect(...)` (PRG).
3. Map errors: `ValidationError`/`ValueError` → 400 re-render, `LookupError` → 404, state conflicts → 409.
4. If the handler is `async` (e.g. reads an upload), wrap blocking calls in `run_in_threadpool`.
5. Create the template extending `base.html`, and add a nav link in `base.html` if needed.
6. Test: success redirect, the flash appears once, the error path returns 400, and a cross-origin POST returns 403.

### 16.4 Add a CLI command

Add `@lead_app.command("name")` (or `app` / `draft_app` / `task_app`) in `cli.py`. Use the shared `DbOption`, call tools only, print human-readable output, and exit with `typer.Exit(code=1)` on errors. Test with `typer.testing.CliRunner`.

### 16.5 Swap the LLM provider

Anything with an OpenAI-compatible `/v1/chat/completions` works by changing `DESKPILOT_LLM_BASE_URL`/`_MODEL`. For a different API shape, implement the `LLMClient` protocol (`generate(system_prompt, user_prompt, temperature) -> str`) and pass it to `generate_morning_brief(llm=...)` / `create_app(llm=...)`. Keep `strip_reasoning` on the output.

### 16.6 Add a new lead source (e.g. a form webhook or mailbox)

Build a parser that yields dicts using the `EXPORT_COLUMNS` field names and pass them to `lead_io.import_leads(rows, detected_format="my_source")`. Duplicate checks, savepoints, the import report and auditing come for free.

---

## 17. Operations: deployment, automation, backup

### 17.1 Running the dashboard

```bash
.venv/bin/deskpilot serve --host 127.0.0.1 --port 8765
```

It upgrades the database on start. Restart it after code or `.env` changes.

### 17.2 Timers (systemd `--user`)

| Unit | Schedule | Command |
|---|---|---|
| `deskpilot-brief.timer` → `.service` (`UMask=0077`) | daily 07:30 | `deskpilot brief --no-llm --save-draft > briefs/$(date +%F).md`, then `ExecStartPost=-deskpilot notify` |
| `deskpilot-backup.timer` → `.service` (`UMask=0077`) | Sundays 08:00 | `deskpilot backup --dir backups --keep 30` |

```bash
systemctl --user list-timers 'deskpilot-*'
journalctl --user -u deskpilot-brief.service -n 50
systemctl --user start deskpilot-backup.service   # run a backup now
```

### 17.3 Backup and restore

All of this lives in `backup.py`; the CLI and web layer only call it.

* `create_backup()` (`deskpilot backup`) copies the database through the SQLite online backup API, runs `PRAGMA integrity_check` on the copy, sets it to `600` (folder `700`), and deletes all but the newest N `deskpilot-*.db` files (by modification time).
* `last_backup_info()` finds the newest `deskpilot-*.db` in `DESKPILOT_BACKUP_DIR`. The footer of every page shows it (red when older than `STALE_BACKUP_DAYS` = 8), `deskpilot notify` adds a warning, and `deskpilot backup --status` exits 1 when stale (usable from a monitoring script).
* `restore_backup()` (`deskpilot restore FILE`): `check_backup_file()` opens the file read-only, runs the integrity check, requires a `leads` table and refuses a schema newer than this code. It then saves the current database as `pre-restore-<time>.db` in the backup folder (never pruned, never counted as "last backup"), copies the backup in with the backup API (which handles the WAL correctly), and runs `init_db()` so an older backup is migrated. Stop the dashboard first. `test_backup_restore_round_trip` exercises the whole path.
* `export_all_json()` (`deskpilot export`, `GET /export.json`) dumps every business table listed in `EXPORT_TABLES`, plus the list of indexed documents, with format/app/schema versions and counts.

### 17.4 Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `400 Invalid host header` | Accessing via a hostname not in `DESKPILOT_ALLOWED_HOSTS` |
| `403 Cross-site request blocked` | Form posted from another origin, or a proxy rewrote `Host`; use the same host:port the page was loaded from |
| `database is locked` | A writer held a lock for more than 30 s, usually an external tool with an open transaction |
| LLM brief fails or "only reasoning text" | Server down, wrong URL or model, or a thinking model timing out; raise `DESKPILOT_LLM_TIMEOUT` or use `--no-llm` |
| Calendar empty | Path in `DESKPILOT_CALENDAR_ICS` wrong or file unreadable (check logs); wrong `DESKPILOT_TIMEZONE` |
| PDF not searchable | Zero-text (scanned) PDF; listed in the index summary; needs OCR |
| Index job stuck as failed "Interrupted" | The dashboard restarted mid-job; click *Index now* again |

---

## 18. Known limitations and future work

* **Single user, no authentication.** By design; see [§10](#10-security-model).
* **Single process for flash and LLM-brief state.** Use one uvicorn worker.
* **Semantic search is opt-in and exact (no ANN index).** Keyword search (FTS5/BM25) is the default. With `DESKPILOT_EMBED_ENABLED=true` and `deskpilot embed`, vectors are compared with one numpy matrix product held in memory (about 1.3 GB for 400k passages at 768 dimensions). That is exact and fast for a personal library; an approximate index (e.g. `sqlite-vec`, FAISS) would be needed for millions of passages or low-memory machines.
* **Ask answers are only as good as retrieval.** The model sees 10 passages; questions that need a whole book's argument, or facts spread across many books, are answered partially. A knowledge graph (entities and relations extracted by the LLM) could help with "how are X and Y connected" questions, but extracting one from a large library with a local model takes days; it is a candidate for a curated subset.
* **No OCR** for scanned PDFs.
* **No email or LinkedIn integration.** Sending stays manual by design. Logging replies is manual ("They replied"); mailbox ingestion would be a natural next lead source (§16.6).
* **Enum changes need table rebuilds** because of SQL `CHECK` constraints.
* **Templates are read from the source folder.** Editing templates while an old dashboard process runs can break pages that rely on new filters or context; restart the dashboard after every upgrade.
* **CRM pagination and sorting are in Python** (it filters and then slices). This is fine for thousands of leads; move it to `LIMIT/OFFSET` if the list grows to tens of thousands.

---

## 19. About the author

DeskPilot was designed and built by **Natarajan Ramasamy**, a software engineer and systems architect with more than 30 years in IT. He writes hands-on books on local-first AI that, like DeskPilot, run every example on your own machine:

* *Enterprise AI Workflow Automation: Building Resilient Agentic Systems* ([code](https://github.com/Natarajan-R/auto-sre-graph))
* *Building a Local AI Coding Agent: A Hands-On Guide to Building Autonomous, Offline Coding Agents* ([code](https://github.com/Natarajan-R/local-ai-coding-agent))
* *Agentic AI — A Hands-On Guide: Building Production-Grade AI Agents from First Principles* ([code](https://github.com/Natarajan-R/agentic-ai-book))
* *GraphRAG: Building an Intelligent Research Assistant with Knowledge Graphs* ([code](https://github.com/Natarajan-R/graphrag-book-code))

[LinkedIn](https://www.linkedin.com/in/natarajan-ramasamy-7524a42/) · [Amazon author page](https://www.amazon.com/stores/author/B0H3T2MG83) · Full bio, book links and contact details: [About the Author](AUTHOR.md)

Contributions are welcome: please open an issue on [GitHub](https://github.com/Natarajan-R/DeskPilot/issues) before starting a larger change.
