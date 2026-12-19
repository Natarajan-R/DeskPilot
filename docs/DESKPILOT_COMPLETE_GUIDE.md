# DeskPilot — Peer Review Guide

> Concise combined User & Developer overview of **DeskPilot** at commit `c031f22` (`main`).
> **Version:** `0.4.0` · **Schema:** `v6` · **Tests:** `176` passing · **Lint:** `ruff` clean (`F, E9, B, W605, PLE`)

DeskPilot is a **local-first, offline-by-default** personal secretary, Mini CRM, and RAG dashboard for solo founders. Everything lives in one SQLite database (`data/deskpilot.db`), runs on `127.0.0.1:8765`, and never sends outbound messages automatically.

---

## Part I — User Guide

### Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,web]"
cp .env.example .env      # configure local LLM / calendar / optional keys
deskpilot init
deskpilot serve           # http://127.0.0.1:8765
```

Requires **Python 3.11+**. `.env` loads automatically via `python-dotenv` (`override=False`, so shell env vars always win).

### Key Environment Variables (`.env`)

| Variable | Purpose |
| :--- | :--- |
| `DESKPILOT_LLM_BASE_URL` / `DESKPILOT_LLM_MODEL` | OpenAI-compatible local LLM (Ollama / `llama.cpp`) |
| `DESKPILOT_CALENDAR_ICS` | Local `.ics` calendar file(s) (`:` or `,` separated) |
| `DESKPILOT_TIMEZONE` | IANA timezone for due dates, stale leads, scorecard windows |
| `DESKPILOT_OWNER_EMAILS` | Excluded when importing calendar attendees as leads |
| `DESKPILOT_ALLOWED_HOSTS` | Dashboard `Host` allowlist (default: localhost only) |
| `DESKPILOT_BACKGROUND_INDEXING` | Background thread indexing from UI (default: `true`) |
| `DESKPILOT_WEB_SEARCH_ENABLED` / `TAVILY_API_KEY` | Opt-in live web search (cached in SQLite; never called by cron/brief) |
| `DESKPILOT_EMBED_ENABLED` / `DESKPILOT_EMBED_BASE_URL` / `DESKPILOT_EMBED_MODEL` | Opt-in local embeddings for hybrid semantic + FTS5 search |

### Web Dashboard (`http://127.0.0.1:8765`)

| Route | What It Does |
| :--- | :--- |
| `/` **Morning Brief** | Exact weekday, `.ics` calendar, due follow-ups, stale leads (5+ days), RAG excerpts, focus/recommendations, optional local LLM rewrite, and **Queue Pending Draft**. |
| `/crm` & `/crm/{id}` **Mini CRM** | Search/filter/sort leads, fit-factor scoring & priority buckets, CSV/LinkedIn & calendar-attendee import, formula-safe CSV/JSON export, touch logging with context-aware follow-ups, account research reports, duplicate detection & merge, soft delete (30-day recycle bin). |
| `/campaigns` **Campaigns** | Named outreach campaigns with per-campaign lead, qualified, discovery, proposal, won, and revenue metrics. |
| `/drafts` **Drafts** | Approval queue (`Pending Approval`, `Approved`, `Sent`, `Rejected`, `All`), edit-before-approve, **Copy**, **Mark Sent** (logs outbound touch & schedules follow-up), reusable snippets, recycle bin. |
| `/tasks` **Tasks** | Goal-linked tasks, status dropdown (`Todo` / `In Progress` / `Waiting` / `Done`), inline edit, recycle bin. |
| `/knowledge` **Knowledge** | Watched `.pdf`/`.epub`/`.md`/`.txt` folders, background indexing (one job at a time), cleaned FTS5 excerpts with page citations, and opt-in **Search Local + Web** toggle (unchecked by default). |
| `/scorecard` **Scorecard** | Rolling 7/14/30-day outcome metrics, 8-week outreach trend, and all-time conversion funnel (explicit denominators, win rate, deal size, cycle, revenue by source, lost reasons). |

### Essential CLI Commands

| Command | Purpose |
| :--- | :--- |
| `deskpilot init` | Create/migrate DB and enforce owner-only permissions (`700`/`600`) |
| `deskpilot index FOLDERS... [--doc-type ...]` | Incremental SHA-256 indexing; skips unmounted drives without pruning |
| `deskpilot embed [--batch-size 32] [--force]` | Build opt-in local vector embeddings into `doc_embeddings` |
| `deskpilot search "QUERY" [--semantic] [--top-k 5]` | Cache-first search router (`local` FTS5/RRF → `query_cache` → `miss`) |
| `deskpilot brief [--no-llm] [--save-draft] [--ics ...]` | Generate Daily Sales Morning Brief (`briefs/YYYY-MM-DD.md` via timer) |
| `deskpilot lead add/list/due/edit/touch/qualify/research/merge/delete` | Full CRM management |
| `deskpilot draft list/review/approve/reject/send/delete` | Human-in-the-loop draft approval |
| `deskpilot task add/list/delete` · `deskpilot campaigns` · `deskpilot scorecard` | Tasks, campaigns, and outcome reporting |
| `deskpilot backup [--status] [--keep 30]` · `restore FILE` · `export --out all.json` | Online SQLite backup, integrity-checked restore, full JSON export |
| `deskpilot serve [--host 127.0.0.1] [--port 8765]` | Start local FastAPI dashboard |

### Automation & Backups

* **Daily brief:** `systemd --user` timer (`07:30`, `Persistent=true`) runs `deskpilot brief --no-llm --save-draft > briefs/$(date +%F).md` with `UMask=0077`.
* **Weekly backup:** Online SQLite copy (`600` in `700` `backups/`), integrity check, retention pruning, stale warning in dashboard footer after 8+ days.
* **Off-machine encryption:** Before copying backups off-host, encrypt with `age -p` or `gpg --symmetric --cipher-algo AES256`.

---

## Part II — Developer Guide

### Architecture

```mermaid
flowchart LR
  UI["CLI (Typer) & Web UI (FastAPI + Jinja2)"] --> Tools["Deterministic Tool Layer\nsrc/deskpilot/tools/"]
  UI --> AI["AI Layer\nllm · drafting · research · brief · embeddings"]
  Tools --> DB[("SQLite WAL + FTS5\ndata/deskpilot.db")]
  AI --> Tools
  AI --> Local["Local LLM / Embeddings\n(Ollama / llama.cpp)"]
```

Core rule: **CLI and web routes share the exact same tool layer.** No business logic depends on an LLM.

### Repository Layout (Key Modules)

```text
src/deskpilot/
├── db.py, models.py, backup.py, memory.py, calendar_ics.py, notify.py
├── llm.py, embeddings.py, indexer.py, brief.py, drafting.py, research.py
├── cli.py
├── tools/
│   ├── crm.py, crm_accounts.py, drafts.py, tasks.py, snippets.py, trash.py
│   ├── qualification.py, followup.py, campaigns.py, scorecard.py, analytics.py
│   ├── knowledge.py, search.py, cache.py, web_search.py, lead_io.py, attention.py
└── web/
    ├── app.py, helpers.py
    ├── routes/ (context.py, tasks.py, knowledge.py, scorecard.py, campaigns.py)
    ├── templates/ (Jinja2, zero inline JS handlers)
    └── static/ (styles.css, app.js)
tests/test_phase1.py … test_phase9.py
.github/workflows/ci.yml
```

### Database (SQLite WAL, Schema v6)

Numbered additive migrations (`MIGRATIONS` in `db.py`) take a pre-migration backup (`data/deskpilot.pre-vX-to-vY-*.db`) automatically before upgrading:

* **CRM & pipeline:** `leads` (with fit factors, lost reason, campaign FK, duplicate keys), `campaigns`, `touches`, `account_reports`
* **Workflow & safety:** `drafts`, `tasks`, `snippets`, `trash` (30-day soft-delete snapshots), `audit_log` (written in the same transaction as every mutation)
* **Knowledge & search:** `watched_folders`, `index_jobs`, `documents`, `doc_chunks`, `doc_chunks_fts` (FTS5 BM25), `doc_embeddings` (v6, optional packed float32 BLOBs), `query_cache`

### Security & Reliability Model

* **Localhost defenses:** `TrustedHostMiddleware` + `Sec-Fetch-Site` / `Origin` CSRF guard, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: same-origin`.
* **Strict CSP:** `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'` — all JS lives in `static/app.js` using `data-confirm`, `data-autosubmit`, and `data-copy-target`.
* **Prompt injection:** Untrusted data (notes, PDFs, calendar, web snippets) is wrapped with `fence()` + `with_untrusted_rule()`; reasoning tags are stripped by `strip_reasoning()`.
* **Filesystem & external APIs:** Owner-only `700`/`600` permissions (`.env`, `memory.md`, DBs, backups); symlinks escaping watched roots are skipped *and* pruned; `remove_watched_folder()` raises `FolderBusyError` while a job is active; Tavily API key is sent via `Authorization: Bearer` header and URLs are filtered to `http(s)://`.
* **Privacy:** Only `memory.md` and explicit form inputs are instructions. Web research sends only the company name and caches results for 24h.

### Recent Enhancements (`c031f22`)

1. **Security & reliability fixes:** `memory.md` chmod `600`, Tavily Bearer auth header, `FolderBusyError` delete-race guard, escaped-symlink pruning, pre-migration `PRAGMA integrity_check`, cross-process `fcntl.flock` index lock, and strict CSP + `static/app.js`.
2. **Opt-in hybrid semantic search (v6):** Pure-stdlib `embeddings.py` (`LocalEmbeddingClient`, `index_embeddings()`, cosine similarity, `rrf_fuse()`), `deskpilot embed`, `deskpilot search --semantic`, automatic fallback to FTS5 if offline.
3. **Incremental modularization:** Extracted `tools/crm_accounts.py` (~979 → ~835 lines in `crm.py`), `web/helpers.py`, and `web/routes/{context,tasks,knowledge,scorecard,campaigns}.py` (~1,479 → ~1,070 lines in `app.py`).
4. **Tooling & CI:** Expanded `ruff` rules (`F, E9, B, W605, PLE`, ignoring `B008`) and added `.github/workflows/ci.yml` (Python 3.11 & 3.12).

### Running Checks

```bash
.venv/bin/ruff check src tests   # All checks passed!
.venv/bin/pytest                 # 176 passed
```

### Known Follow-Ups

* Move remaining routes (`brief`, `crm`, `drafts`, `snippets`, `trash`) out of `web/app.py` and split `cli.py` into sub-modules.
* Add `mypy` or `pyright` to CI.
* Replace `executescript()` in migrations (currently protected by pre-migration backups) and bump version when tagging `0.5.0`.
