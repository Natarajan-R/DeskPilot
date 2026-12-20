# Changelog

All notable changes to **DeskPilot** after `v0.4.0` (`2b58656`) are documented here for reference.

DeskPilot is designed, built and maintained by **Natarajan Ramasamy**, author of four hands-on books on local-first AI. See [docs/AUTHOR.md](docs/AUTHOR.md) for the full bio, books and contact details.

## 0.5.0 — Ask your library

### Added
* **Ask your library** (`/ask` page, `deskpilot ask` CLI): questions answered by your local LLM from your indexed books, PDFs and notes. Every point cites a numbered source (title, page, full passage); training knowledge is allowed only in a labelled *General knowledge (not from your library)* section, or forbidden when unticked; optional web results (question text only, Tavily). Answers carry a grounding label (from your library / partly / general knowledge / not covered). Conversations are saved (migration 7: `ask_conversations`, `ask_messages`), follow-ups keep context, and both are included in `deskpilot export`.
* **Faster, more accurate semantic search:** nomic task prefixes (`search_document:` / `search_query:`), a cached in-memory numpy similarity matrix (pure-Python fallback), and progress output for `deskpilot embed`.
* **Settings:** `DESKPILOT_LLM_CONTEXT`, `DESKPILOT_ASK_TIMEOUT`, `DESKPILOT_EMBED_DOC_PREFIX`, `DESKPILOT_EMBED_QUERY_PREFIX`.

### Fixes
* **Questions found nothing:** keyword search required every word in one passage, so "customer development interviews" returned no results. Search now tops strict matches up with best partial matches (stopwords removed), and the search router tries partial local matches before reporting a miss.
* **Date-dependent scorecard test:** one dashboard test compared actions stamped with the real clock against a fixed date and failed from 2026-12-20; it now uses the live clock.

## Unreleased — Release preparation

### Fixes
* **Browser form posts no longer blocked:** `Referrer-Policy: no-referrer` made Chrome send `Origin: null` on same-origin form posts, so the CSRF guard rejected every save in a real browser. The policy is now `same-origin` (nothing leaks cross-site; "back" links work again) and the guard trusts the browser-set `Sec-Fetch-Site: same-origin` before comparing `Origin`. Regression test added.
* **"Deciding later" detection:** phrasings such as "revisit this after our Q1 budget review", "reconnect in the new year", "decide by end of March", "on hold until after our board meeting" and "touch base in two months" now schedule a long follow-up instead of a same-day reply.
* **Neutral examples:** form placeholders, the fallback call-script questions and test fixtures use generic examples.
* **User Guide:** the "Timestamps and time zones" paragraph had drifted to the end of the file; it is back under its heading.
* **Developer Guide:** "Known limitations" no longer says search is keyword-only; it describes the opt-in semantic search and its brute-force similarity scan.

### Added
* **`examples/demo`:** fictional demo data (invented studio, 14 invented leads, campaigns, eight weeks of history, knowledge base, today's calendar) and `run_demo.sh [--with-llm]` to start a populated dashboard on port 8790. Dates are relative to today.
* **README screenshots** in `docs/images/`, taken from the demo data, each with a small author band.
* **Author page** `docs/AUTHOR.md`: the author's bio, four books with Amazon (US) and code links, LinkedIn, Amazon author page and email.
* **Author sections** in the README, the demo README, the User Guide (§8) and the Developer Guide (§19), each linking to the author page.
* **Author metadata:** `CITATION.cff` (GitHub's "Cite this repository"), `authors` and project links in `pyproject.toml`, and the author's full name in `LICENSE`.
* **Dashboard footer credit:** every page shows the DeskPilot version, the MIT license and a link to the author page. It is a plain link (new tab, no referrer); the dashboard still loads nothing from outside the machine.

## Unreleased — Hardening, Hybrid Search, CSP, CI & Modularization

### Security & Edge-Case Fixes
* **Local memory permissions:** Tightened `memory.md` file permissions to `600` (owner-only, matching `.env`, `data/*.db`, and `backups/`).
* **Pre-migration backup integrity check:** `backup_before_migration()` in `src/deskpilot/db.py` now runs `PRAGMA integrity_check` on the copied database before allowing migrations to proceed (unlinking and raising `RuntimeError` if corrupted).
* **Cross-process indexing lock:** `src/deskpilot/indexer.py` adds `_cross_process_index_lock()` using POSIX `fcntl.flock` on an owner-only (`0600`) `.<db_stem>.index.lock` file so CLI `deskpilot index` and background dashboard jobs serialize safely across OS processes. Added `data/.*.lock` to `.gitignore`.
* **Logger PII audit:** Verified all `logger.*` calls in `src/deskpilot/` log only file paths, job IDs, or exception strings (no API keys, emails, lead notes, or document contents).
* **Tavily API key moved to header:** `src/deskpilot/tools/web_search.py` now sends `Authorization: Bearer <key>` instead of placing `api_key` in the JSON request body.
* **Folder-delete race protection:** `src/deskpilot/tools/knowledge.py` introduces `FolderBusyError` (exported from `deskpilot.tools`), acquires `_JOB_LOCK` in `remove_watched_folder()`, and refuses deletion while an indexing job for that folder is `queued` or `running`. `_run_job_locked()` also exits cleanly if a job/folder row disappears mid-run. `POST /knowledge/{folder_id}/delete` catches `FolderBusyError` and flashes an error banner.
* **Escaped-symlink pruning:** `src/deskpilot/indexer.py` adds `_is_still_in_root()` so `_prune_deleted_documents()` removes stale index entries when a previously indexed file is replaced with a symlink pointing outside its watched folder root.
* **Strict Content-Security-Policy (CSP):**
  * Moved all 14 inline `onsubmit`, `onchange`, and `onclick` handlers across `knowledge.html`, `lead.html`, `tasks.html`, `drafts.html`, `crm.html`, and `campaigns.html` into `src/deskpilot/web/static/app.js` using `data-confirm`, `data-autosubmit`, and `data-copy-target` (loaded via `<script src="/static/app.js" defer></script>` in `base.html`).
  * Tightened the CSP response header in `src/deskpilot/web/app.py` to:
    `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`.

### Opt-In Hybrid Semantic Search (Schema v6)
* **Schema migration v6:** `src/deskpilot/db.py` adds `_migration_6` creating `doc_embeddings` (`chunk_id` PK/FK `ON DELETE CASCADE`, `model`, `dims`, packed little-endian float32 `vector` BLOB, `created_at`) and `idx_doc_embeddings_model`.
* **Embeddings & RRF module:** Added `src/deskpilot/embeddings.py` using pure Python stdlib (`urllib.request`, `array`, `math`) with zero mandatory ML or C-extension dependencies:
  * `LocalEmbeddingClient` (OpenAI-compatible `/embeddings` endpoint via `DESKPILOT_EMBED_BASE_URL`, `DESKPILOT_EMBED_MODEL`, `DESKPILOT_EMBED_TIMEOUT`).
  * `index_embeddings()` (incremental skip per model + `embeddings.index` audit entry).
  * `pack_vector()`, `unpack_vector()`, `cosine_similarity()`, `search_semantic_chunks()`, and `rrf_fuse()`.
  * Strictly opt-in via `DESKPILOT_EMBED_ENABLED=true`, `search_local_docs(..., semantic=True)`, or CLI `--semantic`.
* **Search & CLI integration:**
  * `src/deskpilot/tools/search.py` adds `chunk_id` to `SearchResult` and optional `semantic=False` / `embedder=None` to `search_local_docs()` and `search_router()`. Falls back cleanly to pure FTS5 if the embedding server is offline or no vectors exist.
  * `src/deskpilot/cli.py` adds `deskpilot embed [--batch-size 32] [--force]` and `deskpilot search --semantic`.

### Modularization (Backwards-Compatible Splits)
* **`src/deskpilot/tools/crm_accounts.py`:** Extracted `group_leads_by_company`, `lead_last_contact_date`, `find_leads_by_emails`, `find_similar_leads`, and `merge_leads` from `tools/crm.py` (re-exported in `tools/crm.py` so all existing imports remain unchanged). `tools/crm.py` shrunk from ~979 to ~835 lines.
* **`src/deskpilot/web/helpers.py`:** Extracted shared stateless web helpers/constants (`sort_leads`, `resolve_allowed_hosts`, `friendly_error`, `parse_citations`, `form_value`, `parse_money`, `display_ts`, `money`, `plain_number`, `env_flag`, `clean_optional`, `SORTS`, `DEFAULT_DIR`, `MAX_IMPORT_BYTES`, `TREND_WEEKS`, etc.).
* **`src/deskpilot/web/routes/`:** Established the `APIRouter` + `WebContext` pattern and extracted four self-contained route modules:
  * `routes/context.py` (`WebContext`)
  * `routes/tasks.py` (`/tasks*`)
  * `routes/knowledge.py` (`/knowledge*`)
  * `routes/scorecard.py` (`/scorecard`)
  * `routes/campaigns.py` (`/campaigns*`)
  * `src/deskpilot/web/app.py` shrunk from ~1,479 to ~1,075 lines. Remaining interconnected sections (`brief`, `crm`, `drafts`, `snippets`, `trash`) can follow the same `WebContext` + `APIRouter` pattern next.

### Tooling, CI & Documentation
* **Expanded `ruff` rules:** `pyproject.toml` now enables `["F", "E9", "B", "W605", "PLE"]` (`ignore = ["B008"]` for FastAPI `File`/`Form`/`Query` defaults). Fixed unused loop variable in `src/deskpilot/tools/scorecard.py`.
* **CI workflow:** Added `.github/workflows/ci.yml` running `ruff check src tests` and `pytest` on Python 3.11 and 3.12.
* **Environment & guide updates:** Added commented `DESKPILOT_EMBED_*` variables to `.env.example`; documented `age`/`gpg` encrypted off-machine backups, `doc_embeddings`, `embeddings.index`, and hybrid semantic search in `docs/USER_GUIDE.md`; updated module layout and schema v6 references in `docs/DEVELOPER_GUIDE.md`.

### Tests
* Updated `tests/test_phase4.py` for `Authorization: Bearer` header (Tavily) and `data-confirm` + `/static/app.js` (strict CSP).
* Added `tests/test_phase9.py` (7 tests): strict CSP & zero inline JS handlers, `FolderBusyError` while indexing is active, escaped-symlink pruning, schema v5→v6 migration, vector/RRF helpers & mocked `LocalEmbeddingClient`, hybrid semantic paraphrase recall, FTS5 offline fallback, CLI `embed` / `search --semantic`, pre-migration backup integrity check, and cross-process index lock file.

