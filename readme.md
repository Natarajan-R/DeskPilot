# DeskPilot

**A local-first, privacy-preserving sales chief of staff for founders and solo consultants.**

DeskPilot runs entirely on your own machine: a single SQLite database, a local LLM served by `Ollama` / `llama.cpp` (any OpenAI-compatible endpoint), and a localhost-only web dashboard. It tracks your pipeline, closes the follow-up loop, drafts outreach grounded in your own books and notes, and measures whether outreach is turning into conversations and revenue—without sending your business data to the cloud.

![Morning Brief](docs/images/morning-brief.png)

<sub>All screenshots use the fictional demo data in [`examples/demo`](examples/demo) — every person and company is invented.</sub>

---

## Why DeskPilot?

* **Private by default:** Leads, notes, documents, and drafts stay in `data/deskpilot.db`. The only optional outbound call is opt-in web search (Tavily) from the Knowledge tab.
* **Closed-loop tracking:** Marking a draft *Sent* or logging a reply updates last-contact, schedules the next follow-up, and advances the stage—so the Morning Brief and Scorecard reflect what actually happened.
* **Human-in-the-loop:** Nothing is ever sent automatically. Drafts move through *Pending Approval → Approved → Sent* with enforced transitions and an audit trail.
* **Outcome metrics:** Outreach vs. weekly target, reply rate, discovery calls, proposals, won value, open pipeline, and a Product vs. Consulting split.
* **Decides where to spend your time:** an explainable qualification score puts every lead in *Focus now*, *Awaiting reply*, *Nurture* or *Deprioritise*, and each lead gets a recommended next action with its reason. Campaign results and an all-time conversion funnel show which outreach actually produces revenue.

---

## Features

| Area | What it does |
| :--- | :--- |
| **Mini CRM** | Leads with LinkedIn URL, email, source, stage, offer (Product/Consulting), deal value, expected close, pain point, next action and next step. Search, sortable columns, stage/offer filters, an Accounts view grouped by company, duplicate detection (email, LinkedIn URL, name + company) with one-click merge, a detail page per lead, and *Recently deleted* restore for 30 days (then permanently deleted). |
| **Interaction history** | `touches` log (outbound/inbound × LinkedIn/email/call/meeting/other). Logging a touch moves `last_contact_at` forward, schedules the next follow-up, and moves *Connected → Replied* on the first reply. A **context** (asked for a demo, asked for a proposal, deciding later, not now, proposal sent, …), chosen or detected from the summary, sets the follow-up timing (e.g. deciding later → 4 weeks) and suggests the next step; otherwise `DESKPILOT_FOLLOWUP_DAYS` (default 4) applies and replies are due the same day. |
| **Qualification & next action** | Four fit factors you assess (company, problem, decision authority, opportunity) plus engagement computed from history give a 0–100 score with stated reasons and open questions, and a priority bucket. A rule-based recommended next action (with its reason) on every lead page and in the brief. |
| **Campaigns** | Group leads by outreach effort (post series, webinar, referrals); per-campaign contacted, reply rate, qualified, opportunities, win rate, won value and open pipeline; assign on the lead page, CLI or CSV import. |
| **Account research** | One-click account brief from your local LLM using the lead record, history and knowledge base (optionally web results for the company name only). Facts must cite sources, uncited claims are shown as hypotheses to verify; reports are stored with sources, date and model and reviewed by you. |
| **Lead capture** | CSV import (LinkedIn *Connections.csv* or generic headers) with dry-run preview, per-row errors, and duplicate skipping; formula-safe CSV export; meeting attendees from your `.ics` calendar (e.g. Cal.com bookings) as lead candidates. |
| **Drafts** | *Draft a Message* on any lead (LinkedIn message, email, follow-up, call script) and *Write a LinkedIn Post* from a topic, both grounded in your knowledge base and `memory.md`; reusable snippets. Morning Brief also queues one follow-up draft for the first due/stale lead *without* an unsent draft (no duplicates). Edit text before approval, copy, mark sent with channel. LLM prompts include memory rules, local excerpts, and the lead's recent history. |
| **Morning Brief** | A *Focus now* list of your highest-priority leads, meeting prep for people already in your CRM (history, notes, next step, one-click call script), today's calendar (recurring events, timezones, cancellations handled), due follow-ups with their recommended action and one-click *Followed up* / *They replied* / *Snooze 3d*, leads going quiet, open tasks, and local knowledge excerpts. Optional local-LLM rewrite. |
| **Ask your library** | A chat page (`/ask`) and `deskpilot ask` that answer questions from your indexed books and notes with your local LLM. Every point cites its source (book, page, passage you can open); anything from the model's own training is placed in a separate, labelled *General knowledge* section, or forbidden if you untick it. Optional web results (Tavily) when you tick it. Conversations are saved, and follow-up questions keep their context. |
| **Knowledge base** | Incremental PDF/EPUB/Markdown/text indexer with SHA-256 change detection, SQLite FTS5 BM25 search with page citations (natural-language questions fall back to best partial matches), opt-in hybrid semantic search (`deskpilot embed` + `--semantic`, RRF with automatic FTS5 fallback), background indexing jobs from the UI, cross-process locking (`fcntl.flock`), and pruning of deleted or escaped-symlink files. |
| **Scorecard** | Rolling 7/14/30/90-day outcomes, an 8-week trend, an all-time conversion funnel (stage-to-stage rates with their numbers, win rate over decided deals only, average deal size and sales cycle), revenue by source, and lost reasons (asked for whenever a deal is marked Lost); also `deskpilot scorecard --weeks 8 --funnel` in Markdown. |
| **Daily nudges** | Menu counts for follow-ups due, drafts waiting and overdue tasks; `deskpilot notify` desktop notification after the 7:30 brief. Works on phone-width screens. |
| **Safety & ops** | Host allowlist + Origin/Sec-Fetch-Site checks (blocks DNS-rebinding and CSRF from other sites), strict CSP (`script-src 'self'`, zero inline handlers), clickjacking headers, versioned schema migrations with an integrity-checked automatic copy before each upgrade, audit log for every write, owner-only database/memory/backup files, `deskpilot backup` with integrity check and a "last backup" status in the footer, `deskpilot restore`, full JSON export, symlink-safe indexing (`FolderBusyError` delete guard, cross-process lock), Tavily Bearer auth, and LLM prompts that fence notes, documents and web results as untrusted data. |

---

## Architecture

* **Storage:** one SQLite file (WAL mode, foreign keys, busy timeout) with versioned migrations (`PRAGMA user_version`, schema v6). Tables: `leads`, `campaigns`, `touches`, `drafts`, `tasks`, `snippets`, `account_reports`, `trash`, `documents`, `doc_chunks`, `doc_chunks_fts`, `doc_embeddings`, `query_cache`, `watched_folders`, `index_jobs`, `audit_log`.
* **Contracts:** Pydantic v2 models validate every write.
* **Inference:** standard-library HTTP client for OpenAI-compatible `/chat/completions` (and opt-in `/embeddings`); `<think>` reasoning blocks are stripped.
* **Calendar:** `icalendar` + `recurring-ical-events`, converted to your timezone (`DESKPILOT_TIMEZONE` or system).
* **Interface:** Typer CLI and a FastAPI + Jinja2 dashboard (no JavaScript framework, no CDN; tiny local `static/app.js` for CSP compliance; plain forms with Post/Redirect/Get).

```text
src/deskpilot/
├── cli.py            # Typer CLI (init, index, embed, search, brief, scorecard, serve, backup, restore, export, lead/draft/task)
├── db.py             # Connections, schema + migrations, timezone helpers, audit log
├── models.py         # Pydantic models and enums
├── brief.py          # Morning Brief + draft generation
├── calendar_ics.py   # Read-only .ics reader (recurrence/timezones)
├── embeddings.py     # Opt-in local vector embeddings + RRF fusion (stdlib only)
├── indexer.py        # Incremental document indexer (symlink-safe, flock)
├── llm.py            # Local LLM client
├── memory.py         # memory.md loader
├── tools/            # crm, crm_accounts, drafts, tasks, knowledge, lead_io, qualification, followup, campaigns, scorecard, analytics, search, cache, web_search
└── web/              # FastAPI app, helpers, routes/ (APIRouter modules), templates, static/ (styles.css, app.js)
```

---

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[web,dev]"
cp .env.example .env            # set your LLM endpoint, calendar, timezone, owner email
cp memory.example.md memory.md  # your positioning, ICP, tone rules, proof points
deskpilot init                  # creates/migrates data/deskpilot.db

deskpilot index ~/Books ~/SavedWebPDFs      # or add folders on the Knowledge tab
deskpilot lead import ~/Downloads/Connections.csv --dry-run
deskpilot brief --no-llm
deskpilot serve                              # http://127.0.0.1:8765
pytest                                       # test suite
```

### Try it with demo data

```bash
examples/demo/run_demo.sh            # fictional leads, campaigns, history and knowledge base on :8790
examples/demo/run_demo.sh --with-llm # also let your local LLM write drafts and account reports
```

---

## Screenshots

| Pipeline with priority buckets | Lead page: recommendation, qualification, research |
| :---: | :---: |
| ![CRM pipeline](docs/images/crm-pipeline.png) | ![Lead page](docs/images/lead-page.png) |
| **Drafts waiting for approval** | **Campaign results** |
| ![Drafts](docs/images/drafts.png) | ![Campaigns](docs/images/campaigns.png) |

![Scorecard](docs/images/scorecard.png)

---

See **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** for every command, route, and setting, **[docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)** for architecture, data flows, schema, and how to extend DeskPilot, and **[CHANGELOG.md](CHANGELOG.md)** for recent changes.

---

## Author

Built by **Natarajan Ramasamy**, software engineer, systems architect and author of four hands-on books on local-first AI (GraphRAG, agentic AI, local coding agents, enterprise agent workflows).

[LinkedIn](https://www.linkedin.com/in/natarajan-ramasamy-7524a42/) · [Amazon author page](https://www.amazon.com/stores/author/B0H3T2MG83) · [natarajansr@gmail.com](mailto:natarajansr@gmail.com) · More about the author and the books: **[docs/AUTHOR.md](docs/AUTHOR.md)**

---

## License

MIT License.
