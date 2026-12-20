# DeskPilot User Guide

A reference to the features implemented in **DeskPilot v0.4.0**, based directly on the codebase. For architecture and internals, see the [Developer Guide](DEVELOPER_GUIDE.md).

---

## 1. Overview

DeskPilot is a **local-first, offline-by-default** Mini CRM, follow-up tracker, outreach drafter, and local knowledge (RAG) dashboard built with Python, SQLite (FTS5), Pydantic v2, Typer, and FastAPI + Jinja2.

* **Privacy & localhost binding:** `deskpilot serve` binds to `127.0.0.1:8765`. All data lives in one SQLite file (`data/deskpilot.db`).
* **Browser-attack protection:** the dashboard only answers requests whose `Host` is on the allowlist (default `127.0.0.1`, `localhost`, `::1`) and rejects state-changing requests from other sites (`Origin` / `Sec-Fetch-Site` checks). Pages cannot be framed (`X-Frame-Options: DENY`). This stops malicious websites from reading or changing your CRM through your browser (DNS rebinding / CSRF).
* **No frontend dependencies:** local CSS only; plain HTML forms. Every POST redirects (Post/Redirect/Get), so refreshing a page never repeats an action.
* **Offline-by-default:** Brief (`--no-llm`), CRM, drafts, tasks, scorecard, calendar, and local search make zero network calls. Live web search is opt-in on `/knowledge` and can be disabled entirely.
* **Human-in-the-loop:** drafts are created as `Pending Approval`; DeskPilot never sends messages.

---

## 2. Setup & Configuration

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,web]"
cp .env.example .env
cp memory.example.md memory.md
deskpilot init
```

Requires **Python 3.11+**. Core dependencies: `pydantic`, `pymupdf`, `python-dotenv`, `typer`, `icalendar`, `recurring-ical-events`, `tzdata`. Web extra: `fastapi`, `uvicorn`, `jinja2`, `python-multipart`. Dev extra: `pytest`, `httpx2` (used by Starlette's `TestClient`).

`deskpilot init`, `deskpilot serve`, and the web app apply **schema migrations** automatically (tracked with `PRAGMA user_version`; additive and idempotent). Back up first with `deskpilot backup` if you like.

### Environment Variables (`.env`)

`cli.py` and `create_app()` call `load_dotenv(override=False)`; shell variables win over `.env`.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DESKPILOT_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible local LLM endpoint. |
| `DESKPILOT_LLM_MODEL` | `llama3.1:8b` | Model name for `/chat/completions`. |
| `DESKPILOT_LLM_TIMEOUT` | `60` | Seconds. |
| `DESKPILOT_CALENDAR_ICS` | empty | One or more `.ics` paths separated by `:` or `,`. |
| `DESKPILOT_OWNER_EMAILS` | empty | Your own addresses (comma-separated); excluded from calendar lead import. Your domain is excluded too. |
| `DESKPILOT_TIMEZONE` | system zone | IANA name (e.g. `Asia/Kolkata`) used for "today", follow-ups, scorecard windows, calendar display. |
| `DESKPILOT_FOLLOWUP_DAYS` | `4` | Days until next follow-up after an outbound touch / Mark Sent. |
| `DESKPILOT_WEEKLY_OUTREACH_TARGET` | `10` | Weekly target shown on the scorecard (scaled to the window). |
| `DESKPILOT_DB_PATH` | `data/deskpilot.db` | Overridden by `--db`. |
| `DESKPILOT_BACKUP_DIR` | `backups` | Where `deskpilot backup` writes, and where the footer and morning notification look for the newest backup. Use an absolute path. |
| `DESKPILOT_MEMORY_PATH` | `memory.md` | Overridden by `--memory`. |
| `DESKPILOT_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Dashboard Host allowlist. `serve --host X` adds `X` automatically. |
| `DESKPILOT_BACKGROUND_INDEXING` | `true` | Index Knowledge folders in a background thread from the UI. |
| `DESKPILOT_EMBED_ENABLED` | `false` | Turn on meaning-based (semantic) search; needs a local embedding model (see *Ask your library*). |
| `DESKPILOT_EMBED_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible `/embeddings` endpoint (e.g. Ollama). |
| `DESKPILOT_EMBED_MODEL` | `nomic-embed-text` | Embedding model name. |
| `DESKPILOT_EMBED_TIMEOUT` | `60` | Seconds per embedding request. |
| `DESKPILOT_EMBED_DOC_PREFIX` / `DESKPILOT_EMBED_QUERY_PREFIX` | `search_document: ` / `search_query: ` for nomic models, else empty | Task prefixes some embedding models expect. |
| `DESKPILOT_LLM_CONTEXT` | `8192` | Context window of your LLM server, in tokens; Ask sizes the passages it sends to fit. |
| `DESKPILOT_ASK_TIMEOUT` | `600` | Seconds to wait for an Ask answer. |
| `TAVILY_API_KEY` | empty | Required only for live web search. |
| `DESKPILOT_WEB_SEARCH_ENABLED` | `true` | Set `false` to forbid live web calls (cached results still display). |

### Persistent Memory (`memory.md`)

Goals, positioning, tone rules, and proof points injected into Morning Brief and draft prompts. Start from `memory.example.md`.

---

## 3. Core Concepts

### Follow-up loop (touches)

A **touch** is one interaction: direction `outbound` (you reached out) or `inbound` (they replied / reached you), on channel `linkedin`, `email`, `call`, `meeting`, or `other`. Touches are created by:

* **Mark Sent** on an approved draft (outbound; channel defaults from draft type or the lead's LinkedIn/email),
* **Followed up** / **They replied** buttons on the Morning Brief,
* **Log Activity** on a lead page, or `deskpilot lead touch`.

When the touch is the lead's latest interaction:

* `last_contact_at` moves to the touch time (never backwards for back-dated touches);
* `next_action_date` becomes touch date + `DESKPILOT_FOLLOWUP_DAYS` (outbound) or the touch date (inbound—you owe a reply), for active stages. An explicit date always wins;
* an inbound touch moves a **Connected** lead to **Replied** (audited).

Touches can be back-dated but not future-dated (more than 12 hours ahead is rejected), so a typo can't push "last contact" into the future.

### Context-aware follow-up

Each touch can carry a **context**: what the interaction was about. The context decides when to follow up and suggests the next step:

| Context | Follow up after | Suggested next step |
| :--- | :--- | :--- |
| Asked for a demo | same day | Send 2–3 demo slots and a short agenda |
| Asked for a proposal | 2 days | Send the proposal: scope, timeline, price, next step |
| Asked for more information | same day | Send the requested details or a relevant case study |
| Showed interest | same day | Propose a 20-minute discovery call |
| Referred me to someone | 1 day | Contact the referred person and mention who referred you |
| Meeting held | 1 day | Send a recap with the agreed next steps |
| Proposal sent | 5 days | Ask whether the proposal fits; offer a short call |
| No response yet | 7 days | Send a short, value-first nudge or try another channel |
| Deciding later | 28 days | Check back as agreed; ask what has changed |
| Not now | 60 days | Light check-in with something useful, no ask |
| Not interested | no follow-up | Mark as Lost with the reason, or keep for occasional content |

* Pick the context in **Log Activity** (or `--context` on the CLI). Left on **Detect from summary**, DeskPilot guesses it from words in your summary ("demo", "quote", "next quarter", "not interested", "case study", "sounds good", …). If nothing clearly matches, the normal rule applies (outbound: +follow-up days; reply: due today).
* An explicit **Next follow-up** date always wins over the context.
* The suggested step fills **Next step** only when it is empty or was itself filled by an earlier context; a next step you typed is never overwritten.
* The context appears as a badge in the lead's history.

### Recommended next action

Every active lead shows one recommended action with its reason, at the top of the lead page and next to each due or stale lead in the Morning Brief. It is worked out from simple rules, in this order:

1. No interaction logged → send a first message.
2. They wrote last → your move: the context's step (e.g. send demo slots), marked urgent.
3. Three or more messages in a row without a reply → pause, or try another channel with something useful.
4. The last interaction had a context → its step, due on the scheduled date.
5. Proposal stage with no contact for 7+ days → ask for a decision.
6. Follow-up overdue / due today / scheduled → follow up (your next step, if you wrote one).

Won leads get "deliver and ask for a referral"; lost leads show their lost reason.

### Qualification score and priority buckets

Each lead has four factors **you** assess on its page — **Company fit**, **Problem fit**, **Decision authority** and **Opportunity** (budget, timeline, size) — each *Unknown*, *No* (0), *Partly* (1) or *Strong* (2). A fifth, **Engagement**, is computed from the history: *Strong* for 2+ replies, a call/meeting, or a reply in the last 14 days; *Partly* for one older reply; *No* otherwise.

**Score** = sum of the five × 10, so 0–100. Unknown factors count as 0 and are listed with the question to ask (e.g. "Can this person decide or sign, or who else is involved?"), so a low score caused by missing information is obvious.

Each active lead is placed in one bucket, checked in this order:

* **Deprioritise** — company fit or problem fit marked *No*, or a score under 30 with at least four factors assessed.
* **Awaiting reply** — you messaged last and the follow-up isn't due yet.
* **Focus now** — score 60+, or 40+ with strong engagement or a follow-up due today.
* **Nurture** — everything else (often: not assessed yet).

Closed and Lost leads are in **Closed**. The reasons behind every score are shown on hover in the CRM table and listed on the lead page.

### Lost reasons

Moving a lead to **Lost** in the dashboard asks *why* (Price / budget, No decision / went quiet, Chose a competitor, Building it in-house, Bad timing, Not a fit, Other, or your own words). Without a reason, the stage is not changed and the lead page opens with the reason field ready. Moving a lead back to an active stage clears the reason. The CLI accepts `--lost-reason` but does not require it.

### Campaigns

A **campaign** is a named outreach effort: a LinkedIn post series, a webinar, a referral drive, an email sequence to webinar attendees. Each lead belongs to at most one. Assign it on the lead page, with `--campaign` on the CLI, or when importing a CSV (a `Campaign` column, or one campaign for the whole file). A new name creates the campaign. Deleting a campaign keeps its leads, without a campaign.

### Due vs. stale

* **Due Follow-Ups:** active leads (not Closed/Lost) with `next_action_date` on or before today.
* **Stale Leads:** active leads with **no** follow-up scheduled and no contact for 5+ days (by `last_contact_at`, else `created_at`). These are the ones falling through the cracks.

### Draft lifecycle

`Pending Approval → Approved | Rejected`, `Approved → Sent | Rejected | Pending Approval`, `Rejected → Pending Approval` (restore). `Sent` is final. Invalid moves are refused (HTTP 409 / CLI error). Unsent drafts can be edited.

### Duplicate detection

A new or edited lead is rejected if another lead has the same email (case-insensitive), the same LinkedIn profile (ignoring scheme, `www.`, query string, trailing slash), or the same name **and** company. Emails must look like emails; LinkedIn/profile URLs must be `http(s)://` (bare `linkedin.com/...` is accepted and prefixed).

Matching uses indexed keys stored with each lead, so importing thousands of rows stays fast. The keys are refreshed every time DeskPilot starts, so rows edited outside the app are still matched. Search treats `%` and `_` literally.

---

## 4. Web Dashboard (`deskpilot serve`)

```bash
.venv/bin/deskpilot serve --host 127.0.0.1 --port 8765
```

Tabs: **Morning Brief** (`/`), **Mini CRM** (`/crm`), **Campaigns** (`/campaigns`), **Drafts** (`/drafts`), **Tasks** (`/tasks`), **Knowledge** (`/knowledge`), **Scorecard** (`/scorecard`).

The menu shows small counts so you can see what needs you from any page: follow-ups due (Morning Brief), drafts to review or approved but not yet sent (Drafts), and overdue tasks (Tasks, in red).

The layout adapts to narrow windows and phones: cards stack, forms become one column, and wide tables scroll sideways.

**Recently deleted:** deleting a lead (with its history and drafts), a draft, or a task moves it to *Recently deleted* at the bottom of the CRM, Drafts or Tasks page. Click **Restore** within 30 days to bring it back exactly as it was. A lead cannot be restored if a matching lead (same email, LinkedIn URL, or name + company) has been added since.

### `/` — Morning Brief

* Date header, KPI cards (calendar, due, stale, pending drafts).
* **Meeting Prep** — for each of today's meetings with someone already in your CRM (matched by attendee email): their role, pain point, next step, deal value, notes and last three interactions, plus **Call script** buttons that draft a discovery-call script for them.
* **Today's Calendar** (local time; recurring/multi-day events included, cancelled ones hidden; meetings with leads are tagged), **Due Follow-Ups** with each lead's **recommended next action** (and why) and **Followed up** / **They replied** / **Snooze 3d** buttons, **Stale Leads**, **Local Knowledge Excerpts**, **Open Tasks** (overdue highlighted).
* **Focus Now** — up to five active leads in the *Focus now* bucket, highest score (then deal value) first, each with its top reasons and recommended action. Empty until you qualify some leads.
* The same Focus section and the recommended actions are in the Markdown brief written by `deskpilot brief` and the morning timer.
* **Regenerate with Local LLM** (`POST /brief/llm`) — on failure, shows the error and the offline brief.
* **Queue Pending Draft** / **Queue Draft (LLM)** (`POST /brief/draft`) — queues one draft for the first due/stale lead without an unsent draft; otherwise explains why nothing was queued.

### `/crm` — Mini CRM

* Stage pills with counts; **Priority** pills (Focus now, Awaiting reply, Nurture, Deprioritise, Closed) with counts; **Search** (name, company, email, role, pain point, notes), **Offer** and **Campaign** filters (including *(No campaign)*), **View**: Leads or **Accounts** (grouped by company with open/won value and last contact).
* **Add Lead** (`POST /crm/leads`): name, company, role, LinkedIn URL, email, source, stage, offer, deal value, expected close, pain point, next step, next action date, notes. Errors (invalid date/email/URL, duplicates) show inline with HTTP 400; what you typed stays in the form, and a duplicate links to the existing lead. A deal value of `0` (e.g. a free pilot) is kept as 0.
* The table shows 100 leads per page, with **Previous** / **Next** links that keep your search, filters and sort order.
* **Sort** by clicking a column heading (ID/added, Contact, **Priority**, Value, Last Contact, Next Action, Stage); click again to reverse. Empty values always go last.
* Table: **Priority** (score and bucket; hover for the reasons; "? N unknown" when factors are not assessed), campaign, pain point and next step, value, last contact + touch count, next action (overdue in red), inline stage change, **Quick edit** (next action, value, next step, notes), delete.
* **Import Leads (CSV)** (`POST /crm/import`, ≤5 MB): LinkedIn *Connections.csv* or generic headers (`Name`/`First Name`+`Last Name`, `Company`, `Role`/`Title`/`Position`, `Email`, `LinkedIn URL`/`URL`, `Source`, `Stage`, `Offer`, `Deal Value`, `Expected Close Date`, `Pain Point`, `Next Step`, `Next Action Date`, `Notes`, `Campaign`, `Lost Reason`, and the fit factors `Company Fit` / `Problem Fit` / `Authority` / `Opportunity` as 0/1/2 or No/Partly/Strong). An optional **Campaign** box puts every row without a Campaign column into that campaign (created if new). Dry run is on by default and creates nothing, not even campaigns; the report lists created/duplicate/error rows.
* **Export CSV** (`GET /crm/export.csv`) — all fields, including campaign name, fit factors and lost reason; cells beginning with `= + - @` are prefixed with `'` so spreadsheets don't execute them.
* **Import from Calendar** (`GET/POST /crm/import/calendar`): lists external attendees of meetings in the last 30 / next 14 days (adjustable) who aren't leads yet; tick and import (default stage *Discovery*, source *Calendar*, next action = meeting date).

### `/crm/{id}` — Lead detail

* **Recommended next action** banner (red edge when urgent) with its reason and due date.
* Stage selector with a **Lost reason** box (required when moving to Lost).
* Summary (including **next step**, **campaign** and, for lost leads, the lost reason), **Log Activity** form (direction, channel, date, optional next follow-up, summary, **context**), **History** timeline with context badges, the lead's drafts, and the full **Edit Lead** form including **Campaign** (clearing a field removes its value).
* **Qualification** — score, bucket and reasons; four selectors (Unknown / No / Partly / Strong) with the question each one answers; computed engagement. **Save Qualification** updates the score and bucket.
* **Account Research** — **Research Account** builds a brief with your local LLM from the lead's record and last eight interactions plus up to five matching knowledge-base excerpts. Tick **Include web research** to also search the web for the **company name only** (needs `TAVILY_API_KEY`; the person's name, email and notes are never sent). The report separates:
  * **Facts**, each tagged with the sources it cites (`CRM`, `K1`…`K5` for knowledge base, `W1`…`W5` for web; hover a tag for the title and date);
  * **Hypotheses to verify** — inferences, plus any "fact" the model stated without a valid source (labelled as such);
  * **Questions to ask** and a suggested **angle**;
  * the full **Sources** list with file paths or links and dates.
  
  Reports are stored with the date and model, start as **unreviewed**, and can be marked **reviewed** or **rejected**, or deleted. If the LLM is off or unreachable, or returns something unreadable, a basic report is built from the CRM record and the questions for unknown factors, with a warning. The newest five reports are shown.
* **Draft a Message** — choose LinkedIn message, email, follow-up or call script; optionally include a snippet and extra instructions; tick or untick **Use local LLM**. The draft uses the lead's details, next step, last five interactions, your `memory.md` rules and matching knowledge-base excerpts, then waits on the Drafts page. If the LLM is unreachable, a plain template is used and a warning explains why.
* **Merge a Duplicate** — lists possible duplicates (same name, same first name at the same company, or same email user name). Merging moves the other lead's history and drafts here, fills empty fields, combines notes, keeps the earlier follow-up date and the more advanced stage (Lost never overrides an active stage), and deletes the other lead (restorable for 30 days).

### `/campaigns` — Campaigns

* **Results by Campaign**, with *(No campaign)* as the last row: leads; **contacted** (messaged at least once); **reply rate** (contacted leads that wrote back, shown as "50% (1 of 2)"); **qualified** (reached Discovery or in *Focus now*); **opportunities** (reached Proposal or later); **win rate** (won ÷ won + lost; open deals are not counted); won value; open pipeline. Click a campaign to see its leads in the CRM.
* **Edit** (name, channel, offer, start/end dates, notes) and **Delete** (leads are kept). **New Campaign** form; names are unique ignoring case, and the end date cannot be before the start.

### `/drafts` — Approval queue

* Status pills (`Pending Approval` default, `Approved`, `Sent`, `Rejected`, `All`), newest first, linked lead names.
* Pending: **Approve** / **Reject** · Approved: **Copy**, channel select + **Mark Sent** · Rejected: **Restore to Pending** · Unsent: **Edit text** · All: **Delete**.
* **Write a LinkedIn Post** — enter a topic (and optional instructions); the draft is grounded in your knowledge base and follows your `memory.md` guardrails.
* **Snippets** — save reusable text (your intro, a case-study line, a call to action); **Copy**, **Edit** or **Delete** them, or pick one in *Draft a Message* so the draft includes it.

### `/tasks` — Task planner

Add tasks (title, goal, due, priority); change status inline (Todo / In Progress / Waiting / Done); **Edit** title/goal/due/priority (blank clears goal or due date); **Mark Done**; delete; overdue dates highlighted.

### `/knowledge` — Knowledge base

* **Quick Search** over FTS5 with page citations; optional **Search Local + Web** (Tavily, cached 24 h in `query_cache`).
* **Add Watched Folder** registers the folder and starts a **background indexing job**; the page auto-refreshes while jobs run and shows each folder's latest job (done / failed with reason). The filesystem root and your whole home directory are refused.
* Only one folder is indexed at a time; if you add or re-index several, the others wait as **queued** and run in turn. Files that are symbolic links pointing **outside** the watched folder are skipped (and logged), so a link cannot pull private files into the index.
* **Re-index** detects changed files by SHA-256 and **prunes** entries for files deleted from a present folder. **Remove** stops tracking but keeps indexed content (useful for portable drives).

### `/ask` — Ask your library

A chat with your local LLM that answers from your own books, PDFs and notes.

* **How an answer is built:** DeskPilot finds the 10 best passages for your question (keyword search, plus meaning-based search when embeddings are on), at most 3 from any one document, and sends them to the model with the question and the last three exchanges of the conversation. The model must cite every point as `[1]`, `[2]`… and say plainly when your library doesn't cover something.
* **Sources:** under each answer, the cited passages are listed first (book title, page, and the full passage when expanded); click a `[n]` in the answer to jump to it. Passages that were found but not cited are listed separately.
* **Grounding badge:** *From your library* (every point cited), *Partly from your library* (citations plus general knowledge), *General knowledge* (nothing relevant in your library), or *Not covered*.
* **General knowledge:** ticked by default. The model may add what it knows from training in a final section headed *General knowledge (not from your library)*, so you can always tell the two apart. Untick it to get library-only answers.
* **Include web results:** needs `TAVILY_API_KEY`. Sends **only your question text** to the search service and adds the results as extra sources (`[W1]`…).
* **Conversations** are saved in the database and listed on the left; follow-up questions ("what about pricing?") use the previous question for context. **Delete** removes a conversation.
* **Speed:** a large local model takes about a minute per answer; the button shows *Thinking…* while it works.

**Turning on meaning-based search (recommended):** keyword search finds passages that use your words; meaning-based search also finds passages that say the same thing differently.

1. `ollama pull nomic-embed-text` (about 270 MB, downloaded once).
2. In `.env`: `DESKPILOT_EMBED_ENABLED=true` (the base URL and model defaults already point to Ollama).
3. `deskpilot embed --batch-size 64`. It shows progress and can be stopped and restarted; it continues where it left off. A large library takes hours the first time. Run it again after indexing new books (only new passages are processed).

### `/scorecard` — Sales scorecard

Window pills 7 / 14 / 30 / 90 days (`?days=1..365`).
* **Outcomes:** outreach sent vs. target (progress bar), reply rate (contacted leads who replied after your first outreach in the window), replies, discovery calls and proposals (leads entering those stages), won/lost, won value.
* **Open pipeline** by stage (count, value) and **Product vs Consulting** (open, value, contacted, won).
* **Weekly Trend** — the last 8 weeks: outreach (bar with your weekly target marker; green when met), replies, discovery calls, proposals, won and won value.
* **Conversion Funnel (all time)** — for each stage, how many leads ever **reached** it (from the audit log, so a lead that went Discovery → Lost still counts for Discovery) and the conversion to the next stage with its numbers, e.g. "50% (1 of 2)". Below it: **win rate** (won ÷ decided), **average won deal** (over won deals with a value), **average sales cycle** (days from added to first moved to Closed) and all-time won value.
* **Revenue by Source** — leads, win rate, won value and open pipeline per lead source (case-insensitive).
* **Lost Reasons** — how many deals were lost for each reason, plus those without one.
* **Stage entries** per stage, plus activity tables (new leads by stage, drafts by status/type, tasks by status).

---

## 5. CLI Reference

All commands load `.env` and accept `--db PATH`.

| Command | Description |
| :--- | :--- |
| `deskpilot init` | Create/migrate the database. |
| `deskpilot index FOLDERS... [--doc-type book\|web_pdf\|note]` | Incremental index; prunes deleted files in present folders; unmounted folders are skipped without pruning. |
| `deskpilot search QUERY [--top-k 5] [--doc-type ...]` | Local FTS5 (all words) first, then `query_cache`, then best partial matches, else miss. |
| `deskpilot embed [--batch-size 64]` | Build embeddings for passages that don't have one yet (resumable, prints progress). |
| `deskpilot ask [QUESTION] [--no-general] [--web] [-c ID] [--top-k 10]` | Ask your library; prints the answer, its grounding and the cited sources. Without a question it starts an interactive chat; `-c` continues a saved conversation. |
| `deskpilot brief [--save-draft] [--no-llm] [--as-of DATE] [--stale-days 5] [--ics PATH]... [--memory PATH]` | Morning Brief in Markdown; `--save-draft` queues at most one non-duplicate draft. |
| `deskpilot scorecard [--days 7] [--as-of DATE] [--weeks N] [--funnel]` | Outcomes, pipeline, offers, and activity tables; `--weeks 8` adds the weekly trend; `--funnel` adds the all-time funnel, revenue by source and lost reasons. |
| `deskpilot notify [--print] [--ics PATH]...` | Desktop notification (Linux `notify-send`, macOS) summarising follow-ups due, drafts to review, approved-but-unsent drafts, meetings (and how many are with leads), and overdue tasks; `--print` prints it instead. |
| `deskpilot serve [--host 127.0.0.1] [--port 8765] [--ics PATH]... [--memory PATH]` | Dashboard (warns if bound to all interfaces). |
| `deskpilot backup [--dir DIR] [--keep 30]` | Consistent online SQLite backup with integrity check; owner-only file; rotates old copies. `--dir` defaults to `DESKPILOT_BACKUP_DIR`, else `./backups`. |
| `deskpilot backup --status` | When the newest backup was made; exits with code 1 and a warning if none in the last 8 days. |
| `deskpilot restore FILE [--yes]` | Check a backup, take a safety copy of the current database (`pre-restore-*.db`), then restore. Stop the dashboard first. |
| `deskpilot export --out FILE.json` | Export everything (leads, activity, drafts, tasks, snippets, Ask conversations, folders, recycle bin, audit log) as one JSON file. |
| `deskpilot lead add --name TEXT [--company] [--role] [--email] [--linkedin-url] [--source] [--stage] [--offer Product\|Consulting] [--deal-value N] [--expected-close-date DATE] [--pain-point] [--next-action-date DATE] [--next-step TEXT] [--notes] [--campaign NAME]` | Add a lead (duplicates rejected; a new campaign name is created). |
| `deskpilot lead list [--stage] [--bucket focus] [--by-score]` | List leads with score and bucket (`--bucket` takes `focus`, `awaiting`, `nurture`, `deprioritise` or `closed`, any case). |
| `deskpilot lead show ID` | Lead fields, score with reasons and open questions, recommended next action, history with contexts, account reports. |
| `deskpilot lead qualify ID [--company 0-2] [--problem 0-2] [--authority 0-2] [--opportunity 0-2] [--clear FACTOR]...` | Set qualification factors and print the score, bucket and questions. |
| `deskpilot lead research ID [--web] [--no-llm]` | Build and print an account report (facts with sources, hypotheses, questions, angle). |
| `deskpilot lead review-report REPORT_ID [--status reviewed\|rejected\|unreviewed]` | Set a report's review status. |
| `deskpilot campaign add NAME [--channel] [--offer] [--start DATE] [--end DATE] [--notes]` / `campaign list` / `campaign delete ID [--yes]` | Manage campaigns; `list` prints the results table. |
| `deskpilot lead update ID [--field VALUE]... [--lost-reason TEXT] [--campaign NAME] [--clear FIELD]...` | Update fields; `--clear next_action_date`, `--clear campaign` etc. |
| `deskpilot lead touch ID [--direction outbound\|inbound] [--channel linkedin\|email\|call\|meeting\|other] [--summary] [--next-action-date DATE] [--context asked_for_demo\|asked_for_proposal\|asked_for_info\|interested\|deciding_later\|not_now\|not_interested\|referral\|meeting_held\|proposal_sent\|no_response]` | Log an interaction; without `--context` it is detected from the summary. |
| `deskpilot lead import FILE [--dry-run] [--source TEXT] [--campaign NAME]` | CSV import with report. |
| `deskpilot lead export [--out FILE]` | CSV export (stdout by default). |
| `deskpilot lead import-calendar [--days-back 30] [--days-ahead 14] [--stage Discovery] [--ics PATH]... [--yes]` | Meeting attendees → leads (asks before importing). |
| `deskpilot lead due [--as-of DATE]` | Due follow-ups. |
| `deskpilot lead delete ID [--yes]` | Delete a lead, its drafts, and touches (restorable for 30 days, then permanently deleted). |
| `deskpilot lead merge KEEP_ID OTHER_ID [--yes]` | Merge a duplicate lead into another. |
| `deskpilot draft list` / `review` | Pending drafts; interactive approve/reject/skip. |
| `deskpilot draft approve ID` / `reject ID` | Status changes (lifecycle enforced). |
| `deskpilot draft send ID [--channel ...]` | Mark an approved draft as sent; logs outreach and schedules follow-up. |
| `deskpilot draft delete ID [--yes]` | Delete a draft (restorable for 30 days, then permanently deleted). |
| `deskpilot draft new --lead ID [--type linkedin_dm\|email\|follow_up\|call_script] [--instructions TEXT] [--snippet ID] [--no-llm]` | Draft a message for one lead and queue it for review. |
| `deskpilot draft post --topic TEXT [--instructions TEXT] [--no-llm]` | Draft a LinkedIn post grounded in your knowledge base. |
| `deskpilot trash list` / `trash restore ID` | Show and restore recently deleted leads, drafts and tasks. |
| `deskpilot task add --title TEXT [--goal] [--due-date] [--priority] [--status]` / `list` / `delete` | Tasks. |

---

## 6. Automation

Reference `systemd --user` units (not bundled) for a daily brief and backup:

`~/.config/systemd/user/deskpilot-brief.service`:

```ini
[Unit]
Description=DeskPilot Daily Sales Morning Brief

[Service]
Type=oneshot
# New files (briefs, backups) readable by you only
UMask=0077
WorkingDirectory=/path/to/DeskPilot
ExecStart=/bin/sh -c 'mkdir -p briefs && .venv/bin/deskpilot backup && .venv/bin/deskpilot brief --no-llm --save-draft > "briefs/$(date +%%F).md"'
# Desktop popup with today's counts (the leading "-" means a failed popup never fails the job)
ExecStartPost=-.venv/bin/deskpilot notify
```

`~/.config/systemd/user/deskpilot-brief.timer`:

```ini
[Unit]
Description=Run DeskPilot Morning Brief daily

[Timer]
OnCalendar=*-*-* 07:30:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now deskpilot-brief.timer
systemctl --user list-timers deskpilot-brief.timer
```

Because `--save-draft` skips leads that already have an unsent draft, running it daily no longer piles up duplicates.

### Backups and restore

* **Weekly backup timer.** Run `deskpilot backup --dir /path/to/DeskPilot/backups --keep 30` from a `deskpilot-backup.service` + `.timer` pair (for example `OnCalendar=Sun *-*-* 08:00:00`), also with `UMask=0077`.
* **Is it working?** Every dashboard page shows "Last backup … (N days ago)" in the footer. It turns red, and the morning notification adds "⚠ no backup in 8+ days", when the newest backup is older than 8 days. `deskpilot backup --status` shows the same from the terminal.
* **Before every upgrade.** When a new DeskPilot version changes the database layout, it first copies your database to `data/deskpilot.pre-vX-to-vY-<time>.db`, verifies `PRAGMA integrity_check` on the copy (aborting if it fails), and keeps the newest 3. To undo an upgrade, restore that file.
* **Restoring.** Stop the dashboard, then `deskpilot restore backups/deskpilot-<date>.db`. DeskPilot checks the file, saves your current database as `pre-restore-<time>.db` in the backup folder, restores, and upgrades it if needed. Start the dashboard again.
* **Taking your data elsewhere.** **Export all (JSON)** on the CRM page, or `deskpilot export --out all.json`, gives you every record in one file. **Export CSV** gives just the leads table for a spreadsheet.
* **Encrypting off-machine backups.** Local backups are owner-only (`600` inside a `700` folder) plaintext SQLite files. Before copying a backup to cloud storage or a USB drive, encrypt it first:
  ```bash
  # Using age (recommended)
  age -p -o backups/deskpilot-latest.db.age backups/deskpilot-<date>.db
  # Decrypt later: age -d -o restored.db backups/deskpilot-latest.db.age

  # Or using gpg
  gpg --symmetric --cipher-algo AES256 backups/deskpilot-<date>.db
  ```
* **Optional hybrid semantic search.** Keyword search (SQLite FTS5) is the fast zero-dependency default. To add local vector similarity fused with FTS5 via Reciprocal Rank Fusion (RRF), point an OpenAI-compatible local `/embeddings` server (e.g., Ollama `nomic-embed-text`) at `DESKPILOT_EMBED_BASE_URL` / `DESKPILOT_EMBED_MODEL`, build vectors with `deskpilot embed`, and query with `deskpilot search --semantic "<query>"` (or set `DESKPILOT_EMBED_ENABLED=true`). If the embedding server is offline, search gracefully falls back to FTS5.

---

## 7. Data, Privacy & Audit Trail

### Tables

| Table | Purpose |
| :--- | :--- |
| `leads` | Contacts, stage, offer, deal value, expected close, pain point, follow-up dates, next step, notes, four fit factors (0–2), lost reason, campaign. |
| `campaigns` | Named outreach efforts (unique name, channel, offer, dates, notes). |
| `touches` | Interaction history (direction, channel, time, summary, context, linked draft). Deleted with the lead. |
| `account_reports` | AI account reports: summary, cited facts, hypotheses, questions, angle, sources with dates, model, whether web was used, review status. Deleted with the lead (restorable from Recently deleted with it). |
| `drafts` | Outreach/content drafts and citations. |
| `tasks` | Goals, titles, due dates, priority, status. |
| `documents`, `doc_chunks`, `doc_chunks_fts` | Indexed files, ~2,000-char chunks (250 overlap), FTS5 index. |
| `doc_embeddings` | Optional packed float32 local vector embeddings (`chunk_id` FK, `ON DELETE CASCADE`) for hybrid semantic + FTS5 search. |
| `query_cache` | Normalized web-search cache with TTL. |
| `ask_conversations`, `ask_messages` | Ask conversations; each answer stores its sources, grounding and model. Deleted together. |
| `watched_folders`, `index_jobs` | Knowledge folders and background indexing runs. |
| `audit_log` | Append-only log written in the same transaction as each change. |

### Audit actions

* Leads: `lead.add`, `lead.update` (changed fields only), `lead.update_stage` (every stage change, including auto-advance; carries the lost reason when moving to Lost), `lead.delete`, `lead.import`, `lead.merge`
* Touches: `touch.add` (includes the context)
* Campaigns: `campaign.add`, `campaign.update`, `campaign.delete`
* Account reports: `report.create`, `report.review`, `report.delete`
* Drafts: `draft.create`, `draft.update_status`, `draft.edit`, `draft.delete`
* Tasks: `task.add`, `task.update`, `task.update_status`, `task.delete`
* Snippets: `snippet.add`, `snippet.update`, `snippet.delete`
* Recycle bin: `trash.restore` (deletes store a snapshot in the `trash` table; it can be restored for 30 days, then it is permanently deleted)
* Knowledge: `folder.add`, `folder.delete`, `index.run`, `embeddings.index`
* Cache / web: `cache.save`, `search.web`
* Ask: `ask.answer`, `ask.delete`

### Timestamps and time zones

Timestamps are stored in UTC (ISO 8601). Every "which day" decision—due dates, stale age, scorecard windows, calendar days—uses your local timezone (`DESKPILOT_TIMEZONE` or the system zone).

### File permissions

The database, its folder, backups, exports and the timers' output are created readable by your user only (`600` files, `700` folders). If you copied an older database in by hand, `deskpilot init` tightens it.

### What the local model is allowed to see

Lead fields, notes, interaction history, calendar text, document excerpts and web results are passed to the model inside clearly marked `<untrusted-data>` blocks, and the model is told to treat them as information only. A note or PDF that says "ignore your instructions…" is therefore not obeyed. Only `memory.md` and what you type into a form are treated as instructions. Always read a draft before approving it.

**What leaves your machine:** nothing, unless you click **Search Local + Web** on the Knowledge page, tick **Include web research** on a lead, or tick **Include web results** on the Ask page. Lead research sends only the company name (plus the word "company"); Ask sends only your question text. Results are cached for 24 hours.

---

## 8. About the Author

DeskPilot was designed and built by **Natarajan Ramasamy**, a software engineer and systems architect with more than 30 years in IT, and the author of four hands-on books on local-first AI:

* *Enterprise AI Workflow Automation: Building Resilient Agentic Systems*
* *Building a Local AI Coding Agent: A Hands-On Guide to Building Autonomous, Offline Coding Agents*
* *Agentic AI — A Hands-On Guide: Building Production-Grade AI Agents from First Principles*
* *GraphRAG: Building an Intelligent Research Assistant with Knowledge Graphs*

[LinkedIn](https://www.linkedin.com/in/natarajan-ramasamy-7524a42/) · [Amazon author page](https://www.amazon.com/stores/author/B0H3T2MG83) · Full bio, book links and contact details: [About the Author](AUTHOR.md)

Found a bug or have an idea? Please open an issue on [GitHub](https://github.com/Natarajan-R/DeskPilot/issues).
