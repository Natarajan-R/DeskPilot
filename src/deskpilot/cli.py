"""DeskPilot command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from pydantic import ValidationError

load_dotenv(override=False)

from deskpilot.brief import DEFAULT_STALE_DAYS, generate_morning_brief
from deskpilot.backup import (
    STALE_BACKUP_DAYS,
    BackupError,
    check_backup_file,
    create_backup,
    export_all_json,
    last_backup_info,
    restore_backup,
)
from deskpilot.db import init_db, resolve_db_path, secure_file, to_local_date, today_local
from deskpilot.indexer import index_folders
from deskpilot.llm import LLMError
from deskpilot.models import (
    Campaign,
    DraftStatus,
    Lead,
    LeadStage,
    Task,
    TaskPriority,
    TaskStatus,
    TouchChannel,
    TouchDirection,
)
from deskpilot.research import generate_account_report, list_account_reports, set_report_status
from deskpilot.tools import (
    BUCKETS,
    resolve_bucket,
    CONTEXT_CHOICES,
    UNSET,
    add_campaign,
    campaign_metrics,
    compute_funnel,
    delete_campaign,
    find_campaign_by_name,
    format_funnel_markdown,
    qualify,
    qualify_leads,
    recommend_next_action,
    touch_profiles,
    compute_weekly_trend,
    format_trend_markdown,
    list_trash,
    merge_leads,
    restore_from_trash,
    InvalidDraftTransitionError,
    add_lead,
    export_leads_csv,
    find_calendar_lead_candidates,
    get_lead,
    import_calendar_leads,
    import_leads_csv,
    list_touches,
    record_touch,
    update_lead,
    add_task,
    compute_scorecard,
    delete_draft,
    delete_lead,
    delete_task,
    format_scorecard_markdown,
    list_due_followups,
    list_leads,
    list_pending_drafts,
    list_tasks,
    search_router,
    update_draft_status,
)

app = typer.Typer(help="DeskPilot local-first personal secretary and sales chief of staff.")
lead_app = typer.Typer(help="Manage Mini CRM leads.")
draft_app = typer.Typer(help="Inspect outreach and content drafts.")
task_app = typer.Typer(help="Manage tasks and goals.")

app.add_typer(lead_app, name="lead")
app.add_typer(draft_app, name="draft")
trash_app = typer.Typer(help="Restore recently deleted leads, drafts, and tasks (restorable for 30 days, then permanently deleted).")
app.add_typer(task_app, name="task")
app.add_typer(trash_app, name="trash")
campaign_app = typer.Typer(help="Campaigns: group leads by outreach effort and compare results.")
app.add_typer(campaign_app, name="campaign")


def _campaign_id_for(name: str | None, db: Path | None) -> int | None:
    """Resolve --campaign NAME to an id (creating the campaign if it does not exist yet)."""
    if name is None or not name.strip():
        return None
    existing = find_campaign_by_name(name, db_path=db)
    if existing is not None:
        return existing.id
    created = add_campaign(Campaign(name=name.strip()), db_path=db)
    typer.echo(f"Created campaign #{created.id} {created.name}")
    return created.id

DbOption = Annotated[
    Path | None,
    typer.Option("--db", help="Path to SQLite database file (defaults to data/deskpilot.db)."),
]


@app.command()
def init(db: DbOption = None) -> None:
    """Initialize the local SQLite database idempotently."""
    target = init_db(db)
    typer.echo(f"Initialized database at {target}")


@app.command()
def index(
    folders: Annotated[
        list[Path],
        typer.Argument(help="One or more allowlisted folders to index recursively."),
    ],
    doc_type: Annotated[
        str | None,
        typer.Option("--doc-type", help="Override document type: book, web_pdf, or note."),
    ] = None,
    db: DbOption = None,
) -> None:
    """Incrementally index PDF, EPUB, Markdown, and text files inside one or more folders."""
    try:
        summary = index_folders(folders, doc_type=doc_type, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for missing in summary.missing_folders:
        typer.echo(f"Warning: folder unavailable, skipping (existing records kept): {missing}")

    typer.echo(
        f"Indexed: {summary.indexed} | Updated: {summary.updated} | "
        f"Skipped: {summary.skipped} | Removed: {summary.removed} | Chunks: {summary.chunks_written}"
    )
    if summary.zero_text_pdfs:
        typer.echo(f"Zero-text PDFs ({len(summary.zero_text_pdfs)}):")
        for pdf_path in summary.zero_text_pdfs:
            typer.echo(f"  - {pdf_path}")
    if summary.skipped_errors:
        typer.echo(f"Skipped errors ({len(summary.skipped_errors)}):")
        for err in summary.skipped_errors:
            typer.echo(f"  - {err.file_path}: {err.reason}")


@app.command()
def embed(
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, help="Number of chunks to embed per request."),
    ] = 32,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-embed all chunks even if already stored for this model."),
    ] = False,
    db: DbOption = None,
) -> None:
    """Build optional local vector embeddings for hybrid semantic search."""
    import time

    from deskpilot.embeddings import EmbeddingError, index_embeddings

    started = time.monotonic()
    last_report = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - last_report[0] < 30:
            return
        last_report[0] = now
        rate = done / max(now - started, 1e-6)
        eta_min = (total - done) / rate / 60 if rate > 0 else 0.0
        typer.echo(f"  {done}/{total} ({done * 100 // max(total, 1)}%) · {rate:.0f}/s · ~{eta_min:.0f} min left", err=True)

    try:
        summary = index_embeddings(batch_size=batch_size, force=force, db_path=db, on_progress=progress)
    except (EmbeddingError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Model: {summary.model} | Embedded: {summary.embedded} | "
        f"Skipped: {summary.skipped} | Dims: {summary.dims or 'n/a'}"
    )


@app.command()
def ask(
    question: Annotated[
        str | None, typer.Argument(help="Your question. Leave out to start an interactive session.")
    ] = None,
    no_general: Annotated[
        bool, typer.Option("--no-general", help="Answer only from your library, never from the model's own knowledge.")
    ] = False,
    web: Annotated[bool, typer.Option("--web", help="Also search the web (needs TAVILY_API_KEY).")] = False,
    conversation: Annotated[
        int | None, typer.Option("--conversation", "-c", help="Continue a saved conversation by its number.")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=30, help="Passages to give the model.")] = 10,
    db: DbOption = None,
) -> None:
    """Ask your library: answers from your books with citations (saved, local only)."""
    from deskpilot.ask import ask as ask_library
    from deskpilot.db import init_db

    init_db(db)

    def answer_one(text: str, conv_id: int | None) -> int:
        typer.echo("Thinking…", err=True)
        try:
            result = ask_library(
                text, conversation_id=conv_id, allow_general=not no_general, include_web=web, top_k=top_k, db_path=db
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        labels = {
            "library": "From your library",
            "partial": "Your library + general knowledge",
            "general": "General knowledge (not from your library)",
            "none": "Not covered by your library",
            "error": "Model error",
        }
        typer.echo(f"\n[{labels[result.grounding]}]\n")
        typer.echo(result.answer)
        cited = [s for s in result.sources if s.cited]
        if cited:
            typer.echo("\nSources:")
            for source in cited:
                where = source.url if source.kind == "web" else source.label
                typer.echo(f"  [{source.ref}] {where}")
        elif result.grounding == "error" and result.sources:
            typer.echo("\nMost relevant passages:")
            for source in result.sources[:5]:
                typer.echo(f"  [{source.ref}] {source.label}")
        if result.warning:
            typer.echo(f"\nNote: {result.warning}", err=True)
        typer.echo(f"\n(conversation {result.conversation_id})", err=True)
        return result.conversation_id

    if question:
        answer_one(question, conversation)
        return

    typer.echo("Ask your library. Empty line or 'exit' to quit.", err=True)
    conv_id = conversation
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("", err=True)
            break
        if not text or text.lower() in ("exit", "quit"):
            break
        conv_id = answer_one(text, conv_id)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    top_k: Annotated[int, typer.Option("--top-k", min=1, help="Max local hits to return.")] = 5,
    doc_type: Annotated[
        str | None,
        typer.Option("--doc-type", help="Filter local results: book, web_pdf, or note."),
    ] = None,
    semantic: Annotated[
        bool,
        typer.Option(
            "--semantic",
            help="Fuse local vector embeddings with FTS5 using Reciprocal Rank Fusion (opt-in).",
        ),
    ] = False,
    db: DbOption = None,
) -> None:
    """Search local indexed documents first, then fall back to query cache."""
    from deskpilot.embeddings import embed_enabled

    try:
        result = search_router(
            query,
            top_k=top_k,
            doc_type=doc_type,
            semantic=semantic or embed_enabled(),
            db_path=db,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if result.source == "local":
        typer.echo(f"Source: local ({len(result.local_results)} hit(s))")
        for hit in result.local_results:
            label = hit.title or Path(hit.file_path).name
            page = f" p.{hit.page_number}" if hit.page_number is not None else ""
            typer.echo(f"[{hit.score:.4f}] {label}{page} ({hit.file_path})")
            typer.echo(f"  {hit.snippet}")
        return

    if result.source == "cache" and result.cache_entry is not None:
        entry = result.cache_entry
        typer.echo(f"Source: cache (cached at {entry.created_at}, ttl={entry.ttl_days}d)")
        typer.echo(entry.summary)
        if entry.sources_json:
            typer.echo(f"Sources: {entry.sources_json}")
        return

    typer.echo("Source: miss (no local or cached results found).")


@lead_app.command("add")
def lead_add(
    name: Annotated[str, typer.Option("--name", help="Contact full name.")],
    company: Annotated[str | None, typer.Option("--company")] = None,
    role: Annotated[str | None, typer.Option("--role")] = None,
    email: Annotated[str | None, typer.Option("--email")] = None,
    linkedin_url: Annotated[str | None, typer.Option("--linkedin-url")] = None,
    source: Annotated[str | None, typer.Option("--source")] = None,
    stage: Annotated[str, typer.Option("--stage")] = LeadStage.CONNECTED.value,
    pain_point: Annotated[str | None, typer.Option("--pain-point")] = None,
    next_action_date: Annotated[
        str | None,
        typer.Option("--next-action-date", help="ISO date YYYY-MM-DD."),
    ] = None,
    notes: Annotated[str | None, typer.Option("--notes")] = None,
    offer: Annotated[str | None, typer.Option("--offer", help="Product or Consulting.")] = None,
    deal_value: Annotated[float | None, typer.Option("--deal-value", min=0)] = None,
    expected_close_date: Annotated[
        str | None, typer.Option("--expected-close-date", help="ISO date YYYY-MM-DD.")
    ] = None,
    next_step: Annotated[str | None, typer.Option("--next-step", help="What to do next, e.g. 'send case study'.")] = None,
    campaign: Annotated[str | None, typer.Option("--campaign", help="Campaign name (created if new).")] = None,
    db: DbOption = None,
) -> None:
    """Add a new lead to the Mini CRM (duplicates by email/LinkedIn/name+company are rejected)."""
    try:
        campaign_id = _campaign_id_for(campaign, db)
        lead = Lead(
            campaign_id=campaign_id,
            offer=offer,  # type: ignore[arg-type]
            deal_value=deal_value,
            expected_close_date=expected_close_date,
            name=name,
            company=company,
            role=role,
            email=email,
            linkedin_url=linkedin_url,
            source=source,
            stage=stage,  # type: ignore[arg-type]
            pain_point=pain_point,
            next_action_date=next_action_date,
            next_step=next_step,
            notes=notes,
        )
        saved = add_lead(lead, db_path=db)
    except (ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Added lead #{saved.id}: {saved.name} [{saved.stage.value}]")


@lead_app.command("list")
def lead_list(
    stage: Annotated[str | None, typer.Option("--stage", help="Filter by stage.")] = None,
    bucket: Annotated[
        str | None, typer.Option("--bucket", help="Focus now, Awaiting reply, Nurture, Deprioritise or Closed.")
    ] = None,
    by_score: Annotated[bool, typer.Option("--by-score", help="Highest priority score first.")] = False,
    db: DbOption = None,
) -> None:
    """List leads in the Mini CRM with their priority score and bucket."""
    if bucket is not None:
        resolved = resolve_bucket(bucket)
        if resolved is None:
            typer.echo(f"Error: --bucket must be one of: {', '.join(BUCKETS)}", err=True)
            raise typer.Exit(code=1)
        bucket = resolved
    try:
        leads = list_leads(stage=stage, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    qualifications = qualify_leads(leads, db_path=db)
    if bucket:
        leads = [lead for lead in leads if qualifications[lead.id].bucket == bucket]
    if by_score:
        leads.sort(key=lambda lead: (-qualifications[lead.id].score, -(lead.deal_value or 0)))

    if not leads:
        typer.echo("No leads found.")
        return

    for item in leads:
        q = qualifications[item.id]
        company = f" ({item.company})" if item.company else ""
        due = f" | next: {item.next_action_date}" if item.next_action_date else ""
        value = f" | value: {item.deal_value:,.0f}" if item.deal_value is not None else ""
        typer.echo(f"#{item.id} {item.name}{company} | {item.stage.value} | {q.score} {q.bucket}{due}{value}")


@lead_app.command("show")
def lead_show(
    lead_id: Annotated[int, typer.Argument(help="Lead ID.")],
    db: DbOption = None,
) -> None:
    """Show one lead with its interaction history."""
    try:
        lead = get_lead(lead_id, db_path=db)
    except LookupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for key, value in lead.model_dump(mode="json").items():
        if value not in (None, ""):
            typer.echo(f"{key:>20}: {value}")
    profile = touch_profiles(db_path=db).get(lead_id)
    q = qualify(lead, profile)
    rec = recommend_next_action(lead, profile, today_local())
    typer.echo(f"\nPriority: {q.score}/100 — {q.bucket}")
    for reason in q.reasons:
        typer.echo(f"  - {reason}")
    if q.questions:
        typer.echo("  To find out: " + " | ".join(q.questions))
    typer.echo(f"\nRecommended next action: {rec.action}\n  why: {rec.reason}" + (f" (due {rec.due})" if rec.due else ""))
    touches = list_touches(lead_id, db_path=db)
    typer.echo(f"\nHistory ({len(touches)}):")
    for t in touches:
        arrow = "-> sent" if t.direction == TouchDirection.OUTBOUND else "<- received"
        summary = f": {t.summary}" if t.summary else ""
        ctx = f" [{t.context.value}]" if t.context else ""
        typer.echo(f"  {to_local_date(t.occurred_at)} {arrow} via {t.channel.value}{ctx}{summary}")
    reports = list_account_reports(lead_id, db_path=db)
    if reports:
        typer.echo(f"\nAccount reports ({len(reports)}): " + ", ".join(f"#{r.id} {r.status.value} {r.created_at[:10]}" for r in reports))


@lead_app.command("update")
def lead_update(
    lead_id: Annotated[int, typer.Argument(help="Lead ID.")],
    name: Annotated[str | None, typer.Option("--name")] = None,
    company: Annotated[str | None, typer.Option("--company")] = None,
    role: Annotated[str | None, typer.Option("--role")] = None,
    email: Annotated[str | None, typer.Option("--email")] = None,
    linkedin_url: Annotated[str | None, typer.Option("--linkedin-url")] = None,
    source: Annotated[str | None, typer.Option("--source")] = None,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    offer: Annotated[str | None, typer.Option("--offer")] = None,
    deal_value: Annotated[float | None, typer.Option("--deal-value", min=0)] = None,
    expected_close_date: Annotated[str | None, typer.Option("--expected-close-date")] = None,
    pain_point: Annotated[str | None, typer.Option("--pain-point")] = None,
    next_action_date: Annotated[str | None, typer.Option("--next-action-date")] = None,
    notes: Annotated[str | None, typer.Option("--notes")] = None,
    next_step: Annotated[str | None, typer.Option("--next-step")] = None,
    lost_reason: Annotated[str | None, typer.Option("--lost-reason", help="Why the deal was lost (with --stage Lost).")] = None,
    campaign: Annotated[str | None, typer.Option("--campaign", help="Campaign name (created if new).")] = None,
    clear: Annotated[
        list[str] | None,
        typer.Option("--clear", help="Field to clear (repeatable), e.g. --clear next_action_date."),
    ] = None,
    db: DbOption = None,
) -> None:
    """Update lead fields; unspecified fields are kept, --clear removes a value."""
    values = {
        "name": name,
        "company": company,
        "role": role,
        "email": email,
        "linkedin_url": linkedin_url,
        "source": source,
        "stage": stage,
        "offer": offer,
        "deal_value": deal_value,
        "expected_close_date": expected_close_date,
        "pain_point": pain_point,
        "next_action_date": next_action_date,
        "notes": notes,
        "next_step": next_step,
        "lost_reason": lost_reason,
    }
    kwargs = {key: (value if value is not None else UNSET) for key, value in values.items()}
    kwargs["campaign_id"] = UNSET
    if campaign is not None:
        kwargs["campaign_id"] = _campaign_id_for(campaign, db)
    for field in clear or []:
        if field == "campaign":
            field = "campaign_id"
        if field not in kwargs or field in ("name", "stage"):
            typer.echo(f"Error: cannot clear field {field!r}", err=True)
            raise typer.Exit(code=1)
        kwargs[field] = None
    try:
        updated = update_lead(lead_id, db_path=db, **kwargs)
    except (ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Updated lead #{updated.id}: {updated.name} [{updated.stage.value}]")


@lead_app.command("touch")
def lead_touch(
    lead_id: Annotated[int, typer.Argument(help="Lead ID.")],
    direction: Annotated[
        str, typer.Option("--direction", help="outbound (you reached out) or inbound (they replied).")
    ] = TouchDirection.OUTBOUND.value,
    channel: Annotated[
        str, typer.Option("--channel", help="linkedin, email, call, meeting, or other.")
    ] = TouchChannel.LINKEDIN.value,
    summary: Annotated[str | None, typer.Option("--summary")] = None,
    next_action_date: Annotated[
        str | None, typer.Option("--next-action-date", help="Override the automatic follow-up date.")
    ] = None,
    context: Annotated[
        str | None,
        typer.Option(
            "--context",
            help="What it was about (sets timing): " + ", ".join(value for value, _ in CONTEXT_CHOICES)
            + ". Omit to detect from --summary.",
        ),
    ] = None,
    db: DbOption = None,
) -> None:
    """Log an interaction; updates last contact, next follow-up, and Connected->Replied."""
    try:
        touch = record_touch(
            lead_id,
            direction=direction,
            channel=channel,
            summary=summary,
            next_action_date=next_action_date if next_action_date else UNSET,
            context=context,
            db_path=db,
        )
        lead = get_lead(lead_id, db_path=db)
    except (ValidationError, ValueError, LookupError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Logged {direction} {channel} touch for #{lead.id} {lead.name} "
        f"[{lead.stage.value}] | next: {lead.next_action_date or 'not set'}"
        + (f" | context: {touch.context.value}" if touch.context else "")
        + (f" | next step: {lead.next_step}" if lead.next_step else "")
    )


@lead_app.command("import")
def lead_import(
    csv_file: Annotated[Path, typer.Argument(help="CSV file (generic or LinkedIn Connections.csv).")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview without saving.")] = False,
    source: Annotated[str | None, typer.Option("--source", help="Default source for rows.")] = None,
    campaign: Annotated[
        str | None, typer.Option("--campaign", help="Campaign for rows without a Campaign column (created if new).")
    ] = None,
    db: DbOption = None,
) -> None:
    """Import leads from CSV, skipping duplicates and reporting row errors."""
    try:
        text = csv_file.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = csv_file.read_text(encoding="latin-1")
    except OSError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    report = import_leads_csv(text, dry_run=dry_run, default_source=source, campaign=campaign, db_path=db)
    verb = "Would create" if dry_run else "Created"
    typer.echo(
        f"Format: {report.detected_format} | Rows: {report.total_rows} | {verb}: {report.would_create} | "
        f"Duplicates: {len(report.duplicates)} | Errors: {len(report.errors)}"
    )
    for item in report.errors:
        typer.echo(f"  error row {item.row} ({item.name or '?'}): {item.reason}")
    for item in report.duplicates:
        typer.echo(f"  duplicate row {item.row} ({item.name or '?'}): {item.reason}")


@lead_app.command("export")
def lead_export(
    out: Annotated[Path | None, typer.Option("--out", help="Write to file instead of stdout.")] = None,
    db: DbOption = None,
) -> None:
    """Export all leads to CSV (spreadsheet formula-safe)."""
    content = export_leads_csv(db_path=db)
    if out is None:
        typer.echo(content, nl=False)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    typer.echo(f"Exported leads to {out}")


@lead_app.command("import-calendar")
def lead_import_calendar(
    days_back: Annotated[int, typer.Option("--days-back", min=0)] = 30,
    days_ahead: Annotated[int, typer.Option("--days-ahead", min=0)] = 14,
    stage: Annotated[str, typer.Option("--stage")] = LeadStage.DISCOVERY.value,
    ics: Annotated[list[Path] | None, typer.Option("--ics", help="Path to .ics file (repeatable).")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Import all candidates without prompting.")] = False,
    db: DbOption = None,
) -> None:
    """Create leads from external meeting attendees (e.g. Cal.com bookings) not yet in the CRM."""
    candidates = find_calendar_lead_candidates(
        days_back=days_back, days_ahead=days_ahead, ics_paths=ics, db_path=db
    )
    if not candidates:
        typer.echo("No new external attendees found.")
        return
    for c in candidates:
        typer.echo(f"  {c.event_date} | {c.name} <{c.email}> | {c.company or '-'} | {c.event_summary}")
    if not yes and not typer.confirm(f"Import {len(candidates)} lead(s) as '{stage}'?"):
        typer.echo("Aborted.")
        raise typer.Exit(code=0)
    try:
        report = import_calendar_leads(candidates, stage=stage, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Imported {len(report.created)} lead(s); duplicates {len(report.duplicates)}; errors {len(report.errors)}.")


@lead_app.command("due")
def lead_due(
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Cutoff ISO date YYYY-MM-DD (defaults to today)."),
    ] = None,
    db: DbOption = None,
) -> None:
    """List active leads with follow-ups due on or before the cutoff date."""
    try:
        due_leads = list_due_followups(as_of=as_of, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not due_leads:
        typer.echo("No due follow-ups.")
        return

    for item in due_leads:
        company = f" ({item.company})" if item.company else ""
        typer.echo(f"#{item.id} {item.name}{company} | {item.stage.value} | due: {item.next_action_date}")


@lead_app.command("delete")
def lead_delete(
    lead_id: Annotated[int, typer.Argument(help="ID of the lead to delete.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation prompt.")] = False,
    db: DbOption = None,
) -> None:
    """Delete a lead and any associated drafts."""
    if not yes and not typer.confirm(f"Delete lead #{lead_id} and its drafts? It can be restored with 'deskpilot trash restore' for 30 days, then it is permanently deleted."):
        typer.echo("Aborted.")
        raise typer.Exit(code=0)
    try:
        removed_drafts = delete_lead(lead_id, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Deleted lead #{lead_id} (removed {removed_drafts} associated draft(s)).")


@app.command()
def brief(
    save_draft: Annotated[
        bool,
        typer.Option("--save-draft", help="Queue 1 outreach/follow-up draft as Pending Approval."),
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Print the deterministic brief without calling a local LLM."),
    ] = False,
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Cutoff ISO date YYYY-MM-DD (defaults to today)."),
    ] = None,
    stale_days: Annotated[
        int,
        typer.Option("--stale-days", min=0, help="Days without contact before a lead is stale."),
    ] = DEFAULT_STALE_DAYS,
    ics: Annotated[
        list[Path] | None,
        typer.Option("--ics", help="Path to local .ics calendar file (repeatable)."),
    ] = None,
    memory_path: Annotated[
        Path | None,
        typer.Option("--memory", help="Path to memory.md (defaults to ./memory.md)."),
    ] = None,
    db: DbOption = None,
) -> None:
    """Generate the Daily Sales Morning Brief."""
    try:
        result = generate_morning_brief(
            as_of=as_of,
            stale_days=stale_days,
            save_draft=save_draft,
            use_llm=not no_llm,
            ics_paths=ics,
            memory_path=memory_path,
            db_path=db,
        )
    except LLMError as exc:
        typer.echo(f"Error: {exc}\nTip: run with --no-llm for the offline brief.", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(result.markdown)
    if save_draft and result.saved_draft is None and result.draft_skipped_reason:
        typer.echo("")
        typer.echo(f"No draft queued: {result.draft_skipped_reason}")
    if result.saved_draft is not None:
        typer.echo("")
        typer.echo(
            f"Saved draft #{result.saved_draft.id} "
            f"[{result.saved_draft.draft_type.value}] as {result.saved_draft.status.value}."
        )


@app.command()
def scorecard(
    days: Annotated[int, typer.Option("--days", min=1, help="Rolling window in days.")] = 7,
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Window end ISO date YYYY-MM-DD (defaults to today)."),
    ] = None,
    weeks: Annotated[int, typer.Option("--weeks", min=0, help="Also show a week-by-week trend (0 = off).")] = 0,
    funnel: Annotated[
        bool, typer.Option("--funnel", help="Also show the all-time funnel, revenue by source and lost reasons.")
    ] = False,
    db: DbOption = None,
) -> None:
    """Print a rolling N-day sales scorecard summary table (optionally with a weekly trend)."""
    try:
        summary = compute_scorecard(days=days, as_of=as_of, db_path=db)
        trend = compute_weekly_trend(weeks, as_of=as_of, db_path=db) if weeks else []
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(format_scorecard_markdown(summary))
    if trend:
        typer.echo("\n" + format_trend_markdown(trend))
    if funnel:
        typer.echo("\n" + format_funnel_markdown(compute_funnel(db_path=db)))


@app.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address (defaults to localhost 127.0.0.1)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Port for the local web dashboard."),
    ] = 8765,
    db: DbOption = None,
    ics: Annotated[
        list[Path] | None,
        typer.Option("--ics", help="Path to local .ics calendar file (repeatable)."),
    ] = None,
    memory_path: Annotated[
        Path | None,
        typer.Option("--memory", help="Path to memory.md (defaults to ./memory.md)."),
    ] = None,
) -> None:
    """Launch the local web dashboard (localhost only by default)."""
    try:
        import uvicorn

        from deskpilot.web import create_app
    except ImportError as exc:
        typer.echo(
            "Error: web dependencies are not installed. "
            'Run: pip install -e ".[web]"',
            err=True,
        )
        raise typer.Exit(code=1) from exc

    from deskpilot.web.app import resolve_allowed_hosts

    if host in ("0.0.0.0", "::"):
        typer.echo(
            "Warning: binding to all interfaces exposes your CRM to the network. "
            "Set DESKPILOT_ALLOWED_HOSTS to the hostnames you will use.",
            err=True,
        )
    init_db(db)
    web_app = create_app(
        db_path=db,
        ics_paths=ics,
        memory_path=memory_path,
        allowed_hosts=resolve_allowed_hosts([host]),
    )
    typer.echo(f"DeskPilot dashboard listening at http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port)


@app.command()
def backup(
    out_dir: Annotated[
        Path | None,
        typer.Option("--dir", help="Backup directory (default: $DESKPILOT_BACKUP_DIR or ./backups)."),
    ] = None,
    keep: Annotated[int, typer.Option("--keep", min=1, help="Keep the newest N backups.")] = 30,
    status: Annotated[bool, typer.Option("--status", help="Only show when the last backup was made.")] = False,
    db: DbOption = None,
) -> None:
    """Create a consistent online backup of the SQLite database (safe while the app runs)."""
    if status:
        info = last_backup_info(out_dir)
        typer.echo(f"{info.describe()} · {info.count} backup(s) in {info.directory}")
        if info.last_path:
            typer.echo(f"Newest: {info.last_path}")
        if info.stale:
            typer.echo(
                f"Warning: no backup in the last {STALE_BACKUP_DAYS} days. Run 'deskpilot backup'.", err=True
            )
            raise typer.Exit(code=1)
        return
    try:
        target = create_backup(db_path=db, out_dir=out_dir, keep=keep)
    except BackupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Backup written to {target} (integrity ok, owner-only; keeping newest {keep}).")


@app.command()
def restore(
    backup_file: Annotated[Path, typer.Argument(help="Backup .db file to restore.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    db: DbOption = None,
) -> None:
    """Replace the current database with a backup (a safety copy is taken first).

    Stop the dashboard before restoring, then start it again afterwards.
    """
    try:
        version = check_backup_file(backup_file)
    except BackupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{backup_file}: integrity ok, schema version {version}.")
    if not yes:
        typer.confirm(
            "Replace the current database with this backup? Stop the dashboard first.", abort=True
        )
    try:
        safety = restore_backup(backup_file, db_path=db)
    except BackupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if safety:
        typer.echo(f"Safety copy of the previous database: {safety}")
    typer.echo(f"Restored {backup_file} into {resolve_db_path(db)}. Restart the dashboard if it is running.")


@app.command("export")
def export_all(
    out: Annotated[Path, typer.Option("--out", "-o", help="Write the JSON export to this file.")],
    db: DbOption = None,
) -> None:
    """Export all business data (leads, activity, drafts, tasks, campaigns...) as one JSON file."""
    data = export_all_json(db_path=db)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    secure_file(out)
    summary = ", ".join(f"{name} {count}" for name, count in data["counts"].items())
    typer.echo(f"Exported to {out} ({summary}).")


def _format_citations(citations_json: str | None) -> list[str]:
    if not citations_json:
        return []
    try:
        items = json.loads(citations_json)
    except json.JSONDecodeError:
        return [citations_json]
    if not isinstance(items, list):
        return [str(items)]

    lines: list[str] = []
    for item in items:
        if isinstance(item, dict):
            label = item.get("title") or Path(str(item.get("file_path", "unknown"))).name
            page = f" p.{item['page_number']}" if item.get("page_number") is not None else ""
            lines.append(f"  - {label}{page} ({item.get('file_path', '')})")
        else:
            lines.append(f"  - {item}")
    return lines


@draft_app.command("list")
def draft_list(db: DbOption = None) -> None:
    """List drafts currently pending approval."""
    drafts = list_pending_drafts(db_path=db)
    if not drafts:
        typer.echo("No pending drafts.")
        return

    for item in drafts:
        lead_ref = f"lead #{item.lead_id}" if item.lead_id is not None else "general"
        subject = f" | {item.subject}" if item.subject else ""
        typer.echo(f"#{item.id} [{item.draft_type.value}] ({lead_ref}) | {item.status.value}{subject}")


@draft_app.command("approve")
def draft_approve(
    draft_id: Annotated[int, typer.Argument(help="ID of the draft to approve.")],
    db: DbOption = None,
) -> None:
    """Approve a draft by ID."""
    try:
        updated = update_draft_status(draft_id, DraftStatus.APPROVED, db_path=db)
    except (LookupError, InvalidDraftTransitionError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Draft #{updated.id} updated to {updated.status.value}.")


@draft_app.command("reject")
def draft_reject(
    draft_id: Annotated[int, typer.Argument(help="ID of the draft to reject.")],
    db: DbOption = None,
) -> None:
    """Reject a draft by ID."""
    try:
        updated = update_draft_status(draft_id, DraftStatus.REJECTED, db_path=db)
    except (LookupError, InvalidDraftTransitionError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Draft #{updated.id} updated to {updated.status.value}.")


@draft_app.command("send")
def draft_send(
    draft_id: Annotated[int, typer.Argument(help="ID of the approved draft you sent manually.")],
    channel: Annotated[
        str | None, typer.Option("--channel", help="linkedin, email, call, meeting, or other.")
    ] = None,
    db: DbOption = None,
) -> None:
    """Mark an Approved draft as Sent (logs outreach on the lead and schedules the follow-up)."""
    try:
        updated = update_draft_status(draft_id, DraftStatus.SENT, channel=channel, db_path=db)
    except (LookupError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    message = f"Draft #{updated.id} updated to {updated.status.value}."
    if updated.lead_id is not None:
        lead = get_lead(updated.lead_id, db_path=db)
        message += f" Next follow-up for {lead.name}: {lead.next_action_date or 'not set'}."
    typer.echo(message)


@draft_app.command("delete")
def draft_delete(
    draft_id: Annotated[int, typer.Argument(help="ID of the draft to delete.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation prompt.")] = False,
    db: DbOption = None,
) -> None:
    """Delete a draft by ID."""
    if not yes and not typer.confirm(f"Delete draft #{draft_id}? It can be restored with 'deskpilot trash restore' for 30 days, then it is permanently deleted."):
        typer.echo("Aborted.")
        raise typer.Exit(code=0)
    try:
        delete_draft(draft_id, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Deleted draft #{draft_id}.")


@draft_app.command("review")
def draft_review(db: DbOption = None) -> None:
    """Interactively review Pending Approval drafts one by one."""
    pending = list_pending_drafts(db_path=db)
    if not pending:
        typer.echo("No pending drafts.")
        return

    for item in pending:
        lead_ref = f"lead #{item.lead_id}" if item.lead_id is not None else "general"
        typer.echo("=" * 60)
        typer.echo(f"Draft #{item.id} [{item.draft_type.value}] ({lead_ref}) | {item.status.value}")
        if item.subject:
            typer.echo(f"Subject: {item.subject}")
        typer.echo("-" * 60)
        typer.echo(item.body)
        citation_lines = _format_citations(item.citations_json)
        if citation_lines:
            typer.echo("-" * 60)
            typer.echo("Citations:")
            for line in citation_lines:
                typer.echo(line)
        typer.echo("-" * 60)

        while True:
            choice = typer.prompt("[a]pprove / [r]eject / [s]kip").strip().lower()
            if choice in ("a", "approve"):
                updated = update_draft_status(item.id, DraftStatus.APPROVED, db_path=db)  # type: ignore[arg-type]
                typer.echo(f"Draft #{updated.id} -> {updated.status.value}")
                break
            if choice in ("r", "reject"):
                updated = update_draft_status(item.id, DraftStatus.REJECTED, db_path=db)  # type: ignore[arg-type]
                typer.echo(f"Draft #{updated.id} -> {updated.status.value}")
                break
            if choice in ("s", "skip"):
                typer.echo(f"Draft #{item.id} skipped (remains {item.status.value}).")
                break
            typer.echo("Please enter 'a', 'r', or 's'.")


@task_app.command("add")
def task_add(
    title: Annotated[str, typer.Option("--title", help="Task title.")],
    goal: Annotated[str | None, typer.Option("--goal")] = None,
    due_date: Annotated[
        str | None,
        typer.Option("--due-date", help="ISO date YYYY-MM-DD."),
    ] = None,
    priority: Annotated[str, typer.Option("--priority")] = TaskPriority.MEDIUM.value,
    status: Annotated[str, typer.Option("--status")] = TaskStatus.TODO.value,
    db: DbOption = None,
) -> None:
    """Add a new task."""
    try:
        task = Task(
            title=title,
            goal=goal,
            due_date=due_date,
            priority=priority,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
        )
        saved = add_task(task, db_path=db)
    except (ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Added task #{saved.id}: {saved.title} [{saved.status.value}]")


@task_app.command("list")
def task_list(
    status: Annotated[str | None, typer.Option("--status", help="Filter by status.")] = None,
    goal: Annotated[str | None, typer.Option("--goal", help="Filter by goal.")] = None,
    db: DbOption = None,
) -> None:
    """List tasks."""
    try:
        tasks = list_tasks(status=status, goal=goal, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not tasks:
        typer.echo("No tasks found.")
        return

    for item in tasks:
        goal_part = f" | goal: {item.goal}" if item.goal else ""
        due_part = f" | due: {item.due_date}" if item.due_date else ""
        typer.echo(f"#{item.id} {item.title} | {item.priority.value} | {item.status.value}{goal_part}{due_part}")


@task_app.command("delete")
def task_delete(
    task_id: Annotated[int, typer.Argument(help="ID of the task to delete.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation prompt.")] = False,
    db: DbOption = None,
) -> None:
    """Delete a task by ID."""
    if not yes and not typer.confirm(f"Delete task #{task_id}? It can be restored with 'deskpilot trash restore' for 30 days, then it is permanently deleted."):
        typer.echo("Aborted.")
        raise typer.Exit(code=0)
    try:
        delete_task(task_id, db_path=db)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Deleted task #{task_id}.")


if __name__ == "__main__":
    app()


@lead_app.command("merge")
def lead_merge(
    keep_id: Annotated[int, typer.Argument(help="Lead to keep.")],
    merge_id: Annotated[int, typer.Argument(help="Duplicate lead to merge into it (then removed).")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation prompt.")] = False,
    db: DbOption = None,
) -> None:
    """Merge a duplicate lead into another (history, drafts, empty fields, notes)."""
    if not yes and not typer.confirm(f"Merge lead #{merge_id} into #{keep_id}?"):
        typer.echo("Aborted.")
        raise typer.Exit(code=0)
    try:
        merged = merge_leads(keep_id, merge_id, db_path=db)
    except (LookupError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Merged #{merge_id} into #{merged.id} {merged.name} [{merged.stage.value}].")


@draft_app.command("new")
def draft_new(
    lead_id: Annotated[int, typer.Option("--lead", help="Lead ID to write to.")],
    draft_type: Annotated[
        str, typer.Option("--type", help="linkedin_dm, email, follow_up, or call_script.")
    ] = "follow_up",
    instructions: Annotated[str | None, typer.Option("--instructions", help="Extra guidance for the draft.")] = None,
    snippet_id: Annotated[int | None, typer.Option("--snippet", help="Snippet ID to include.")] = None,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Use the offline template.")] = False,
    memory_path: Annotated[Path | None, typer.Option("--memory", help="Path to memory.md.")] = None,
    db: DbOption = None,
) -> None:
    """Draft a message for a specific lead and queue it for approval."""
    from deskpilot.drafting import generate_lead_draft

    try:
        result = generate_lead_draft(
            lead_id, draft_type, instructions=instructions, snippet_id=snippet_id,
            use_llm=not no_llm, memory_path=memory_path, db_path=db,
        )
    except (LookupError, ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if result.warning:
        typer.echo(f"Warning: {result.warning}", err=True)
    typer.echo(f"Queued draft #{result.draft.id} [{result.draft.draft_type.value}] for review:\n")
    typer.echo(result.draft.body)


@draft_app.command("post")
def draft_post(
    topic: Annotated[str, typer.Option("--topic", help="What the post is about.")],
    instructions: Annotated[str | None, typer.Option("--instructions")] = None,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Use the offline template.")] = False,
    memory_path: Annotated[Path | None, typer.Option("--memory", help="Path to memory.md.")] = None,
    db: DbOption = None,
) -> None:
    """Draft a LinkedIn post on a topic, grounded in your knowledge base."""
    from deskpilot.drafting import generate_post_draft

    try:
        result = generate_post_draft(
            topic, instructions=instructions, use_llm=not no_llm, memory_path=memory_path, db_path=db
        )
    except (ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if result.warning:
        typer.echo(f"Warning: {result.warning}", err=True)
    typer.echo(f"Queued LinkedIn post draft #{result.draft.id} for review:\n")
    typer.echo(result.draft.body)


@trash_app.command("list")
def trash_list(db: DbOption = None) -> None:
    """List recently deleted items."""
    items = list_trash(db_path=db)
    if not items:
        typer.echo("Nothing recently deleted.")
        return
    for item in items:
        typer.echo(f"#{item.id} [{item.kind}] {item.label} (deleted {item.deleted_at})")


@trash_app.command("restore")
def trash_restore(
    trash_id: Annotated[int, typer.Argument(help="ID from 'deskpilot trash list'.")],
    db: DbOption = None,
) -> None:
    """Restore a deleted lead (with history and drafts), draft, or task."""
    try:
        kind, restored_id = restore_from_trash(trash_id, db_path=db)
    except (LookupError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Restored {kind} #{restored_id}.")


@lead_app.command("qualify")
def lead_qualify(
    lead_id: Annotated[int, typer.Argument(help="Lead ID.")],
    company: Annotated[int | None, typer.Option("--company", min=0, max=2, help="Company fit 0-2.")] = None,
    problem: Annotated[int | None, typer.Option("--problem", min=0, max=2, help="Problem fit 0-2.")] = None,
    authority: Annotated[int | None, typer.Option("--authority", min=0, max=2, help="Decision authority 0-2.")] = None,
    opportunity: Annotated[int | None, typer.Option("--opportunity", min=0, max=2, help="Budget/timeline/size 0-2.")] = None,
    clear: Annotated[
        list[str] | None, typer.Option("--clear", help="Factor to reset to unknown: company, problem, authority, opportunity.")
    ] = None,
    db: DbOption = None,
) -> None:
    """Set qualification factors (0 = no, 1 = partly, 2 = strong) and show the score."""
    kwargs: dict[str, Any] = {}
    for key, value in (("fit_company", company), ("fit_problem", problem), ("fit_authority", authority), ("fit_opportunity", opportunity)):
        if value is not None:
            kwargs[key] = value
    for name in clear or []:
        key = f"fit_{name}"
        if key not in ("fit_company", "fit_problem", "fit_authority", "fit_opportunity"):
            typer.echo(f"Error: unknown factor {name!r}", err=True)
            raise typer.Exit(code=1)
        kwargs[key] = None
    try:
        lead = update_lead(lead_id, db_path=db, **kwargs) if kwargs else get_lead(lead_id, db_path=db)
    except (ValidationError, ValueError, LookupError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    q = qualify(lead, touch_profiles(db_path=db).get(lead_id))
    typer.echo(f"#{lead.id} {lead.name}: {q.score}/100 — {q.bucket}")
    for factor in q.factors:
        typer.echo(f"  {factor.label:<20} {factor.level:<8} {factor.detail if factor.computed else ''}")
    for question in q.questions:
        typer.echo(f"  ? {question}")


@lead_app.command("research")
def lead_research(
    lead_id: Annotated[int, typer.Argument(help="Lead ID.")],
    web: Annotated[bool, typer.Option("--web", help="Also search the web for the company name (needs TAVILY_API_KEY).")] = False,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Basic report without the local LLM.")] = False,
    db: DbOption = None,
) -> None:
    """Build an account report (facts with sources, hypotheses, questions) for a lead."""
    try:
        result = generate_account_report(lead_id, use_web=web, use_llm=not no_llm, db_path=db)
    except LookupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    r = result.report
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    typer.echo(f"Account report #{r.id} for lead #{lead_id} ({r.model}{', with web' if r.used_web else ''}) — {r.status.value}")
    if r.summary:
        typer.echo(f"\n{r.summary}")
    if r.facts:
        typer.echo("\nFacts:")
        for fact in r.facts:
            typer.echo(f"  - {fact.text} [{', '.join(fact.source_ids)}]")
    if r.hypotheses:
        typer.echo("\nHypotheses to verify:")
        for hyp in r.hypotheses:
            typer.echo(f"  - {hyp.text}" + (f" ({hyp.basis})" if hyp.basis else ""))
    if r.questions:
        typer.echo("\nQuestions to ask:")
        for question in r.questions:
            typer.echo(f"  - {question}")
    if r.angle:
        typer.echo(f"\nAngle: {r.angle}")
    typer.echo("\nSources:")
    for src in r.sources:
        typer.echo(f"  [{src.id}] {src.title}" + (f" — {src.location}" if src.location else "") + (f" ({src.date})" if src.date else ""))


@lead_app.command("review-report")
def lead_review_report(
    report_id: Annotated[int, typer.Argument(help="Account report ID.")],
    status: Annotated[str, typer.Option("--status", help="reviewed, rejected or unreviewed.")] = "reviewed",
    db: DbOption = None,
) -> None:
    """Mark an account report as reviewed (or rejected)."""
    try:
        report = set_report_status(report_id, status, db_path=db)
    except (LookupError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Report #{report.id} is now {report.status.value}.")


@campaign_app.command("add")
def campaign_add(
    name: Annotated[str, typer.Argument(help="Campaign name (unique).")],
    channel: Annotated[str | None, typer.Option("--channel")] = None,
    offer: Annotated[str | None, typer.Option("--offer", help="Product or Consulting.")] = None,
    start_date: Annotated[str | None, typer.Option("--start", help="ISO date YYYY-MM-DD.")] = None,
    end_date: Annotated[str | None, typer.Option("--end", help="ISO date YYYY-MM-DD.")] = None,
    notes: Annotated[str | None, typer.Option("--notes")] = None,
    db: DbOption = None,
) -> None:
    """Create a campaign."""
    try:
        campaign = add_campaign(
            Campaign(name=name, channel=channel, offer=offer, start_date=start_date, end_date=end_date, notes=notes),  # type: ignore[arg-type]
            db_path=db,
        )
    except (ValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Created campaign #{campaign.id}: {campaign.name}")


@campaign_app.command("list")
def campaign_list(db: DbOption = None) -> None:
    """Campaigns with their results (leads, replies, qualified, opportunities, won)."""
    metrics = campaign_metrics(db_path=db)
    if not metrics:
        typer.echo("No campaigns or leads yet.")
        return
    typer.echo("| Campaign | Leads | Contacted | Reply rate | Qualified | Opps | Won/Lost | Won value | Open pipeline |")
    typer.echo("| :--- | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: |")
    for m in metrics:
        reply = f"{m.reply_rate:.0%} ({m.replied}/{m.contacted})" if m.reply_rate is not None else "—"
        label = f"#{m.campaign.id} {m.campaign.name}" if m.campaign else "(no campaign)"
        typer.echo(
            f"| {label} | {m.leads} | {m.contacted} | {reply} | {m.qualified} | {m.opportunities} | "
            f"{m.won}/{m.lost} | {m.won_value:,.0f} | {m.open_pipeline:,.0f} |"
        )


@campaign_app.command("delete")
def campaign_delete(
    campaign_id: Annotated[int, typer.Argument(help="Campaign ID.")],
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    db: DbOption = None,
) -> None:
    """Delete a campaign (its leads are kept, without a campaign)."""
    if not yes and not typer.confirm(f"Delete campaign #{campaign_id}? Its leads are kept."):
        raise typer.Exit(code=1)
    try:
        detached = delete_campaign(campaign_id, db_path=db)
    except LookupError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Deleted campaign #{campaign_id}; {detached} lead(s) kept without a campaign.")


@app.command()
def notify(
    print_only: Annotated[bool, typer.Option("--print", help="Print the summary instead of a desktop popup.")] = False,
    ics: Annotated[
        list[Path] | None, typer.Option("--ics", help="Path to local .ics calendar file (repeatable).")
    ] = None,
    db: DbOption = None,
) -> None:
    """Show a desktop notification with today's follow-ups, drafts, meetings and overdue tasks."""
    from deskpilot.notify import build_notification, send_desktop_notification

    title, body = build_notification(ics_paths=ics, db_path=db)
    if print_only or not send_desktop_notification(title, body):
        typer.echo(f"{title}\n{body}")
