"""Local-first FastAPI + Jinja2 dashboard for DeskPilot.

Security model: the app is single-user and bound to localhost. Because a browser will happily
send requests to localhost on behalf of *any* website, the app also:
  * rejects unexpected Host headers (blocks DNS-rebinding reads), and
  * rejects cross-site state-changing requests via Origin / Sec-Fetch-Site (blocks CSRF).
All POST handlers redirect (Post/Redirect/Get) so a browser refresh never repeats an action.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from collections import OrderedDict
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from deskpilot import __version__
from deskpilot.backup import export_all_json, last_backup_info
from deskpilot.brief import DEFAULT_STALE_DAYS, generate_morning_brief
from deskpilot.calendar_ics import format_event_time
from deskpilot.drafting import LEAD_DRAFT_TYPES, generate_lead_draft, generate_post_draft
from deskpilot.db import init_db, local_tz, today_local
from deskpilot.llm import LLMClient, LLMError
from deskpilot.models import (
    DraftStatus,
    DraftType,
    Lead,
    LeadStage,
    Offer,
    LOST_REASONS,
    TouchChannel,
    TouchDirection,
)
from deskpilot.research import (
    delete_account_report,
    generate_account_report,
    list_account_reports,
    set_report_status,
)
from deskpilot.tools.web_search import web_search_enabled
from deskpilot.tools import (
    BUCKETS,
    resolve_bucket,
    CONTEXT_CHOICES,
    FACTORS,
    UNSET,
    list_campaigns,
    qualify,
    qualify_leads,
    recommend_next_action,
    touch_profiles,
    InvalidDraftTransitionError,
    add_lead,
    add_snippet,
    attention_counts,
    delete_snippet,
    find_similar_leads,
    list_snippets,
    list_trash,
    merge_leads,
    restore_from_trash,
    update_snippet,
    default_channel_for,
    delete_draft,
    delete_lead,
    export_leads_csv,
    find_calendar_lead_candidates,
    get_lead,
    group_leads_by_company,
    import_calendar_leads,
    import_leads_csv,
    list_drafts,
    list_leads,
    list_touches,
    record_touch,
    recover_interrupted_jobs,
    touch_stats_by_lead,
    update_draft_body,
    update_draft_status,
    update_lead,
    update_lead_stage,
)

from deskpilot.web.helpers import (
    CRM_PAGE_SIZE,
    DEFAULT_DIR as _DEFAULT_DIR,
    MAX_FLASHES as _MAX_FLASHES,
    MAX_IMPORT_BYTES,
    SORTS as _SORTS,
    UNSAFE_METHODS as _UNSAFE_METHODS,
    clean_optional as _clean_optional,
    display_ts as _display_ts,
    env_flag as _env_flag,
    form_value as _form_value,
    ask_answer_html,
    friendly_error,
    money as _money,
    parse_citations as _parse_citations,
    parse_money as _parse_money,
    plain_number as _plain_number,
    resolve_allowed_hosts,
    sort_leads,
)
from deskpilot.web.routes import (
    WebContext,
    build_ask_router,
    build_campaigns_router,
    build_knowledge_router,
    build_scorecard_router,
    build_tasks_router,
)

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def create_app(
    *,
    db_path: str | Path | None = None,
    ics_paths: Iterable[str | Path] | None = None,
    memory_path: str | Path | None = None,
    llm: LLMClient | None = None,
    as_of: date | str | None = None,
    allowed_hosts: Iterable[str] | None = None,
    background_jobs: bool | None = None,
) -> FastAPI:
    """Create a configured DeskPilot FastAPI application bound to local storage."""
    load_dotenv(override=False)
    init_db(db_path)
    recover_interrupted_jobs(db_path=db_path)

    app = FastAPI(title="DeskPilot", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db_path = db_path
    app.state.ics_paths = list(ics_paths) if ics_paths is not None else None
    app.state.memory_path = memory_path
    app.state.llm = llm
    app.state.as_of = as_of
    app.state.background_jobs = (
        background_jobs if background_jobs is not None else _env_flag("DESKPILOT_BACKGROUND_INDEXING", True)
    )
    app.state.llm_brief = None
    app.state.flashes = OrderedDict()
    flash_lock = threading.Lock()

    hosts = list(allowed_hosts) if allowed_hosts is not None else resolve_allowed_hosts()

    @app.middleware("http")
    async def same_origin_guard(request: Request, call_next: Any) -> Response:
        if request.method in _UNSAFE_METHODS:
            fetch_site = request.headers.get("sec-fetch-site")
            if fetch_site is not None and fetch_site not in ("same-origin", "none"):
                return PlainTextResponse("Cross-site request blocked.", status_code=403)
            origin = request.headers.get("origin")
            # Browsers set Sec-Fetch-Site themselves (pages cannot forge it). When it says
            # same-origin, trust it: some referrer policies make Chrome send "Origin: null"
            # even for same-origin form posts. The Origin check covers older clients.
            if origin is not None and fetch_site != "same-origin":
                origin_host = urlsplit(origin).netloc.lower() if origin != "null" else "null"
                if origin_host != request.headers.get("host", "").lower():
                    return PlainTextResponse("Cross-origin request blocked.", status_code=403)
        response: Response = await call_next(request)
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        # same-origin: nothing leaks to other sites, but our own pages keep a Referer (used for
        # "back" links) and Chrome keeps sending a real Origin on form posts.
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    # Added last so it runs first (outermost): unknown Host headers never reach handlers.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["event_time"] = format_event_time
    templates.env.filters["ts"] = _display_ts
    templates.env.filters["money"] = _money
    templates.env.filters["plain_number"] = _plain_number
    templates.env.globals["TouchChannel"] = TouchChannel
    templates.env.globals["TouchDirection"] = TouchDirection
    templates.env.globals["deskpilot_version"] = __version__
    templates.env.globals["ask_answer_html"] = ask_answer_html

    # --- helpers -------------------------------------------------------------------------

    def flash(kind: str, text: str) -> str:
        token = secrets.token_urlsafe(8)
        store: OrderedDict[str, tuple[str, str]] = app.state.flashes
        with flash_lock:
            store[token] = (kind, text)
            while len(store) > _MAX_FLASHES:
                store.popitem(last=False)
        return token

    def pop_flash(request: Request, param: str = "m") -> tuple[str | None, str | None]:
        token = request.query_params.get(param)
        if not token:
            return None, None
        with flash_lock:
            item = app.state.flashes.pop(token, None)
        if item is None:
            return None, None
        kind, text = item
        return (text, None) if kind == "ok" else (None, text)

    def redirect(
        url: str,
        *,
        ok: str | None = None,
        error: str | None = None,
        warn: str | None = None,
        **params: str,
    ) -> RedirectResponse:
        query = {k: v for k, v in params.items() if v}
        if ok or error:
            query["m"] = flash("ok" if ok else "error", ok or error or "")
        if warn:
            query["w"] = flash("error", warn)
        base, _, fragment = url.partition("#")
        if query:
            base += ("&" if "?" in base else "?") + urlencode(query)
        target = base + (f"#{fragment}" if fragment else "")
        return RedirectResponse(url=target, status_code=303)

    def today() -> date:
        if app.state.as_of is not None:
            return app.state.as_of if isinstance(app.state.as_of, date) else date.fromisoformat(app.state.as_of)
        return today_local()

    def render(request: Request, name: str, context: dict[str, Any], status_code: int = 200) -> HTMLResponse:
        notice, error = pop_flash(request)
        _, warning = pop_flash(request, "w")
        context.setdefault("notice", notice)
        context.setdefault("warning", warning)
        if context.get("error") is None:
            context["error"] = error
        if "nav" not in context:
            try:
                context["nav"] = attention_counts(today(), db_path=app.state.db_path)
            except Exception:  # badges are a convenience; never break a page over them
                context["nav"] = None
        if "backup_info" not in context:
            try:
                context["backup_info"] = last_backup_info()
            except OSError:
                context["backup_info"] = None
        return templates.TemplateResponse(request=request, name=name, context=context, status_code=status_code)

    # --- Morning Brief -------------------------------------------------------------------

    def _brief(use_llm: bool, save_draft: bool) -> Any:
        return generate_morning_brief(
            as_of=app.state.as_of,
            stale_days=DEFAULT_STALE_DAYS,
            save_draft=save_draft,
            use_llm=use_llm,
            llm=app.state.llm,
            ics_paths=app.state.ics_paths,
            memory_path=app.state.memory_path,
            db_path=app.state.db_path,
        )

    @app.get("/", response_class=HTMLResponse)
    def brief_page(request: Request, view: str = Query(default="")) -> HTMLResponse:
        result = _brief(use_llm=False, save_draft=False)
        llm_brief = app.state.llm_brief if view == "llm" else None
        if llm_brief is not None and llm_brief.get("as_of") != result.as_of:
            llm_brief = None
        brief_date = date.fromisoformat(result.as_of)
        return render(
            request,
            "brief.html",
            {
                "active_nav": "brief",
                "formatted_date": brief_date.strftime("%A, %Y-%m-%d"),
                "brief": result,
                "llm_brief": llm_brief,
                "snooze_date": (brief_date + timedelta(days=3)).isoformat(),
            },
        )

    @app.post("/brief/llm", response_model=None)
    def brief_regenerate_llm() -> Response:
        try:
            result = _brief(use_llm=True, save_draft=False)
        except LLMError as exc:
            app.state.llm_brief = None
            return redirect("/", error=f"{exc} Showing deterministic offline brief instead.")
        app.state.llm_brief = {
            "as_of": result.as_of,
            "markdown": result.markdown,
            "generated_at": datetime.now(local_tz()).strftime("%H:%M"),
        }
        return redirect("/", view="llm")

    @app.post("/brief/draft", response_model=None)
    def brief_queue_draft(use_llm: str = Form("")) -> Response:
        want_llm = use_llm.strip().lower() in ("1", "true", "on", "yes")
        error_prefix = ""
        try:
            result = _brief(use_llm=want_llm, save_draft=True)
        except LLMError as exc:
            error_prefix = f"Local LLM unavailable ({exc}); used the offline template. "
            result = _brief(use_llm=False, save_draft=True)
        if result.saved_draft is not None:
            text = (
                f"{error_prefix}Queued draft #{result.saved_draft.id} "
                f"[{result.saved_draft.draft_type.value}] as Pending Approval."
            )
            return redirect("/", ok=text) if not error_prefix else redirect("/", error=text)
        return redirect("/", error=f"{error_prefix}No draft queued: {result.draft_skipped_reason}")

    # --- CRM -----------------------------------------------------------------------------

    def _crm_context(
        stage_filter: str | None,
        query: str,
        offer_filter: str | None,
        view: str,
        page: int = 1,
        sort: str = "",
        direction: str = "",
        bucket: str = "",
        campaign: str = "",
    ) -> dict[str, Any]:
        selected_stage: LeadStage | None = None
        if stage_filter:
            try:
                selected_stage = LeadStage(stage_filter)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid stage: {stage_filter}") from exc
        selected_offer: Offer | None = None
        if offer_filter:
            try:
                selected_offer = Offer(offer_filter)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid offer: {offer_filter}") from exc

        bucket = resolve_bucket(bucket) or ""
        campaigns = list_campaigns(db_path=app.state.db_path)
        campaign_ids = {str(c.id) for c in campaigns}
        campaign = campaign if campaign in campaign_ids or campaign == "none" else ""

        all_leads = list_leads(db_path=app.state.db_path)
        stage_counts = {stage.value: 0 for stage in LeadStage}
        for lead in all_leads:
            stage_counts[lead.stage.value] += 1
        profiles = touch_profiles(db_path=app.state.db_path)
        qualifications = qualify_leads(all_leads, as_of=today(), profiles=profiles)
        bucket_counts = {name: 0 for name in BUCKETS}
        for q in qualifications.values():
            bucket_counts[q.bucket] += 1
        visible = list_leads(
            stage=selected_stage, query=query or None, offer=selected_offer, db_path=app.state.db_path
        )
        if bucket:
            visible = [lead for lead in visible if qualifications[lead.id].bucket == bucket]
        if campaign == "none":
            visible = [lead for lead in visible if lead.campaign_id is None]
        elif campaign:
            visible = [lead for lead in visible if str(lead.campaign_id) == campaign]
        sort = sort if sort in _SORTS else ""
        direction = direction if direction in ("asc", "desc") else _DEFAULT_DIR.get(sort, "asc")
        if sort == "score":
            visible = sorted(
                visible, key=lambda lead: (qualifications[lead.id].score, lead.deal_value or 0), reverse=direction == "desc"
            )
        else:
            visible = sort_leads(visible, sort, direction)

        base_params = {"q": query, "stage": stage_filter or "", "offer": offer_filter or "",
                       "bucket": bucket, "campaign": campaign}

        def page_url(n: int) -> str:
            params = {**base_params, "sort": sort, "dir": direction if sort else "", "page": n if n > 1 else ""}
            return "/crm?" + urlencode({k: v for k, v in params.items() if v})

        def sort_url(key: str) -> str:
            new_dir = ("desc" if direction == "asc" else "asc") if key == sort else _DEFAULT_DIR.get(key, "asc")
            params = {**base_params, "sort": key, "dir": new_dir}
            return "/crm?" + urlencode({k: v for k, v in params.items() if v})

        total_visible = len(visible)
        pages = max(1, (total_visible + CRM_PAGE_SIZE - 1) // CRM_PAGE_SIZE)
        page = min(max(1, page), pages)
        page_leads = visible[(page - 1) * CRM_PAGE_SIZE : page * CRM_PAGE_SIZE] if view != "accounts" else visible
        return {
            "active_nav": "crm",
            "leads": page_leads,
            "visible_count": total_visible,
            "page": page,
            "pages": pages,
            "page_url": page_url,
            "sort_url": sort_url,
            "sort": sort,
            "sort_dir": direction,
            "sort_options": {k: v[0] for k, v in _SORTS.items()},
            "trash": list_trash("lead", db_path=app.state.db_path),
            "form": {},
            "accounts": group_leads_by_company(visible) if view == "accounts" else [],
            "view": "accounts" if view == "accounts" else "list",
            "stages": list(LeadStage),
            "offers": list(Offer),
            "stage_counts": stage_counts,
            "selected_stage": selected_stage.value if selected_stage else "",
            "selected_offer": selected_offer.value if selected_offer else "",
            "query": query,
            "total_leads": len(all_leads),
            "touch_stats": touch_stats_by_lead(db_path=app.state.db_path),
            "qualifications": qualifications,
            "buckets": BUCKETS,
            "bucket_counts": bucket_counts,
            "selected_bucket": bucket,
            "campaigns": campaigns,
            "campaign_names": {c.id: c.name for c in campaigns},
            "selected_campaign": campaign,
            "today": today().isoformat(),
            "import_report": None,
        }

    def _render_crm(request: Request, *, status_code: int = 200, error: str | None = None, **extra: Any) -> HTMLResponse:
        try:
            page = int(request.query_params.get("page", "1"))
        except ValueError:
            page = 1
        context = _crm_context(
            request.query_params.get("stage"),
            request.query_params.get("q", "").strip(),
            request.query_params.get("offer"),
            request.query_params.get("view", ""),
            page,
            request.query_params.get("sort", ""),
            request.query_params.get("dir", ""),
            request.query_params.get("bucket", ""),
            request.query_params.get("campaign", ""),
        )
        context.update(extra)
        context["error"] = error
        return render(request, "crm.html", context, status_code=status_code)

    @app.get("/crm", response_class=HTMLResponse)
    def crm_page(request: Request) -> HTMLResponse:
        return _render_crm(request)

    @app.post("/crm/leads", response_model=None)
    def crm_add_lead(
        request: Request,
        name: str = Form(...),
        company: str = Form(""),
        role: str = Form(""),
        email: str = Form(""),
        linkedin_url: str = Form(""),
        source: str = Form(""),
        stage: str = Form(LeadStage.CONNECTED.value),
        offer: str = Form(""),
        deal_value: str = Form(""),
        expected_close_date: str = Form(""),
        pain_point: str = Form(""),
        next_action_date: str = Form(""),
        next_step: str = Form(""),
        notes: str = Form(""),
    ) -> Response:
        try:
            lead = Lead(
                name=name,
                company=_clean_optional(company),
                role=_clean_optional(role),
                email=_clean_optional(email),
                linkedin_url=_clean_optional(linkedin_url),
                source=_clean_optional(source),
                stage=LeadStage(stage),
                offer=Offer(offer) if _clean_optional(offer) else None,
                deal_value=_parse_money(deal_value),
                expected_close_date=_clean_optional(expected_close_date),
                pain_point=_clean_optional(pain_point),
                next_action_date=_clean_optional(next_action_date),
                next_step=_clean_optional(next_step),
                notes=_clean_optional(notes),
            )
            saved = add_lead(lead, db_path=app.state.db_path)
        except (ValidationError, ValueError) as exc:
            submitted = {
                "name": name, "company": company, "role": role, "email": email,
                "linkedin_url": linkedin_url, "source": source, "stage": stage, "offer": offer,
                "deal_value": deal_value, "expected_close_date": expected_close_date,
                "pain_point": pain_point, "next_action_date": next_action_date, "next_step": next_step,
                "notes": notes,
            }
            existing_id = getattr(exc, "existing_id", None)
            return _render_crm(
                request,
                status_code=400,
                error=friendly_error(exc),
                form=submitted,
                duplicate_id=existing_id,
            )
        return redirect("/crm", ok=f"Added lead #{saved.id} {saved.name}.")

    @app.get("/crm/export.csv", response_model=None)
    def crm_export() -> Response:
        content = export_leads_csv(db_path=app.state.db_path)
        filename = f"deskpilot-leads-{today().isoformat()}.csv"
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/export.json", response_model=None)
    def export_everything() -> Response:
        data = export_all_json(db_path=app.state.db_path)
        filename = f"deskpilot-export-{today().isoformat()}.json"
        return Response(
            content=json.dumps(data, indent=2, ensure_ascii=False, default=str),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/crm/import", response_model=None)
    async def crm_import(
        request: Request,
        file: UploadFile = File(...),
        dry_run: str = Form(""),
        default_source: str = Form(""),
        campaign: str = Form(""),
    ) -> Response:
        raw = await file.read(MAX_IMPORT_BYTES + 1)
        if len(raw) > MAX_IMPORT_BYTES:
            return _render_crm(request, status_code=400, error="CSV is larger than 5 MB; split it first.")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        is_dry = dry_run.strip().lower() in ("1", "true", "on", "yes")
        report = await run_in_threadpool(
            import_leads_csv,
            text,
            dry_run=is_dry,
            default_source=_clean_optional(default_source),
            campaign=_clean_optional(campaign),
            db_path=app.state.db_path,
        )
        return _render_crm(request, import_report=report)

    @app.get("/crm/import/calendar", response_class=HTMLResponse)
    def crm_calendar_candidates(
        request: Request,
        days_back: int = Query(default=30, ge=0, le=365),
        days_ahead: int = Query(default=14, ge=0, le=365),
    ) -> HTMLResponse:
        candidates = find_calendar_lead_candidates(
            days_back=days_back,
            days_ahead=days_ahead,
            as_of=today(),
            ics_paths=app.state.ics_paths,
            db_path=app.state.db_path,
        )
        return render(
            request,
            "calendar_import.html",
            {
                "active_nav": "crm",
                "candidates": candidates,
                "days_back": days_back,
                "days_ahead": days_ahead,
                "stages": list(LeadStage),
                "calendar_configured": bool(app.state.ics_paths or os.getenv("DESKPILOT_CALENDAR_ICS", "").strip()),
            },
        )

    @app.post("/crm/import/calendar", response_model=None)
    async def crm_calendar_import(request: Request) -> Response:
        form = await request.form()
        selected = {str(v).lower() for v in form.getlist("selected")}
        stage = str(form.get("stage") or LeadStage.DISCOVERY.value)
        try:
            days_back = int(str(form.get("days_back") or 30))
            days_ahead = int(str(form.get("days_ahead") or 14))
            stage_value = LeadStage(stage)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not selected:
            return redirect("/crm/import/calendar", error="Select at least one attendee to import.")
        found = await run_in_threadpool(
            find_calendar_lead_candidates,
            days_back=days_back,
            days_ahead=days_ahead,
            as_of=today(),
            ics_paths=app.state.ics_paths,
            db_path=app.state.db_path,
        )
        candidates = [c for c in found if c.key in selected]
        report = await run_in_threadpool(
            import_calendar_leads, candidates, stage=stage_value, db_path=app.state.db_path
        )
        return redirect(
            "/crm",
            ok=f"Imported {len(report.created)} lead(s) from calendar"
            + (f"; {len(report.duplicates)} duplicate(s) skipped" if report.duplicates else "")
            + (f"; {len(report.errors)} error(s)" if report.errors else "")
            + ".",
        )

    def _needs_lost_reason(lead_id: int, stage: str | None, reason: str | None) -> bool:
        if stage != LeadStage.LOST.value or (reason or "").strip():
            return False
        try:
            current = get_lead(lead_id, db_path=app.state.db_path)
        except LookupError:
            return False
        return not current.lost_reason

    @app.post("/crm/leads/{lead_id}/stage", response_model=None)
    def crm_update_stage(
        lead_id: int, stage: str = Form(...), next_url: str = Form("/crm"), lost_reason: str = Form("")
    ) -> Response:
        if _needs_lost_reason(lead_id, stage, lost_reason):
            return redirect(f"/crm/{lead_id}?lost=1", error="Choose why this deal was lost, then save the stage.")
        try:
            update_lead_stage(lead_id, stage, lost_reason=lost_reason or None, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return redirect(next_url if next_url.startswith("/crm") else "/crm")

    def _render_lead(
        request: Request, lead_id: int, *, status_code: int = 200, error: str | None = None
    ) -> HTMLResponse:
        try:
            lead = get_lead(lead_id, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        drafts = [d for d in list_drafts(db_path=app.state.db_path) if d.lead_id == lead_id]
        profile = touch_profiles(db_path=app.state.db_path).get(lead_id)
        campaigns = list_campaigns(db_path=app.state.db_path)
        return render(
            request,
            "lead.html",
            {
                "active_nav": "crm",
                "lead": lead,
                "qualification": qualify(lead, profile, today()),
                "recommendation": recommend_next_action(lead, profile, today()),
                "factors": FACTORS,
                "campaigns": campaigns,
                "campaign": next((c for c in campaigns if c.id == lead.campaign_id), None),
                "contexts": CONTEXT_CHOICES,
                "context_labels": dict(CONTEXT_CHOICES),
                "lost_reasons": LOST_REASONS,
                "ask_lost": request.query_params.get("lost") == "1",
                "reports": list_account_reports(lead_id, db_path=app.state.db_path),
                "web_search_ready": bool(os.getenv("TAVILY_API_KEY")) and web_search_enabled(),
                "touches": list_touches(lead_id, db_path=app.state.db_path),
                "drafts": list(reversed(drafts)),
                "stages": list(LeadStage),
                "offers": list(Offer),
                "channels": list(TouchChannel),
                "draft_types": list(LEAD_DRAFT_TYPES),
                "snippets": list_snippets(db_path=app.state.db_path),
                "similar": find_similar_leads(lead_id, db_path=app.state.db_path),
                "today": today().isoformat(),
                "error": error,
            },
            status_code=status_code,
        )

    def _render_error_at(request: Request, target: str, lead_id: int, message: str) -> Response:
        if target == "/":
            return redirect("/", error=message)
        if target.startswith(f"/crm/{lead_id}"):
            return _render_lead(request, lead_id, status_code=400, error=message)
        return _render_crm(request, status_code=400, error=message)

    @app.get("/crm/{lead_id}", response_class=HTMLResponse)
    def crm_lead_detail(request: Request, lead_id: int) -> HTMLResponse:
        return _render_lead(request, lead_id)

    _EDIT_FIELDS = (
        "name",
        "company",
        "role",
        "email",
        "linkedin_url",
        "source",
        "stage",
        "offer",
        "expected_close_date",
        "pain_point",
        "next_action_date",
        "next_step",
        "notes",
        "lost_reason",
    )

    @app.post("/crm/{lead_id}/edit", response_model=None)
    async def crm_edit_lead(request: Request, lead_id: int) -> Response:
        # Read the raw form: FastAPI maps blank optional fields to None, which would make
        # "cleared by the user" indistinguishable from "not on this form".
        form = await request.form()
        next_url = str(form.get("next_url") or "/crm")
        target = next_url if (next_url.startswith("/crm") or next_url == "/") else "/crm"

        def field(key: str) -> str | None:
            value = form.get(key)
            return None if value is None else str(value)

        if _needs_lost_reason(lead_id, field("stage"), field("lost_reason")):
            return _render_error_at(request, f"/crm/{lead_id}", lead_id, "Choose why this deal was lost.")
        try:
            kwargs: dict[str, Any] = {key: _form_value(field(key)) for key in _EDIT_FIELDS}
            kwargs["deal_value"] = _parse_money(field("deal_value"))
            raw_campaign = field("campaign_id")
            if raw_campaign is not None:
                kwargs["campaign_id"] = int(raw_campaign) if raw_campaign.strip() else None
            await run_in_threadpool(update_lead, lead_id, db_path=app.state.db_path, **kwargs)
        except ValidationError as exc:
            return _render_error_at(request, target, lead_id, friendly_error(exc))
        except ValueError as exc:
            message = friendly_error(exc)
            if "not found" in message.lower():
                raise HTTPException(status_code=404, detail=message) from exc
            return _render_error_at(request, target, lead_id, message)
        if form.get("snooze") and kwargs.get("next_action_date") not in (UNSET, None):
            return redirect(target, ok=f"Snoozed follow-up to {kwargs['next_action_date']}.")
        return redirect(target, ok="Lead updated.")

    @app.post("/crm/{lead_id}/touch", response_model=None)
    def crm_log_touch(
        request: Request,
        lead_id: int,
        direction: str = Form(TouchDirection.OUTBOUND.value),
        channel: str = Form(TouchChannel.LINKEDIN.value),
        summary: str = Form(""),
        occurred_on: str = Form(""),
        next_action_date: str = Form(""),
        next_url: str = Form(""),
        context: str = Form(""),
    ) -> Response:
        target = next_url if next_url.startswith("/crm") or next_url == "/" else f"/crm/{lead_id}"
        occurred_at: str | None = None
        cleaned_day = _clean_optional(occurred_on)
        try:
            if cleaned_day:
                day = date.fromisoformat(cleaned_day)
                now_local = datetime.now(local_tz())
                if day == now_local.date():
                    occurred_at = now_local.replace(microsecond=0).isoformat()
                else:
                    occurred_at = datetime.combine(day, time(12, 0), tzinfo=local_tz()).isoformat()
            touch = record_touch(
                lead_id,
                direction=direction,
                channel=channel,
                summary=summary,
                occurred_at=occurred_at,
                next_action_date=_clean_optional(next_action_date) or UNSET,
                context=_clean_optional(context),
                db_path=app.state.db_path,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            if target == "/":
                return redirect("/", error=friendly_error(exc))
            return _render_error_at(request, target, lead_id, friendly_error(exc))
        lead = get_lead(lead_id, db_path=app.state.db_path)
        verb = "Logged reply" if touch.direction == TouchDirection.INBOUND else "Logged outreach"
        nxt = f" Next follow-up: {lead.next_action_date}." if lead.next_action_date else " No follow-up scheduled."
        ctx = f" Context: {dict(CONTEXT_CHOICES)[touch.context.value].lower()}." if touch.context else ""
        return redirect(target, ok=f"{verb} for {lead.name} ({lead.stage.value}).{ctx}{nxt}")

    @app.post("/crm/{lead_id}/qualify", response_model=None)
    async def crm_qualify_lead(request: Request, lead_id: int) -> Response:
        form = await request.form()
        updates: dict[str, Any] = {}
        for key, _label, _question in FACTORS:
            raw = str(form.get(key) or "").strip()
            if raw not in ("", "0", "1", "2"):
                raise HTTPException(status_code=400, detail=f"Invalid value for {key}")
            updates[key] = int(raw) if raw else None
        try:
            lead = await run_in_threadpool(update_lead, lead_id, db_path=app.state.db_path, **updates)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        profile = touch_profiles(db_path=app.state.db_path).get(lead_id)
        result = qualify(lead, profile, today())
        return redirect(f"/crm/{lead_id}", ok=f"Qualification saved: {result.score}/100, {result.bucket}.")

    @app.post("/crm/{lead_id}/research", response_model=None)
    def crm_research_lead(lead_id: int, use_web: str = Form(""), use_llm: str = Form("1")) -> Response:
        try:
            result = generate_account_report(
                lead_id,
                use_web=use_web.strip().lower() in ("1", "true", "on", "yes"),
                use_llm=use_llm.strip().lower() in ("1", "true", "on", "yes"),
                llm=app.state.llm,
                memory_path=app.state.memory_path,
                db_path=app.state.db_path,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        report = result.report
        message = (
            f"Account report #{report.id} ready: {len(report.facts)} cited fact(s), "
            f"{len(report.hypotheses)} hypothesis(es) to verify. Review it below."
        )
        return redirect(f"/crm/{lead_id}#research", ok=message, warn=" ".join(result.warnings))

    @app.post("/reports/{report_id}/status", response_model=None)
    def report_set_status(report_id: int, status: str = Form(...)) -> Response:
        try:
            report = set_report_status(report_id, status, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return redirect(f"/crm/{report.lead_id}#research", ok=f"Report #{report_id} marked {report.status.value}.")

    @app.post("/reports/{report_id}/delete", response_model=None)
    def report_delete(report_id: int) -> Response:
        try:
            lead_id = delete_account_report(report_id, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return redirect(f"/crm/{lead_id}#research", ok=f"Deleted report #{report_id}.")

    @app.post("/crm/{lead_id}/delete", response_model=None)
    def crm_delete_lead(lead_id: int) -> Response:
        try:
            removed = delete_lead(lead_id, db_path=app.state.db_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return redirect(
            "/crm",
            ok=f"Deleted lead #{lead_id} ({removed} draft(s) removed). Changed your mind? Restore it under "
            "'Recently deleted' at the bottom of this page.",
        )

    @app.post("/crm/{lead_id}/draft", response_model=None)
    def crm_draft_for_lead(
        lead_id: int,
        draft_type: str = Form(DraftType.FOLLOW_UP.value),
        instructions: str = Form(""),
        snippet_id: str = Form(""),
        use_llm: str = Form(""),
    ) -> Response:
        want_llm = use_llm.strip().lower() in ("1", "true", "on", "yes")
        try:
            result = generate_lead_draft(
                lead_id,
                draft_type,
                instructions=instructions,
                snippet_id=int(snippet_id) if snippet_id.strip() else None,
                use_llm=want_llm,
                llm=app.state.llm,
                memory_path=app.state.memory_path,
                db_path=app.state.db_path,
            )
        except LookupError as exc:
            if "Lead" in str(exc):
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return redirect(f"/crm/{lead_id}", error=str(exc))
        except (ValidationError, ValueError) as exc:
            return redirect(f"/crm/{lead_id}", error=friendly_error(exc))
        text = f"Draft #{result.draft.id} [{result.draft.draft_type.value}] is waiting for your review."
        return redirect("/drafts", ok=text, warn=result.warning or "")

    @app.post("/crm/{lead_id}/merge", response_model=None)
    def crm_merge_leads(lead_id: int, other_id: str = Form(...)) -> Response:
        try:
            other = int(other_id.strip().lstrip("#"))
        except ValueError:
            return redirect(f"/crm/{lead_id}", error="Enter the number of the lead to merge (for example 12).")
        try:
            merged = merge_leads(lead_id, other, db_path=app.state.db_path)
        except LookupError as exc:
            return redirect(f"/crm/{lead_id}", error=str(exc))
        except (ValidationError, ValueError) as exc:
            return redirect(f"/crm/{lead_id}", error=friendly_error(exc))
        return redirect(f"/crm/{lead_id}", ok=f"Merged lead #{other} into #{merged.id} {merged.name}.")

    # --- Drafts --------------------------------------------------------------------------

    @app.get("/drafts", response_class=HTMLResponse)
    def drafts_page(request: Request, status: str | None = Query(default=None)) -> HTMLResponse:
        raw_status = status if status is not None else DraftStatus.PENDING_APPROVAL.value
        all_drafts = list_drafts(db_path=app.state.db_path)
        status_counts = {s.value: 0 for s in DraftStatus}
        for item in all_drafts:
            status_counts[item.status.value] += 1

        if raw_status.lower() == "all":
            selected_status = "all"
            visible = all_drafts
        else:
            try:
                enum_status = DraftStatus(raw_status)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid draft status: {raw_status}") from exc
            selected_status = enum_status.value
            visible = [item for item in all_drafts if item.status == enum_status]

        leads = {lead.id: lead for lead in list_leads(db_path=app.state.db_path)}
        enriched = []
        for draft in reversed(visible):
            lead = leads.get(draft.lead_id) if draft.lead_id is not None else None
            enriched.append(
                {
                    "draft": draft,
                    "lead": lead,
                    "citations": _parse_citations(draft.citations_json),
                    "default_channel": default_channel_for(
                        draft.draft_type,
                        lead.email if lead else None,
                        lead.linkedin_url if lead else None,
                    ).value,
                }
            )
        return render(
            request,
            "drafts.html",
            {
                "active_nav": "drafts",
                "drafts": enriched,
                "statuses": list(DraftStatus),
                "status_counts": status_counts,
                "selected_status": selected_status,
                "total_drafts": len(all_drafts),
                "channels": list(TouchChannel),
                "snippets": list_snippets(db_path=app.state.db_path),
                "trash": list_trash("draft", db_path=app.state.db_path),
            },
        )

    def _transition(draft_id: int, status: DraftStatus, back: str, channel: str | None = None) -> Response:
        try:
            draft = update_draft_status(draft_id, status, channel=_clean_optional(channel), db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidDraftTransitionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        message = f"Draft #{draft.id} → {draft.status.value}."
        if status == DraftStatus.SENT and draft.lead_id is not None:
            lead = get_lead(draft.lead_id, db_path=app.state.db_path)
            message += f" Logged outreach for {lead.name}; next follow-up {lead.next_action_date or 'not set'}."
        return redirect("/drafts", ok=message, status=back)

    @app.post("/drafts/{draft_id}/approve", response_model=None)
    def draft_approve(draft_id: int) -> Response:
        return _transition(draft_id, DraftStatus.APPROVED, "")

    @app.post("/drafts/{draft_id}/reject", response_model=None)
    def draft_reject(draft_id: int) -> Response:
        return _transition(draft_id, DraftStatus.REJECTED, "")

    @app.post("/drafts/{draft_id}/restore", response_model=None)
    def draft_restore(draft_id: int) -> Response:
        return _transition(draft_id, DraftStatus.PENDING_APPROVAL, DraftStatus.REJECTED.value)

    @app.post("/drafts/{draft_id}/send", response_model=None)
    def draft_send(draft_id: int, channel: str = Form("")) -> Response:
        return _transition(draft_id, DraftStatus.SENT, DraftStatus.APPROVED.value, channel=channel)

    @app.post("/drafts/{draft_id}/edit", response_model=None)
    def draft_edit(draft_id: int, body: str = Form(...), subject: str = Form("")) -> Response:
        try:
            update_draft_body(draft_id, body, subject=subject, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidDraftTransitionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            return redirect("/drafts", error=friendly_error(exc))
        return redirect("/drafts", ok=f"Draft #{draft_id} updated.")

    @app.post("/drafts/{draft_id}/delete", response_model=None)
    def draft_delete(draft_id: int) -> Response:
        try:
            delete_draft(draft_id, db_path=app.state.db_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return redirect("/drafts", ok=f"Deleted draft #{draft_id}. You can restore it under 'Recently deleted'.")

    @app.post("/drafts/post", response_model=None)
    def drafts_new_post(topic: str = Form(""), instructions: str = Form(""), use_llm: str = Form("")) -> Response:
        want_llm = use_llm.strip().lower() in ("1", "true", "on", "yes")
        try:
            result = generate_post_draft(
                topic,
                instructions=instructions,
                use_llm=want_llm,
                llm=app.state.llm,
                memory_path=app.state.memory_path,
                db_path=app.state.db_path,
            )
        except (ValidationError, ValueError) as exc:
            return redirect("/drafts", error=friendly_error(exc))
        return redirect(
            "/drafts", ok=f"LinkedIn post draft #{result.draft.id} is waiting for your review.", warn=result.warning or ""
        )

    # --- Snippets ------------------------------------------------------------------------

    @app.post("/snippets", response_model=None)
    def snippets_add(title: str = Form(""), body: str = Form("")) -> Response:
        try:
            add_snippet(title, body, db_path=app.state.db_path)
        except (ValidationError, ValueError) as exc:
            return redirect("/drafts", error=friendly_error(exc))
        return redirect("/drafts", ok=f"Saved snippet: {title.strip()}")

    @app.post("/snippets/{snippet_id}/edit", response_model=None)
    def snippets_edit(snippet_id: int, title: str = Form(""), body: str = Form("")) -> Response:
        try:
            update_snippet(snippet_id, title, body, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            return redirect("/drafts", error=friendly_error(exc))
        return redirect("/drafts", ok="Snippet updated.")

    @app.post("/snippets/{snippet_id}/delete", response_model=None)
    def snippets_delete(snippet_id: int) -> Response:
        try:
            delete_snippet(snippet_id, db_path=app.state.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return redirect("/drafts", ok="Snippet deleted.")

    # --- Recycle bin ---------------------------------------------------------------------

    @app.post("/trash/{trash_id}/restore", response_model=None)
    def trash_restore(trash_id: int, next_url: str = Form("/crm")) -> Response:
        target = next_url if next_url in ("/crm", "/drafts", "/tasks") else "/crm"
        try:
            kind, restored_id = restore_from_trash(trash_id, db_path=app.state.db_path)
        except LookupError as exc:
            return redirect(target, error=str(exc))
        except ValueError as exc:
            return redirect(target, error=friendly_error(exc))
        if kind == "lead":
            return redirect(f"/crm/{restored_id}", ok=f"Restored lead #{restored_id} with its history and drafts.")
        return redirect(target, ok=f"Restored {kind} #{restored_id}.")

    # --- Modular routers (Tasks, Knowledge, Scorecard, Campaigns) ------------------------

    ctx = WebContext(app=app, render=render, redirect=redirect, today=today)
    app.include_router(build_tasks_router(ctx))
    app.include_router(build_knowledge_router(ctx))
    app.include_router(build_scorecard_router(ctx))
    app.include_router(build_campaigns_router(ctx))
    app.include_router(build_ask_router(ctx))

    return app
