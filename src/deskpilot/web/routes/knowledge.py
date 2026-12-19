"""Knowledge Base routes (/knowledge)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response

from deskpilot.tools import (
    FolderBusyError,
    WebSearchError,
    add_watched_folder,
    has_active_jobs,
    list_watched_folders,
    remove_watched_folder,
    search_local_docs,
    search_web,
    start_index_job,
)
from deskpilot.web.helpers import clean_optional, friendly_error
from deskpilot.web.routes.context import WebContext


def _job_message(prefix: str, job: Any) -> tuple[str | None, str | None]:
    if job.status in ("queued", "running"):
        return f"{prefix} — indexing in the background; this page refreshes until it finishes.", None
    if job.status == "failed":
        return None, f"{prefix} — indexing failed: {job.error}"
    s = job.summary or {}
    text = (
        f"{prefix} — Indexed: {s.get('indexed', 0)}, Updated: {s.get('updated', 0)}, "
        f"Skipped: {s.get('skipped', 0)}, Removed: {s.get('removed', 0)}, Chunks: {s.get('chunks_written', 0)}."
    )
    warnings = []
    if s.get("zero_text_pdfs"):
        warnings.append(f"{len(s['zero_text_pdfs'])} zero-text PDF(s) skipped")
    if s.get("skipped_errors"):
        warnings.append(f"{len(s['skipped_errors'])} unreadable file(s) skipped")
    return text, ("; ".join(warnings) or None)


def build_knowledge_router(ctx: WebContext) -> APIRouter:
    router = APIRouter()

    def _render_knowledge(
        request: Request,
        *,
        query: str = "",
        include_web: bool = False,
        status_code: int = 200,
        error: str | None = None,
    ) -> HTMLResponse:
        folders = list_watched_folders(db_path=ctx.db_path)
        cleaned_query = query.strip()
        search_results = (
            search_local_docs(cleaned_query, top_k=10, db_path=ctx.db_path) if cleaned_query else []
        )
        web_result = None
        web_error: str | None = None
        if cleaned_query and include_web:
            try:
                web_result = search_web(cleaned_query, db_path=ctx.db_path)
            except WebSearchError as exc:
                web_error = str(exc)
        return ctx.render(
            request,
            "knowledge.html",
            {
                "active_nav": "knowledge",
                "folders": folders,
                "total_docs": sum(f.document_count for f in folders),
                "total_chunks": sum(f.chunk_count for f in folders),
                "query": cleaned_query,
                "include_web": include_web,
                "search_results": search_results,
                "web_result": web_result,
                "web_error": web_error,
                "jobs_active": has_active_jobs(db_path=ctx.db_path),
                "error": error,
            },
            status_code=status_code,
        )

    @router.get("/knowledge", response_class=HTMLResponse)
    def knowledge_page(request: Request, q: str = Query(default=""), web: str = Query(default="")) -> HTMLResponse:
        include_web = web.strip().lower() in ("1", "true", "on", "yes")
        return _render_knowledge(request, query=q, include_web=include_web)

    @router.post("/knowledge/add", response_model=None)
    def knowledge_add_folder(request: Request, path: str = Form(...), label: str = Form("")) -> Response:
        try:
            folder = add_watched_folder(path, label=clean_optional(label), db_path=ctx.db_path)
        except (ValueError, OSError) as exc:
            return _render_knowledge(request, status_code=400, error=friendly_error(exc))
        job = start_index_job(folder.id, db_path=ctx.db_path, background=ctx.background_jobs)
        ok, warn = _job_message(f"Added '{folder.label or folder.path}'", job)
        if ok is None:
            return ctx.redirect("/knowledge", error=warn)
        return ctx.redirect("/knowledge", ok=ok, warn=warn)

    @router.post("/knowledge/{folder_id}/index", response_model=None)
    def knowledge_reindex_folder(folder_id: int) -> Response:
        try:
            job = start_index_job(folder_id, db_path=ctx.db_path, background=ctx.background_jobs)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        prefix = "Re-index" if job.status in ("queued", "running") else "Re-index complete"
        ok, warn = _job_message(prefix, job)
        if ok is None:
            return ctx.redirect("/knowledge", error=warn)
        return ctx.redirect("/knowledge", ok=ok, warn=warn)

    @router.post("/knowledge/{folder_id}/delete", response_model=None)
    def knowledge_delete_folder(folder_id: int) -> Response:
        try:
            remove_watched_folder(folder_id, db_path=ctx.db_path)
        except FolderBusyError as exc:
            return ctx.redirect("/knowledge", error=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ctx.redirect("/knowledge", ok="Folder removed (indexed content kept searchable).")

    return router

