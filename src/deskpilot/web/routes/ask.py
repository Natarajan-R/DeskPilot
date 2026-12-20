"""Ask your library routes (/ask): grounded Q&A over the local knowledge base."""

from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from deskpilot.ask import ask, delete_conversation, get_conversation, library_status, list_conversations
from deskpilot.tools.web_search import web_search_enabled
from deskpilot.web.helpers import friendly_error
from deskpilot.web.routes.context import WebContext


def _web_available() -> bool:
    import os

    return web_search_enabled() and bool(os.getenv("TAVILY_API_KEY", "").strip())


def build_ask_router(ctx: WebContext) -> APIRouter:
    router = APIRouter()

    @router.get("/ask", response_class=HTMLResponse)
    def ask_page(request: Request) -> HTMLResponse:
        conversation = None
        raw_id = request.query_params.get("c", "")
        if raw_id:
            try:
                conversation = get_conversation(int(raw_id), db_path=ctx.db_path)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail="Conversation not found.") from exc
        return ctx.render(
            request,
            "ask.html",
            {
                "active_nav": "ask",
                "conversation": conversation,
                "conversations": list_conversations(db_path=ctx.db_path),
                "status": library_status(db_path=ctx.db_path),
                "web_available": _web_available(),
                "allow_general": request.query_params.get("general", "1") != "0",
            },
        )

    @router.post("/ask", response_model=None)
    async def ask_submit(
        question: str = Form(""),
        conversation_id: str = Form(""),
        allow_general: str = Form(""),
        include_web: str = Form(""),
    ) -> Response:
        conv_id = int(conversation_id) if conversation_id.strip().isdigit() else None
        general = bool(allow_general)
        target = f"/ask?c={conv_id}" if conv_id else "/ask"
        try:
            result = await run_in_threadpool(
                ask,
                question,
                conversation_id=conv_id,
                allow_general=general,
                include_web=bool(include_web) and _web_available(),
                llm=ctx.app.state.llm,
                db_path=ctx.db_path,
            )
        except ValueError as exc:
            return ctx.redirect(target, error=friendly_error(exc))
        url = f"/ask?c={result.conversation_id}" + ("" if general else "&general=0") + f"#m{result.message_id}"
        if result.warning:
            return ctx.redirect(url, warn=result.warning)
        return ctx.redirect(url)

    @router.post("/ask/{conversation_id}/delete", response_model=None)
    def ask_delete(conversation_id: int) -> Response:
        if not delete_conversation(conversation_id, db_path=ctx.db_path):
            return ctx.redirect("/ask", error="Conversation not found.")
        return ctx.redirect("/ask", ok="Conversation deleted.")

    return router
