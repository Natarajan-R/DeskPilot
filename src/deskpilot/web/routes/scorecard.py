"""Scorecard and funnel analytics routes (/scorecard)."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from deskpilot.tools import compute_funnel, compute_scorecard, compute_weekly_trend
from deskpilot.web.helpers import TREND_WEEKS
from deskpilot.web.routes.context import WebContext


def build_scorecard_router(ctx: WebContext) -> APIRouter:
    router = APIRouter()

    @router.get("/scorecard", response_class=HTMLResponse)
    def scorecard_page(request: Request, days_raw: str = Query(default="7", alias="days")) -> HTMLResponse:
        # A hand-edited or stale ?days= value falls back to the default instead of a raw 422.
        try:
            days = min(max(int(days_raw), 1), 365)
        except ValueError:
            days = 7
        summary = compute_scorecard(days=days, as_of=ctx.as_of, db_path=ctx.db_path)
        trend = compute_weekly_trend(TREND_WEEKS, as_of=ctx.as_of, db_path=ctx.db_path)
        trend_max = max([1] + [max(p.outreach_sent, p.outreach_target) for p in trend])
        funnel = compute_funnel(db_path=ctx.db_path)
        return ctx.render(
            request,
            "scorecard.html",
            {
                "active_nav": "scorecard",
                "summary": summary,
                "trend": trend,
                "trend_max": trend_max,
                "funnel": funnel,
                "funnel_max": max([1] + [step.reached for step in funnel.steps]),
            },
        )

    return router

