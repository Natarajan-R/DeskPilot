"""Campaign management routes (/campaigns)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import ValidationError

from deskpilot.models import Campaign, Offer
from deskpilot.tools import (
    add_campaign,
    campaign_metrics,
    delete_campaign,
    get_campaign,
    update_campaign,
)
from deskpilot.web.helpers import clean_optional, friendly_error
from deskpilot.web.routes.context import WebContext


def _campaign_from_form(form: Any) -> Campaign:
    def text(key: str) -> str | None:
        return clean_optional(str(form.get(key) or ""))

    offer_value = text("offer")
    return Campaign(
        name=str(form.get("name") or "").strip(),
        channel=text("channel"),
        offer=Offer(offer_value) if offer_value else None,
        start_date=text("start_date"),
        end_date=text("end_date"),
        notes=text("notes"),
    )


def build_campaigns_router(ctx: WebContext) -> APIRouter:
    router = APIRouter()

    def _render_campaigns(
        request: Request,
        *,
        status_code: int = 200,
        error: str | None = None,
        form: dict[str, Any] | None = None,
    ) -> HTMLResponse:
        return ctx.render(
            request,
            "campaigns.html",
            {
                "active_nav": "campaigns",
                "metrics": campaign_metrics(db_path=ctx.db_path),
                "offers": list(Offer),
                "form": form or {},
                "error": error,
            },
            status_code=status_code,
        )

    @router.get("/campaigns", response_class=HTMLResponse)
    def campaigns_page(request: Request) -> HTMLResponse:
        return _render_campaigns(request)

    @router.post("/campaigns", response_model=None)
    async def campaigns_add(request: Request) -> Response:
        form = await request.form()
        try:
            campaign = add_campaign(_campaign_from_form(form), db_path=ctx.db_path)
        except (ValidationError, ValueError) as exc:
            return _render_campaigns(
                request,
                status_code=400,
                error=friendly_error(exc),
                form={k: str(v) for k, v in form.items()},
            )
        return ctx.redirect(
            "/campaigns",
            ok=f"Campaign '{campaign.name}' created. Assign leads on their pages, or pick it when importing a CSV.",
        )

    @router.post("/campaigns/{campaign_id}/edit", response_model=None)
    async def campaigns_edit(request: Request, campaign_id: int) -> Response:
        form = await request.form()
        try:
            campaign = update_campaign(campaign_id, _campaign_from_form(form), db_path=ctx.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            return _render_campaigns(request, status_code=400, error=friendly_error(exc))
        return ctx.redirect("/campaigns", ok=f"Campaign '{campaign.name}' updated.")

    @router.post("/campaigns/{campaign_id}/delete", response_model=None)
    def campaigns_delete(campaign_id: int) -> Response:
        try:
            existing = get_campaign(campaign_id, db_path=ctx.db_path)
            detached = delete_campaign(campaign_id, db_path=ctx.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        name = existing.name if existing else f"#{campaign_id}"
        return ctx.redirect("/campaigns", ok=f"Deleted campaign '{name}'; {detached} lead(s) kept without a campaign.")

    return router

