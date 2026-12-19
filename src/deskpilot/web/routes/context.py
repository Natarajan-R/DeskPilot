"""Shared request/rendering context passed to DeskPilot FastAPI routers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse


@dataclass(frozen=True)
class WebContext:
    """Thin bundle of app-scoped dependencies shared by extracted route modules."""

    app: FastAPI
    render: Callable[..., HTMLResponse]
    redirect: Callable[..., RedirectResponse]
    today: Callable[[], date]

    @property
    def db_path(self) -> Any:
        return self.app.state.db_path

    @property
    def as_of(self) -> Any:
        return self.app.state.as_of

    @property
    def background_jobs(self) -> bool:
        return bool(self.app.state.background_jobs)

    def url_for(self, request: Request, name: str, **params: Any) -> str:
        return str(request.url_for(name, **params))

