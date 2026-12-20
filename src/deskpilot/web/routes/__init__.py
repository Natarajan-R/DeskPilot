"""Modular FastAPI APIRouter builders for the DeskPilot web dashboard."""

from deskpilot.web.routes.ask import build_ask_router
from deskpilot.web.routes.campaigns import build_campaigns_router
from deskpilot.web.routes.context import WebContext
from deskpilot.web.routes.knowledge import build_knowledge_router
from deskpilot.web.routes.scorecard import build_scorecard_router
from deskpilot.web.routes.tasks import build_tasks_router

__all__ = [
    "WebContext",
    "build_ask_router",
    "build_campaigns_router",
    "build_knowledge_router",
    "build_scorecard_router",
    "build_tasks_router",
]

