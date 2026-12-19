"""Task planner routes (/tasks)."""

from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import ValidationError

from deskpilot.models import Task, TaskPriority, TaskStatus
from deskpilot.tools import (
    add_task,
    delete_task,
    list_tasks,
    list_trash,
    update_task,
    update_task_status,
)
from deskpilot.web.helpers import clean_optional, friendly_error
from deskpilot.web.routes.context import WebContext


def build_tasks_router(ctx: WebContext) -> APIRouter:
    router = APIRouter()

    def _render_tasks(request: Request, *, status_code: int = 200, error: str | None = None) -> HTMLResponse:
        all_tasks = list_tasks(db_path=ctx.db_path)
        return ctx.render(
            request,
            "tasks.html",
            {
                "active_nav": "tasks",
                "open_tasks": [t for t in all_tasks if t.status != TaskStatus.DONE],
                "done_tasks": [t for t in all_tasks if t.status == TaskStatus.DONE],
                "priorities": list(TaskPriority),
                "statuses": list(TaskStatus),
                "today": ctx.today().isoformat(),
                "trash": list_trash("task", db_path=ctx.db_path),
                "error": error,
            },
            status_code=status_code,
        )

    @router.get("/tasks", response_class=HTMLResponse)
    def tasks_page(request: Request) -> HTMLResponse:
        return _render_tasks(request)

    @router.post("/tasks", response_model=None)
    def tasks_add(
        request: Request,
        title: str = Form(...),
        goal: str = Form(""),
        due_date: str = Form(""),
        priority: str = Form(TaskPriority.MEDIUM.value),
    ) -> Response:
        try:
            task = Task(
                title=title,
                goal=clean_optional(goal),
                due_date=clean_optional(due_date),
                priority=TaskPriority(priority),
                status=TaskStatus.TODO,
            )
            add_task(task, db_path=ctx.db_path)
        except (ValidationError, ValueError) as exc:
            return _render_tasks(request, status_code=400, error=friendly_error(exc))
        return ctx.redirect("/tasks", ok=f"Added task: {task.title}")

    @router.post("/tasks/{task_id}/done", response_model=None)
    def tasks_mark_done(task_id: int) -> Response:
        try:
            update_task_status(task_id, TaskStatus.DONE, db_path=ctx.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ctx.redirect("/tasks")

    @router.post("/tasks/{task_id}/status", response_model=None)
    def tasks_set_status(task_id: int, status: str = Form(...)) -> Response:
        try:
            update_task_status(task_id, status, db_path=ctx.db_path)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ctx.redirect("/tasks")

    @router.post("/tasks/{task_id}/edit", response_model=None)
    def tasks_edit(
        request: Request,
        task_id: int,
        title: str = Form(...),
        goal: str = Form(""),
        due_date: str = Form(""),
        priority: str = Form(TaskPriority.MEDIUM.value),
    ) -> Response:
        try:
            update_task(
                task_id,
                title=title,
                goal=goal,
                due_date=due_date,
                priority=priority,
                clear_goal=not goal.strip(),
                clear_due_date=not due_date.strip(),
                db_path=ctx.db_path,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            return _render_tasks(request, status_code=400, error=friendly_error(exc))
        return ctx.redirect("/tasks", ok="Task updated.")

    @router.post("/tasks/{task_id}/delete", response_model=None)
    def tasks_delete(task_id: int) -> Response:
        try:
            delete_task(task_id, db_path=ctx.db_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ctx.redirect("/tasks", ok="Task deleted. You can restore it under 'Recently deleted'.")

    return router

