"""Deterministic CRUD tools for tasks and goals."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import Task, TaskPriority, TaskStatus


def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        goal=row["goal"],
        title=row["title"],
        due_date=row["due_date"],
        priority=TaskPriority(row["priority"]),
        status=TaskStatus(row["status"]),
        created_at=row["created_at"],
    )


def add_task(task: Task, db_path: str | Path | None = None) -> Task:
    """Insert a validated task and record an audit entry."""
    validated = Task.model_validate(task.model_dump())
    created_at = validated.created_at or utc_now_iso()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tasks (goal, title, due_date, priority, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                validated.goal,
                validated.title,
                validated.due_date,
                validated.priority.value,
                validated.status.value,
                created_at,
            ),
        )
        task_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "task.add",
            {
                "task_id": task_id,
                "title": validated.title,
                "goal": validated.goal,
                "priority": validated.priority.value,
                "status": validated.status.value,
            },
        )
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_task(row)


def list_tasks(
    *,
    status: TaskStatus | str | None = None,
    goal: str | None = None,
    db_path: str | Path | None = None,
) -> list[Task]:
    """List tasks, optionally filtered by status and/or goal."""
    clauses: list[str] = []
    params: list[str] = []

    if status is not None:
        clauses.append("status = ?")
        params.append(TaskStatus(status).value)
    if goal is not None:
        clauses.append("goal = ?")
        params.append(goal)

    query = "SELECT * FROM tasks"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY COALESCE(due_date, '9999-12-31') ASC, id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_task(row) for row in rows]


def update_task_status(
    task_id: int,
    status: TaskStatus | str,
    *,
    db_path: str | Path | None = None,
) -> Task:
    """Update a task's status and record an audit entry."""
    new_status = TaskStatus(status)

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Task {task_id} not found")

        previous_status = existing["status"]
        conn.execute(
            "UPDATE tasks SET status = ? WHERE id = ?",
            (new_status.value, task_id),
        )
        write_audit_log(
            conn,
            "task.update_status",
            {
                "task_id": task_id,
                "from_status": previous_status,
                "to_status": new_status.value,
            },
        )
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_task(row)


def delete_task(task_id: int, *, db_path: str | Path | None = None) -> None:
    """Delete a task and record task.delete in audit_log. Raises ValueError if missing."""
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if existing is None:
            raise ValueError(f"Task {task_id} not found")

        from deskpilot.tools.trash import snapshot_to_trash  # local import avoids a cycle

        snapshot_to_trash(conn, "task", existing["title"], {"task": dict(existing)})
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        write_audit_log(
            conn,
            "task.delete",
            {
                "task_id": task_id,
                "title": existing["title"],
            },
        )



def update_task(
    task_id: int,
    *,
    title: str | None = None,
    goal: str | None = None,
    due_date: str | None = None,
    priority: TaskPriority | str | None = None,
    clear_goal: bool = False,
    clear_due_date: bool = False,
    db_path: str | Path | None = None,
) -> Task:
    """Edit a task's title/goal/due date/priority and record task.update (changed fields only)."""
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if existing is None:
            raise LookupError(f"Task {task_id} not found")
        current = _row_to_task(existing)
        updates: dict[str, object] = {}
        if title is not None:
            updates["title"] = title
        if goal is not None or clear_goal:
            updates["goal"] = (goal or "").strip() or None
        if due_date is not None or clear_due_date:
            updates["due_date"] = (due_date or "").strip() or None
        if priority is not None:
            updates["priority"] = TaskPriority(priority)
        merged = Task.model_validate({**current.model_dump(), **updates})
        conn.execute(
            "UPDATE tasks SET title = ?, goal = ?, due_date = ?, priority = ? WHERE id = ?",
            (merged.title, merged.goal, merged.due_date, merged.priority.value, task_id),
        )
        before, after = current.model_dump(mode="json"), merged.model_dump(mode="json")
        changed = {k: after[k] for k in ("title", "goal", "due_date", "priority") if before[k] != after[k]}
        write_audit_log(conn, "task.update", {"task_id": task_id, "fields": sorted(changed), "updates": changed})
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_task(row)
