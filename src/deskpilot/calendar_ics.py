"""Read-only local .ics calendar reader.

Uses `icalendar` + `recurring-ical-events` so recurring meetings (RRULE/RDATE/EXDATE and
modified instances), TZID timezones, floating times, multi-day events, and cancelled events
are handled correctly. All times are converted to the user's local timezone
(DESKPILOT_TIMEZONE or the system zone).
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import recurring_ical_events
from icalendar import Calendar
from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import local_tz

logger = logging.getLogger(__name__)


class CalendarAttendee(BaseModel):
    """An attendee (or organizer) of a calendar event."""

    model_config = ConfigDict(extra="forbid")

    email: str
    name: str | None = None
    is_organizer: bool = False


class CalendarEvent(BaseModel):
    """A single (possibly recurring-instance) calendar event, in local time."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    start: str
    end: str | None = None
    all_day: bool = False
    location: str | None = None
    description: str | None = None
    attendees: list[CalendarAttendee] = Field(default_factory=list)


def _text(component: Any, key: str) -> str | None:
    value = component.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_local(value: date | datetime) -> tuple[datetime | date, bool]:
    """Return (local datetime or date, all_day)."""
    tz = local_tz()
    if isinstance(value, datetime):
        if value.tzinfo is None:  # floating time: interpret in the user's zone
            return value.replace(tzinfo=tz), False
        return value.astimezone(tz), False
    return value, True


def _attendees(component: Any) -> list[CalendarAttendee]:
    found: list[CalendarAttendee] = []
    seen: set[str] = set()

    def _add(prop: Any, organizer: bool) -> None:
        raw = str(prop).strip()
        if raw.lower().startswith("mailto:"):
            raw = raw[7:]
        email = raw.strip()
        if "@" not in email or email.lower() in seen:
            return
        seen.add(email.lower())
        params = getattr(prop, "params", {}) or {}
        name = str(params.get("CN", "")).strip().strip('"') or None
        found.append(CalendarAttendee(email=email, name=name, is_organizer=organizer))

    organizer = component.get("ORGANIZER")
    if organizer is not None:
        _add(organizer, True)
    attendees = component.get("ATTENDEE")
    if attendees is not None:
        for prop in attendees if isinstance(attendees, list) else [attendees]:
            _add(prop, False)
    return found


def _event_from_component(component: Any) -> CalendarEvent | None:
    status = (_text(component, "STATUS") or "").upper()
    if status == "CANCELLED":
        return None
    dtstart = component.get("DTSTART")
    if dtstart is None:
        return None
    start_local, all_day = _to_local(dtstart.dt)
    end_local: datetime | date | None = None
    dtend = component.get("DTEND")
    if dtend is not None:
        end_local, _ = _to_local(dtend.dt)
    elif component.get("DURATION") is not None:
        end_local = start_local + component.get("DURATION").dt

    return CalendarEvent(
        summary=_text(component, "SUMMARY") or "(Untitled event)",
        start=start_local.isoformat(),
        end=end_local.isoformat() if end_local is not None else None,
        all_day=all_day,
        location=_text(component, "LOCATION"),
        description=_text(component, "DESCRIPTION"),
        attendees=_attendees(component),
    )


def _sort_key(event: CalendarEvent) -> tuple[int, str, str]:
    if event.all_day:
        return (0, event.start, event.summary.lower())
    return (1, event.start, event.summary.lower())


def _events_between(calendar: Any, start_day: date, end_day: date) -> list[CalendarEvent]:
    tz = local_tz()
    window_start = datetime.combine(start_day, time.min, tzinfo=tz)
    window_end = datetime.combine(end_day + timedelta(days=1), time.min, tzinfo=tz)
    events: list[CalendarEvent] = []
    for component in recurring_ical_events.of(calendar).between(window_start, window_end):
        event = _event_from_component(component)
        if event is not None:
            events.append(event)
    events.sort(key=_sort_key)
    return events


def parse_ics_range(ics_text: str, start_day: date, end_day: date) -> list[CalendarEvent]:
    """Return event instances overlapping [start_day, end_day] (inclusive, local dates)."""
    return _events_between(Calendar.from_ical(ics_text), start_day, end_day)


# Parsed calendars keyed by (path, mtime_ns, size): large exported calendars are parsed
# once and reused until the file changes, so the dashboard stays fast.
_CALENDAR_CACHE: dict[str, tuple[tuple[int, int], Any]] = {}
_CALENDAR_CACHE_LOCK = threading.Lock()


def _load_calendar(path: Path) -> Any:
    stat = path.stat()
    signature = (stat.st_mtime_ns, stat.st_size)
    key = str(path.resolve())
    with _CALENDAR_CACHE_LOCK:
        cached = _CALENDAR_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    content = path.read_text(encoding="utf-8", errors="replace")
    calendar = Calendar.from_ical(content)
    with _CALENDAR_CACHE_LOCK:
        _CALENDAR_CACHE[key] = (signature, calendar)
    return calendar


def parse_ics_events(ics_text: str, target_date: date | str) -> list[CalendarEvent]:
    """Parse ICS content and return event instances occurring on target_date (local date)."""
    day = target_date if isinstance(target_date, date) else date.fromisoformat(target_date)
    return parse_ics_range(ics_text, day, day)


def _resolve_ics_paths(ics_paths: Iterable[str | Path] | None) -> list[Path]:
    if ics_paths is not None:
        return [Path(path).expanduser() for path in ics_paths]

    env_value = os.getenv("DESKPILOT_CALENDAR_ICS", "").strip()
    if not env_value:
        return []

    raw_items: list[str] = []
    for chunk in env_value.split(os.pathsep):
        for piece in chunk.split(","):
            stripped = piece.strip()
            if stripped:
                raw_items.append(stripped)
    return [Path(item).expanduser() for item in raw_items]


def format_event_time(event: CalendarEvent) -> str:
    """Format a CalendarEvent start/end time (local time) concisely for display."""
    if event.all_day:
        return "All day"
    start_dt = datetime.fromisoformat(event.start)
    start_str = start_dt.strftime("%H:%M")
    if event.end:
        end_dt = datetime.fromisoformat(event.end)
        end_str = end_dt.strftime("%H:%M")
        if end_dt.date() != start_dt.date():
            end_str = end_dt.strftime("%a %H:%M")
        return f"{start_str}–{end_str}"
    return start_str


def load_calendar_range(
    start_day: date,
    end_day: date,
    ics_paths: Iterable[str | Path] | None = None,
) -> list[CalendarEvent]:
    """Load event instances in a local date range from one or more .ics files.

    Missing, unreadable, or malformed files are logged and skipped.
    """
    paths = _resolve_ics_paths(ics_paths)
    combined: list[CalendarEvent] = []
    for path in paths:
        if not path.exists() or not path.is_file():
            logger.warning("Calendar .ics file not found (skipping): %s", path)
            continue
        try:
            calendar = _load_calendar(path)
        except OSError as exc:
            logger.warning("Could not read calendar .ics file %s: %s", path, exc)
            continue
        except Exception as exc:  # malformed calendars must never break the brief
            logger.warning("Could not parse calendar .ics file %s: %s", path, exc)
            continue
        try:
            combined.extend(_events_between(calendar, start_day, end_day))
        except Exception as exc:  # malformed calendars must never break the brief
            logger.warning("Could not parse calendar .ics file %s: %s", path, exc)
    combined.sort(key=_sort_key)
    return combined


def load_calendar_events(
    target_date: date | str,
    ics_paths: Iterable[str | Path] | None = None,
) -> list[CalendarEvent]:
    """Load events for target_date from one or more local .ics files."""
    day = target_date if isinstance(target_date, date) else date.fromisoformat(target_date)
    return load_calendar_range(day, day, ics_paths=ics_paths)
