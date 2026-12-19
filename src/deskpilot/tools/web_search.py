"""Opt-in live web search tool backed by Tavily and SQLite query_cache."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import QueryCacheEntry
from deskpilot.tools.cache import get_cached_query, normalize_query, save_cached_query
from deskpilot.tools.search import clean_excerpt_text

TAVILY_API_URL = "https://api.tavily.com/search"
DEFAULT_WEB_TTL_HOURS = 24
DEFAULT_WEB_TIMEOUT = 15.0


class WebSearchError(RuntimeError):
    """Raised when opt-in web search cannot complete due to config or network issues."""


class WebSearchItem(BaseModel):
    """A single normalized web search result."""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str
    fetched_at: str


class WebSearchResult(BaseModel):
    """Structured result from search_web, indicating live vs query_cache origin."""

    model_config = ConfigDict(extra="forbid")

    query: str
    normalized_query: str
    cached: bool
    fetched_at: str
    results: list[WebSearchItem] = Field(default_factory=list)


def web_search_enabled() -> bool:
    """Live web search is allowed unless DESKPILOT_WEB_SEARCH_ENABLED is set to a false value."""
    raw = os.getenv("DESKPILOT_WEB_SEARCH_ENABLED", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_cached_items(sources_json: str | None, fallback_ts: str) -> list[WebSearchItem] | None:
    if not sources_json:
        return None
    try:
        raw = json.loads(sources_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, list):
        return None

    items: list[WebSearchItem] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        url = entry.get("url")
        if not isinstance(url, str) or not url:
            return None
        if not url.lower().startswith(("http://", "https://")):
            continue
        items.append(
            WebSearchItem(
                title=str(entry.get("title") or url),
                url=url,
                snippet=clean_excerpt_text(str(entry.get("snippet") or "")),
                fetched_at=str(entry.get("fetched_at") or fallback_ts),
            )
        )
    return items


def search_web(
    query: str,
    *,
    max_results: int = 5,
    ttl_hours: int = DEFAULT_WEB_TTL_HOURS,
    api_key: str | None = None,
    timeout: float = DEFAULT_WEB_TIMEOUT,
    now: datetime | None = None,
    db_path: str | Path | None = None,
) -> WebSearchResult:
    """Search Tavily with SQLite query_cache lookup first.

    Returns cached results when present and younger than ttl_hours without making
    any HTTP request. Logs `search.web` to audit_log on every live call.
    """
    if max_results < 1:
        raise ValueError("max_results must be >= 1")
    if ttl_hours < 0:
        raise ValueError("ttl_hours must be >= 0")

    key = normalize_query(query)
    if not key:
        raise ValueError("query must not be empty")

    current = (
        datetime.now(timezone.utc)
        if now is None
        else (now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc))
    )

    if ttl_hours > 0:
        cached = get_cached_query(key, now=current, db_path=db_path)
        if cached is not None:
            cached_dt = _parse_utc(cached.created_at)
            if cached_dt is not None and current < cached_dt + timedelta(hours=ttl_hours):
                items = _parse_cached_items(cached.sources_json, cached.created_at or "")
                if items is not None:
                    return WebSearchResult(
                        query=query.strip(),
                        normalized_query=key,
                        cached=True,
                        fetched_at=cached.created_at or utc_now_iso(),
                        results=items,
                    )

    if not web_search_enabled():
        raise WebSearchError(
            "Live web search is disabled (DESKPILOT_WEB_SEARCH_ENABLED=false). "
            "Cached results are still shown when available."
        )

    resolved_key = (api_key if api_key is not None else os.getenv("TAVILY_API_KEY", "")).strip()
    if not resolved_key:
        raise WebSearchError(
            "Live web search is unavailable because TAVILY_API_KEY is not set. "
            "Add it to your .env file to enable opt-in web search."
        )

    payload = json.dumps(
        {
            "query": query.strip(),
            "max_results": max_results,
            "include_answer": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        TAVILY_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise WebSearchError(
            f"Web search provider returned HTTP {exc.code} ({exc.reason})."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WebSearchError(
            "Could not reach the web search service. Check your internet connection."
        ) from exc

    try:
        parsed = json.loads(body)
        raw_results = parsed.get("results", [])
    except (json.JSONDecodeError, AttributeError) as exc:
        raise WebSearchError("Unexpected response payload from web search provider.") from exc

    if not isinstance(raw_results, list):
        raise WebSearchError("Unexpected results format from web search provider.")

    fetched_at = current.replace(microsecond=0).isoformat()
    items: list[WebSearchItem] = []
    for entry in raw_results[:max_results]:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            continue  # never render javascript:/data: links from a third-party API
        title = clean_excerpt_text(str(entry.get("title") or url)) or url
        snippet = clean_excerpt_text(str(entry.get("content") or entry.get("snippet") or ""))
        items.append(
            WebSearchItem(
                title=title,
                url=url,
                snippet=snippet,
                fetched_at=fetched_at,
            )
        )

    summary = (
        "\n".join(f"- {item.title}: {item.snippet or item.url}" for item in items)
        if items
        else "No web results returned."
    )
    ttl_days = 0 if ttl_hours == 0 else max(1, (ttl_hours + 23) // 24)
    save_cached_query(
        QueryCacheEntry(
            query_text=key,
            summary=summary,
            sources_json=json.dumps([item.model_dump() for item in items], ensure_ascii=False),
            ttl_days=ttl_days,
            created_at=fetched_at,
        ),
        db_path=db_path,
    )
    with get_connection(db_path) as conn:
        write_audit_log(
            conn,
            "search.web",
            {
                "query": key,
                "provider": "tavily",
                "result_count": len(items),
                "ttl_hours": ttl_hours,
            },
        )

    return WebSearchResult(
        query=query.strip(),
        normalized_query=key,
        cached=False,
        fetched_at=fetched_at,
        results=items,
    )

