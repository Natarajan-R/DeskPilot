"""Local TTL-aware query cache tools."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import QueryCacheEntry


def normalize_query(query_text: str) -> str:
    """Normalize query text so equivalent queries map to one cache key."""
    return " ".join(query_text.strip().lower().split())


def _parse_utc_timestamp(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _row_to_cache_entry(row: sqlite3.Row) -> QueryCacheEntry:
    return QueryCacheEntry(
        id=row["id"],
        query_text=row["query_text"],
        summary=row["summary"],
        sources_json=row["sources_json"],
        ttl_days=row["ttl_days"],
        created_at=row["created_at"],
    )


def save_cached_query(
    entry: QueryCacheEntry,
    db_path: str | Path | None = None,
) -> QueryCacheEntry:
    """Upsert a validated query cache entry without duplicates and log the write."""
    validated = QueryCacheEntry.model_validate(entry.model_dump())
    key = normalize_query(validated.query_text)
    if not key:
        raise ValueError("query_text must not be empty")
    created_at = validated.created_at or utc_now_iso()

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO query_cache (query_text, summary, sources_json, ttl_days, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(query_text) DO UPDATE SET
                summary = excluded.summary,
                sources_json = excluded.sources_json,
                ttl_days = excluded.ttl_days,
                created_at = excluded.created_at
            """,
            (key, validated.summary, validated.sources_json, validated.ttl_days, created_at),
        )
        row = conn.execute(
            "SELECT * FROM query_cache WHERE query_text = ?",
            (key,),
        ).fetchone()
        write_audit_log(
            conn,
            "cache.save",
            {
                "cache_id": row["id"],
                "query_text": key,
                "ttl_days": validated.ttl_days,
            },
        )
    return _row_to_cache_entry(row)


def get_cached_query(
    query_text: str,
    *,
    now: datetime | None = None,
    db_path: str | Path | None = None,
) -> QueryCacheEntry | None:
    """Fetch a cached query entry if present and still within its TTL."""
    key = normalize_query(query_text)
    if not key:
        return None

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM query_cache WHERE query_text = ?",
            (key,),
        ).fetchone()

    if row is None:
        return None

    entry = _row_to_cache_entry(row)
    current = (
        datetime.now(timezone.utc)
        if now is None
        else (now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc))
    )
    created = _parse_utc_timestamp(entry.created_at or "")
    expires_at = created + timedelta(days=entry.ttl_days)
    if current >= expires_at:
        return None
    return entry

