"""Local FTS5 document search and cache-first search router."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import get_connection
from deskpilot.embeddings import EmbeddingClient, EmbeddingError, rrf_fuse, search_semantic_chunks
from deskpilot.models import DocumentType, QueryCacheEntry
from deskpilot.tools.cache import get_cached_query

_FTS_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_FTS_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "should",
        "that", "the", "this", "to", "vs", "was", "we", "what", "when", "where", "which", "who",
        "why", "with", "would", "you", "your",
    }
)
_BULLET_PUA_RE = re.compile(r"[\uf0b7\uf0a7\uf0d8\uf076\uf0b0\uf0fc]")
_PUA_OR_REPLACEMENT_RE = re.compile(r"[\ue000-\uf8ff\ufffd]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BULLET_RE = re.compile(r"(?:•\s*){2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
MatchMode = Literal["all", "any", "auto"]
"""``all``: every word must appear. ``any``: any non-stopword may appear (BM25 ranks passages with
more of the words higher). ``auto``: ``all`` first, then topped up with ``any`` hits, so a question
written as a sentence still finds the closest passages."""


def clean_excerpt_text(text: str) -> str:
    """Replace stray PDF Private Use Area bullets/replacement glyphs and tidy whitespace."""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = _BULLET_PUA_RE.sub(" • ", cleaned)
    cleaned = _PUA_OR_REPLACEMENT_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_BULLET_RE.sub("• ", cleaned)
    return cleaned.strip()


class SearchResult(BaseModel):
    """A single BM25- or RRF-ranked local document search hit."""

    model_config = ConfigDict(extra="forbid")

    document_id: int
    chunk_id: int | None = None
    title: str | None = None
    file_path: str
    doc_type: DocumentType | None = None
    page_number: int | None = None
    snippet: str
    score: float


class SearchRouterResult(BaseModel):
    """Structured result from the cache-first search router."""

    model_config = ConfigDict(extra="forbid")

    query: str
    source: Literal["local", "cache", "miss"]
    local_results: list[SearchResult] = Field(default_factory=list)
    cache_entry: QueryCacheEntry | None = None


def sanitize_fts_query(query: str, match_mode: MatchMode = "all") -> str:
    """Convert arbitrary user text into a safe SQLite FTS5 MATCH expression."""
    if match_mode not in ("all", "any"):
        raise ValueError(f"match_mode must be 'all' or 'any', got {match_mode!r}")
    # ``auto`` is resolved by ``_fts_search`` into an ``all`` pass and an ``any`` pass.

    tokens = _FTS_TOKEN_RE.findall(query)
    if match_mode == "any":
        tokens = [token for token in tokens if token.lower() not in _FTS_STOPWORDS]
    if not tokens:
        return ""
    joiner = " AND " if match_mode == "all" else " OR "
    return joiner.join(f'"{token}"' for token in tokens)


def _fts_search(
    query: str,
    top_k: int,
    doc_type: DocumentType | str | None,
    match_mode: MatchMode,
    db_path: str | Path | None,
) -> list[SearchResult]:
    if match_mode == "auto":
        strict = _fts_search(query, top_k, doc_type, "all", db_path)
        if len(strict) >= top_k:
            return strict
        seen = {hit.chunk_id for hit in strict}
        loose = [
            hit
            for hit in _fts_search(query, top_k + len(strict), doc_type, "any", db_path)
            if hit.chunk_id not in seen
        ]
        return strict + loose[: top_k - len(strict)]
    fts_query = sanitize_fts_query(query, match_mode=match_mode)
    if not fts_query:
        return []

    sql = """
        SELECT
            c.id AS chunk_id,
            d.id AS document_id,
            d.title AS title,
            d.file_path AS file_path,
            d.doc_type AS doc_type,
            c.page_number AS page_number,
            snippet(doc_chunks_fts, 0, '[', ']', '...', 32) AS snippet,
            bm25(doc_chunks_fts) AS rank_score
        FROM doc_chunks_fts
        JOIN doc_chunks c ON c.id = doc_chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE doc_chunks_fts MATCH ?
    """
    params: list[str | int] = [fts_query]

    if doc_type is not None:
        sql += " AND d.doc_type = ?"
        params.append(DocumentType(doc_type).value)

    sql += " ORDER BY rank_score ASC, c.id ASC LIMIT ?"
    params.append(top_k)

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        SearchResult(
            document_id=row["document_id"],
            chunk_id=row["chunk_id"],
            title=row["title"],
            file_path=row["file_path"],
            doc_type=DocumentType(row["doc_type"]) if row["doc_type"] is not None else None,
            page_number=row["page_number"],
            snippet=clean_excerpt_text(row["snippet"]),
            score=round(-float(row["rank_score"]), 6),
        )
        for row in rows
    ]


def search_local_docs(
    query: str,
    top_k: int = 5,
    doc_type: DocumentType | str | None = None,
    match_mode: MatchMode = "auto",
    semantic: bool = False,
    embedder: EmbeddingClient | None = None,
    db_path: str | Path | None = None,
) -> list[SearchResult]:
    """Search indexed local document chunks via FTS5 BM25, or hybrid FTS5 + embeddings (RRF)."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    candidate_k = max(top_k * 2, 10) if semantic else top_k
    fts_hits = _fts_search(query, candidate_k, doc_type, match_mode, db_path)
    if not semantic:
        return fts_hits

    try:
        raw_sem = search_semantic_chunks(
            query,
            top_k=candidate_k,
            doc_type=doc_type,
            embedder=embedder,
            db_path=db_path,
        )
    except EmbeddingError:
        return fts_hits[:top_k]

    if not raw_sem:
        return fts_hits[:top_k]

    sem_hits = [
        SearchResult(
            document_id=item["document_id"],
            chunk_id=item["chunk_id"],
            title=item["title"],
            file_path=item["file_path"],
            doc_type=DocumentType(item["doc_type"]) if item["doc_type"] is not None else None,
            page_number=item["page_number"],
            snippet=clean_excerpt_text(item["snippet"]),
            score=item["score"],
        )
        for item in raw_sem
    ]
    return rrf_fuse([fts_hits, sem_hits], top_k=top_k)


def search_router(
    query: str,
    *,
    top_k: int = 5,
    doc_type: DocumentType | str | None = None,
    semantic: bool = False,
    embedder: EmbeddingClient | None = None,
    now: datetime | None = None,
    db_path: str | Path | None = None,
) -> SearchRouterResult:
    """Resolve a query: exact local matches, then a cached web result for this exact query,
    then the closest partial local matches, else miss.

    The cache check sits between the strict and the loose local pass so an earlier web answer
    for the same query is not shadowed by passages that only share a word or two with it.
    """
    common = {"top_k": top_k, "doc_type": doc_type, "semantic": semantic, "embedder": embedder, "db_path": db_path}
    strict = search_local_docs(query, match_mode="all", **common)
    if strict:
        return SearchRouterResult(query=query, source="local", local_results=strict)

    cached = get_cached_query(query, now=now, db_path=db_path)
    if cached is not None:
        return SearchRouterResult(query=query, source="cache", cache_entry=cached)

    loose = search_local_docs(query, match_mode="any", **common)
    if loose:
        return SearchRouterResult(query=query, source="local", local_results=loose)

    return SearchRouterResult(query=query, source="miss")
