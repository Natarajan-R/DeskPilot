"""Optional local vector embeddings and Reciprocal Rank Fusion (RRF) for hybrid search.

Uses only the Python standard library (``urllib.request``, ``array``, ``math``) so DeskPilot
stays lightweight with zero mandatory ML or native C extension dependencies. Embeddings are
strictly opt-in via ``deskpilot embed``, ``search_local_docs(..., semantic=True)``, or
``DESKPILOT_EMBED_ENABLED=true``.
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.error
import urllib.request
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.models import DocumentType

DEFAULT_EMBED_BASE_URL = "http://localhost:11434/v1"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_TIMEOUT = 60.0


class EmbeddingError(RuntimeError):
    """Raised when the local embedding endpoint fails or returns an invalid payload."""


class EmbeddingSummary(BaseModel):
    """Summary of an incremental embedding run."""

    model_config = ConfigDict(extra="forbid")

    model: str
    embedded: int = 0
    skipped: int = 0
    dims: int | None = None


class EmbeddingClient(Protocol):
    """Minimal mockable interface for local vector embedding generation."""

    model: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in the same order."""
        ...


def embed_enabled() -> bool:
    """Return True when DESKPILOT_EMBED_ENABLED is explicitly turned on."""
    raw = os.getenv("DESKPILOT_EMBED_ENABLED", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


class LocalEmbeddingClient:
    """HTTP client for OpenAI-compatible local ``/embeddings`` endpoints (Ollama / llama.cpp)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        raw_url = (
            base_url
            or os.getenv("DESKPILOT_EMBED_BASE_URL")
            or os.getenv("DESKPILOT_LLM_BASE_URL")
            or DEFAULT_EMBED_BASE_URL
        )
        self.base_url = raw_url.rstrip("/")
        self.model = model or os.getenv("DESKPILOT_EMBED_MODEL") or DEFAULT_EMBED_MODEL
        raw_timeout = os.getenv("DESKPILOT_EMBED_TIMEOUT")
        self.timeout = (
            timeout
            if timeout is not None
            else (float(raw_timeout) if raw_timeout else DEFAULT_EMBED_TIMEOUT)
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise EmbeddingError(
                f"Embedding endpoint returned HTTP {exc.code} from {url}: {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbeddingError(f"Could not reach embedding endpoint at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
            data = parsed["data"]
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            vectors = [[float(v) for v in item["embedding"]] for item in ordered]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"Unexpected response payload from embedding endpoint at {url}") from exc

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
            )
        if any(not vec or not all(math.isfinite(x) for x in vec) for vec in vectors):
            raise EmbeddingError("Embedding endpoint returned an empty or non-finite vector")
        return vectors


def pack_vector(vector: Sequence[float]) -> bytes:
    """Pack a sequence of floats into a compact little-endian float32 BLOB."""
    arr = array("f", vector)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def unpack_vector(blob: bytes) -> array:
    """Unpack a little-endian float32 BLOB back into an array('f')."""
    arr = array("f")
    arr.frombytes(blob)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return dot / denom if denom > 0.0 else 0.0


def index_embeddings(
    *,
    embedder: EmbeddingClient | None = None,
    batch_size: int = 32,
    force: bool = False,
    db_path: str | Path | None = None,
) -> EmbeddingSummary:
    """Compute and store missing chunk embeddings in ``doc_embeddings``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    client = embedder if embedder is not None else LocalEmbeddingClient()

    with get_connection(db_path) as conn:
        if force:
            rows = conn.execute(
                "SELECT id, chunk_text FROM doc_chunks ORDER BY id ASC"
            ).fetchall()
            skipped = 0
        else:
            total = int(conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0])
            rows = conn.execute(
                """
                SELECT c.id, c.chunk_text
                FROM doc_chunks c
                LEFT JOIN doc_embeddings e ON e.chunk_id = c.id AND e.model = ?
                WHERE e.chunk_id IS NULL
                ORDER BY c.id ASC
                """,
                (client.model,),
            ).fetchall()
            skipped = max(0, total - len(rows))

    summary = EmbeddingSummary(model=client.model, skipped=skipped)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [row["chunk_text"] for row in batch]
        vectors = client.embed(texts)
        now = utc_now_iso()
        with get_connection(db_path) as conn:
            for row, vec in zip(batch, vectors, strict=True):
                dims = len(vec)
                summary.dims = dims
                conn.execute(
                    """
                    INSERT INTO doc_embeddings (chunk_id, model, dims, vector, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        model = excluded.model,
                        dims = excluded.dims,
                        vector = excluded.vector,
                        created_at = excluded.created_at
                    """,
                    (int(row["id"]), client.model, dims, pack_vector(vec), now),
                )
                summary.embedded += 1

    with get_connection(db_path) as conn:
        write_audit_log(
            conn,
            "embeddings.index",
            {
                "model": summary.model,
                "embedded": summary.embedded,
                "skipped": summary.skipped,
                "dims": summary.dims,
            },
        )
    return summary


def search_semantic_chunks(
    query: str,
    *,
    top_k: int = 5,
    doc_type: DocumentType | str | None = None,
    embedder: EmbeddingClient | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return top-k chunk rows ranked by cosine similarity for ``query``."""
    if top_k < 1 or not query.strip():
        return []
    client = embedder if embedder is not None else LocalEmbeddingClient()

    sql = """
        SELECT
            c.id AS chunk_id,
            d.id AS document_id,
            d.title AS title,
            d.file_path AS file_path,
            d.doc_type AS doc_type,
            c.page_number AS page_number,
            c.chunk_text AS chunk_text,
            e.vector AS vector,
            e.dims AS dims
        FROM doc_embeddings e
        JOIN doc_chunks c ON c.id = e.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE e.model = ?
    """
    params: list[Any] = [client.model]
    if doc_type is not None:
        sql += " AND d.doc_type = ?"
        params.append(DocumentType(doc_type).value)

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        return []

    query_vec = client.embed([query.strip()])[0]
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for row in rows:
        if int(row["dims"]) != len(query_vec):
            continue
        vec = unpack_vector(row["vector"])
        score = cosine_similarity(query_vec, vec)
        if score <= 0.0:
            continue
        snippet_text = row["chunk_text"][:240]
        if len(row["chunk_text"]) > 240:
            snippet_text += "..."
        scored.append(
            (
                score,
                int(row["chunk_id"]),
                {
                    "chunk_id": int(row["chunk_id"]),
                    "document_id": int(row["document_id"]),
                    "title": row["title"],
                    "file_path": row["file_path"],
                    "doc_type": row["doc_type"],
                    "page_number": row["page_number"],
                    "snippet": snippet_text,
                    "score": round(score, 6),
                },
            )
        )
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:top_k]]


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Any]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[Any]:
    """Combine multiple ranked result lists with Reciprocal Rank Fusion (RRF)."""
    scores: dict[tuple[Any, ...], float] = {}
    items: dict[tuple[Any, ...], Any] = {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            key = (
                ("chunk", item.chunk_id)
                if getattr(item, "chunk_id", None) is not None
                else ("doc", item.document_id, item.page_number, item.snippet[:80])
            )
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in items:
                items[key] = item

    ordered = sorted(scores.items(), key=lambda pair: -pair[1])
    fused = []
    for key, rrf_score in ordered[:top_k]:
        fused.append(items[key].model_copy(update={"score": round(rrf_score, 6)}))
    return fused

