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
from collections.abc import Callable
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


def embedding_prefixes(model: str) -> tuple[str, str]:
    """Return the (document, query) task prefixes the embedding model expects.

    ``nomic-embed-text`` is trained with ``search_document:`` / ``search_query:`` prefixes and
    retrieves noticeably worse without them. Override with ``DESKPILOT_EMBED_DOC_PREFIX`` and
    ``DESKPILOT_EMBED_QUERY_PREFIX`` (set them to an empty string to disable).
    """
    doc_env = os.getenv("DESKPILOT_EMBED_DOC_PREFIX")
    query_env = os.getenv("DESKPILOT_EMBED_QUERY_PREFIX")
    if "nomic" in model.lower():
        default_doc, default_query = "search_document: ", "search_query: "
    else:
        default_doc, default_query = "", ""
    return (
        doc_env if doc_env is not None else default_doc,
        query_env if query_env is not None else default_query,
    )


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
    on_progress: Callable[[int, int], None] | None = None,
) -> EmbeddingSummary:
    """Compute and store missing chunk embeddings in ``doc_embeddings``.

    Each batch is committed as it completes, so an interrupted run resumes where it stopped.
    ``on_progress(done, total)`` is called after every batch.
    """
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
    doc_prefix, _ = embedding_prefixes(client.model)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [doc_prefix + row["chunk_text"] for row in batch]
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
        if on_progress is not None:
            on_progress(summary.embedded, len(rows))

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


_VECTOR_CACHE: dict[tuple[str, str], tuple[tuple[int, str], Any, Any, Any]] = {}


def _load_matrix(conn: Any, db_key: str, model: str, dims: int) -> tuple[Any, Any, Any] | None:
    """Return (chunk_ids, doc_types, unit-normalised float32 matrix), cached per DB and model.

    The cache is refreshed whenever the number of stored vectors or the newest timestamp changes,
    so new embeddings are picked up without restarting the dashboard.
    """
    import numpy as np

    sig_row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM doc_embeddings WHERE model = ? AND dims = ?",
        (model, dims),
    ).fetchone()
    signature = (int(sig_row[0]), str(sig_row[1]))
    if signature[0] == 0:
        return None
    cached = _VECTOR_CACHE.get((db_key, model))
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2], cached[3]

    rows = conn.execute(
        """
        SELECT e.chunk_id, d.doc_type, e.vector
        FROM doc_embeddings e
        JOIN doc_chunks c ON c.id = e.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE e.model = ? AND e.dims = ?
        ORDER BY e.chunk_id
        """,
        (model, dims),
    ).fetchall()
    if not rows:
        return None
    ids = np.fromiter((int(r[0]) for r in rows), dtype=np.int64, count=len(rows))
    doc_types = np.array([r[1] or "" for r in rows], dtype=object)
    matrix = np.frombuffer(b"".join(bytes(r[2]) for r in rows), dtype="<f4").reshape(len(rows), dims)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = (matrix / norms).astype(np.float32, copy=False)
    _VECTOR_CACHE[(db_key, model)] = (signature, ids, doc_types, matrix)
    return ids, doc_types, matrix


def _numpy_available() -> bool:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def search_semantic_chunks(
    query: str,
    *,
    top_k: int = 5,
    doc_type: DocumentType | str | None = None,
    embedder: EmbeddingClient | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return top-k chunk rows ranked by cosine similarity for ``query``.

    With numpy installed, all vectors are held in one in-memory matrix and scored in a single
    matrix product (well under a second for hundreds of thousands of passages). Without numpy it
    falls back to a pure-Python scan, which is fine for small libraries.
    """
    if top_k < 1 or not query.strip():
        return []
    client = embedder if embedder is not None else LocalEmbeddingClient()
    _, query_prefix = embedding_prefixes(client.model)
    wanted_type = DocumentType(doc_type).value if doc_type is not None else None

    with get_connection(db_path) as conn:
        dims_row = conn.execute(
            "SELECT dims FROM doc_embeddings WHERE model = ? LIMIT 1", (client.model,)
        ).fetchone()
    if dims_row is None:
        return []

    query_vec = client.embed([query_prefix + query.strip()])[0]
    if len(query_vec) != int(dims_row[0]):
        return []

    if _numpy_available():
        return _search_numpy(query_vec, top_k, wanted_type, client.model, db_path)
    return _search_python(query_vec, top_k, wanted_type, client.model, db_path)


def _hit_rows(conn: Any, chunk_ids: list[int]) -> dict[int, Any]:
    if not chunk_ids:
        return {}
    marks = ",".join("?" for _ in chunk_ids)
    rows = conn.execute(
        f"""
        SELECT c.id AS chunk_id, d.id AS document_id, d.title AS title, d.file_path AS file_path,
               d.doc_type AS doc_type, c.page_number AS page_number, c.chunk_text AS chunk_text
        FROM doc_chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({marks})
        """,
        chunk_ids,
    ).fetchall()
    return {int(row["chunk_id"]): row for row in rows}


def _as_hit(row: Any, score: float) -> dict[str, Any]:
    snippet_text = row["chunk_text"][:240]
    if len(row["chunk_text"]) > 240:
        snippet_text += "..."
    return {
        "chunk_id": int(row["chunk_id"]),
        "document_id": int(row["document_id"]),
        "title": row["title"],
        "file_path": row["file_path"],
        "doc_type": row["doc_type"],
        "page_number": row["page_number"],
        "snippet": snippet_text,
        "score": round(score, 6),
    }


def _search_numpy(
    query_vec: list[float], top_k: int, wanted_type: str | None, model: str, db_path: str | Path | None
) -> list[dict[str, Any]]:
    import numpy as np

    with get_connection(db_path) as conn:
        db_key = str(conn.execute("PRAGMA database_list").fetchone()[2])
        loaded = _load_matrix(conn, db_key, model, len(query_vec))
        if loaded is None:
            return []
        ids, doc_types, matrix = loaded
        q = np.asarray(query_vec, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm == 0.0:
            return []
        scores = matrix @ (q / norm)
        if wanted_type is not None:
            scores = np.where(doc_types == wanted_type, scores, -1.0)
        count = min(top_k, len(scores))
        top = np.argpartition(-scores, count - 1)[:count]
        top = top[np.lexsort((ids[top], -scores[top]))]
        picked = [(int(ids[i]), float(scores[i])) for i in top if scores[i] > 0.0]
        rows = _hit_rows(conn, [cid for cid, _ in picked])
    return [_as_hit(rows[cid], score) for cid, score in picked if cid in rows]


def _search_python(
    query_vec: list[float], top_k: int, wanted_type: str | None, model: str, db_path: str | Path | None
) -> list[dict[str, Any]]:
    sql = """
        SELECT e.chunk_id AS chunk_id, d.doc_type AS doc_type, e.vector AS vector, e.dims AS dims
        FROM doc_embeddings e
        JOIN doc_chunks c ON c.id = e.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE e.model = ?
    """
    params: list[Any] = [model]
    if wanted_type is not None:
        sql += " AND d.doc_type = ?"
        params.append(wanted_type)
    with get_connection(db_path) as conn:
        scored: list[tuple[float, int]] = []
        for row in conn.execute(sql, params):
            if int(row["dims"]) != len(query_vec):
                continue
            score = cosine_similarity(query_vec, unpack_vector(row["vector"]))
            if score > 0.0:
                scored.append((score, int(row["chunk_id"])))
        scored.sort(key=lambda item: (-item[0], item[1]))
        picked = scored[:top_k]
        rows = _hit_rows(conn, [cid for _, cid in picked])
    return [_as_hit(rows[cid], score) for score, cid in picked if cid in rows]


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

