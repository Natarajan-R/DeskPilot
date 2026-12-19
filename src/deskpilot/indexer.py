"""Incremental local document indexer for PDF, EPUB, Markdown, and text files."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import get_connection, resolve_db_path, secure_file, utc_now_iso, write_audit_log
from deskpilot.models import DocumentType
from deskpilot.tools.search import clean_excerpt_text

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".md", ".txt"}
PAGINATED_EXTENSIONS = {".pdf", ".epub"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv"}

DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 250

_MD_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


class SkippedFileError(BaseModel):
    """Details of a file skipped because it could not be read or parsed."""

    model_config = ConfigDict(extra="forbid")

    file_path: str
    reason: str


class IndexSummary(BaseModel):
    """Summary of an incremental indexing run."""

    model_config = ConfigDict(extra="forbid")

    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    chunks_written: int = 0
    zero_text_pdfs: list[str] = Field(default_factory=list)
    skipped_errors: list[SkippedFileError] = Field(default_factory=list)
    missing_folders: list[str] = Field(default_factory=list)
    removed: int = 0


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks (~500 tokens each by default)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            search_floor = start + (chunk_size * 3) // 4
            boundary = max(
                cleaned.rfind("\n", search_floor, end),
                cleaned.rfind(" ", search_floor, end),
            )
            if boundary > search_floor:
                end = boundary

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def _iter_indexable_files(folder: Path) -> list[Path]:
    discovered: list[Path] = []
    root = folder.resolve()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIP_DIRS and not name.startswith(".")
        )
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            path = Path(dirpath) / filename
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                # A symlink pointing outside the watched folder: never index it.
                logger.warning("Skipping %s: it links outside the watched folder", path)
                continue
            discovered.append(resolved)
    return discovered


def _extract_paginated_pages(file_path: Path) -> tuple[str | None, int, list[tuple[int, str]]]:
    with pymupdf.open(file_path) as doc:
        if doc.needs_pass or (doc.is_encrypted and not doc.authenticate("")):
            raise ValueError("Encrypted document requires a password")

        page_count = doc.page_count
        raw_title = (doc.metadata or {}).get("title") or ""
        title = raw_title.strip() or None
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(doc, start=1):
            text = clean_excerpt_text(page.get_text("text"))
            if text:
                pages.append((idx, text))
    return title, page_count, pages


def _extract_text_file(file_path: Path) -> tuple[str, list[tuple[int | None, str]]]:
    content = file_path.read_text(encoding="utf-8", errors="replace").strip()
    title = file_path.stem
    if file_path.suffix.lower() == ".md":
        match = _MD_HEADING_RE.search(content)
        if match:
            title = match.group(1).strip()
    pages: list[tuple[int | None, str]] = [(None, content)] if content else []
    return title, pages


def _delete_document_chunks(conn: sqlite3.Connection, document_id: int) -> None:
    conn.execute(
        """
        INSERT INTO doc_chunks_fts(doc_chunks_fts, rowid, chunk_text)
        SELECT 'delete', id, chunk_text FROM doc_chunks WHERE document_id = ?
        """,
        (document_id,),
    )
    conn.execute("DELETE FROM doc_chunks WHERE document_id = ?", (document_id,))


def _insert_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    pages: list[tuple[int | None, str]],
    chunk_size: int,
    overlap: int,
) -> int:
    count = 0
    for page_number, page_text in pages:
        for chunk in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
            cursor = conn.execute(
                """
                INSERT INTO doc_chunks (document_id, page_number, chunk_text)
                VALUES (?, ?, ?)
                """,
                (document_id, page_number, chunk),
            )
            rowid = int(cursor.lastrowid)
            conn.execute(
                "INSERT INTO doc_chunks_fts(rowid, chunk_text) VALUES (?, ?)",
                (rowid, chunk),
            )
            count += 1
    return count


def _is_still_in_root(path_str: str, root: Path) -> bool:
    path = Path(path_str)
    if not os.path.exists(path_str):
        return False
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved.is_relative_to(root)


def _prune_deleted_documents(
    conn: sqlite3.Connection,
    roots: list[Path],
    seen_paths: set[Path],
) -> int:
    """Delete index rows for files under present roots that are missing or escaped via symlink."""
    removed = 0
    seen = {str(path) for path in seen_paths}
    for root in roots:
        resolved_root = root.resolve()
        prefix = str(root).rstrip(os.sep) + os.sep
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = conn.execute(
            "SELECT id, file_path FROM documents WHERE file_path LIKE ? ESCAPE '\\'",
            (escaped + "%",),
        ).fetchall()
        for row in rows:
            path_str = row["file_path"]
            if path_str in seen or _is_still_in_root(path_str, resolved_root):
                continue
            _delete_document_chunks(conn, int(row["id"]))
            conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
            logger.info("Pruned deleted or escaped file from index: %s", path_str)
            removed += 1
    return removed


def _resolve_doc_type(file_path: Path, doc_type: DocumentType | str | None) -> DocumentType:
    if doc_type is not None:
        return DocumentType(doc_type)
    suffix = file_path.suffix.lower()
    if suffix == ".epub":
        return DocumentType.BOOK
    if suffix == ".pdf":
        return DocumentType.WEB_PDF
    return DocumentType.NOTE


@contextmanager
def _cross_process_index_lock(db_path: str | Path | None) -> Iterator[None]:
    """Serialize indexing runs across separate OS processes on POSIX (best effort)."""
    target = resolve_db_path(db_path)
    if target == ":memory:" or target.startswith("file:"):
        yield
        return
    try:
        import fcntl
    except ImportError:  # non-POSIX fallback
        yield
        return

    lock_path = Path(target).parent / f".{Path(target).stem}.index.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        secure_file(lock_path)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def index_folders(
    folders: Iterable[str | Path],
    *,
    doc_type: DocumentType | str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    db_path: str | Path | None = None,
) -> IndexSummary:
    """Incrementally index supported files across one or more allowlisted folders.

    Missing/unmounted folders are warned and skipped without pruning existing database rows.
    For folders that *are* present, documents whose files were deleted are pruned so citations
    never point at missing files. Each file is committed separately, keeping write locks short
    so the dashboard stays responsive during long runs.
    Encrypted or corrupted documents are recorded in skipped_errors without aborting the scan.
    """
    with _cross_process_index_lock(db_path):
        return _index_folders_locked(
            folders,
            doc_type=doc_type,
            chunk_size=chunk_size,
            overlap=overlap,
            db_path=db_path,
        )


def _index_folders_locked(
    folders: Iterable[str | Path],
    *,
    doc_type: DocumentType | str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    db_path: str | Path | None = None,
) -> IndexSummary:
    folder_paths = [Path(folder).expanduser().resolve() for folder in folders]
    explicit_doc_type = DocumentType(doc_type) if doc_type is not None else None
    summary = IndexSummary()

    files: list[Path] = []
    seen_paths: set[Path] = set()
    present_roots: list[Path] = []
    for folder in folder_paths:
        if not folder.exists() or not folder.is_dir():
            logger.warning("Folder unavailable (skipping): %s", folder)
            summary.missing_folders.append(str(folder))
            continue
        present_roots.append(folder)
        for file_path in _iter_indexable_files(folder):
            if file_path not in seen_paths:
                seen_paths.add(file_path)
                files.append(file_path)

    with get_connection(db_path) as conn:
        for file_path in files:
            path_str = str(file_path)
            try:
                digest = compute_sha256(file_path)
            except OSError as exc:
                reason = str(exc) or exc.__class__.__name__
                logger.warning("Skipping unreadable file %s: %s", path_str, reason)
                summary.skipped_errors.append(SkippedFileError(file_path=path_str, reason=reason))
                continue

            existing = conn.execute(
                "SELECT id, sha256_hash FROM documents WHERE file_path = ?",
                (path_str,),
            ).fetchone()

            if existing is not None and existing["sha256_hash"] == digest:
                summary.skipped += 1
                continue

            suffix = file_path.suffix.lower()
            resolved_type = _resolve_doc_type(file_path, explicit_doc_type)

            try:
                if suffix in PAGINATED_EXTENSIONS:
                    doc_title, page_count, doc_pages = _extract_paginated_pages(file_path)
                    if not doc_pages:
                        if suffix == ".pdf":
                            logger.warning("Zero-text PDF skipped (may need OCR): %s", path_str)
                            summary.zero_text_pdfs.append(path_str)
                        else:
                            reason = "No extractable text found in EPUB"
                            logger.warning("Skipping %s: %s", path_str, reason)
                            summary.skipped_errors.append(
                                SkippedFileError(file_path=path_str, reason=reason)
                            )
                        continue
                    title = doc_title or file_path.stem
                    pages: list[tuple[int | None, str]] = [
                        (page_num, page_text) for page_num, page_text in doc_pages
                    ]
                else:
                    title, pages = _extract_text_file(file_path)
                    page_count = 1 if pages else 0
            except Exception as exc:
                reason = str(exc).strip() or exc.__class__.__name__
                logger.warning("Skipping corrupted/unreadable file %s: %s", path_str, reason)
                summary.skipped_errors.append(SkippedFileError(file_path=path_str, reason=reason))
                continue

            indexed_at = utc_now_iso()
            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO documents (
                        file_path, title, doc_type, sha256_hash, page_count, indexed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (path_str, title, resolved_type.value, digest, page_count, indexed_at),
                )
                document_id = int(cursor.lastrowid)
                summary.indexed += 1
            else:
                document_id = int(existing["id"])
                _delete_document_chunks(conn, document_id)
                conn.execute(
                    """
                    UPDATE documents
                    SET title = ?, doc_type = ?, sha256_hash = ?, page_count = ?, indexed_at = ?
                    WHERE id = ?
                    """,
                    (title, resolved_type.value, digest, page_count, indexed_at, document_id),
                )
                summary.updated += 1

            summary.chunks_written += _insert_chunks(
                conn,
                document_id,
                pages,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            conn.commit()

        summary.removed = _prune_deleted_documents(conn, present_roots, seen_paths)

        write_audit_log(
            conn,
            "index.run",
            {
                "folders": [str(folder) for folder in folder_paths],
                "missing_folders": summary.missing_folders,
                "indexed": summary.indexed,
                "updated": summary.updated,
                "skipped": summary.skipped,
                "chunks_written": summary.chunks_written,
                "removed": summary.removed,
                "zero_text_pdfs": summary.zero_text_pdfs,
                "skipped_errors": [item.model_dump() for item in summary.skipped_errors],
            },
        )

    return summary
