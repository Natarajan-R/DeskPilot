"""Phase 2 unit tests for incremental document indexer and cache-first search router."""

from __future__ import annotations

import logging
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from deskpilot.cli import app
from deskpilot.db import get_connection, init_db
from deskpilot.indexer import chunk_text, index_folders
from deskpilot.models import DocumentType, QueryCacheEntry
from deskpilot.tools import (
    sanitize_fts_query,
    save_cached_query,
    search_local_docs,
    search_router,
)


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "deskpilot.db"
    init_db(path)
    return path


def _create_text_pdf(path: Path, pages: list[str], title: str | None = None) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title is not None:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()


def _create_sample_corpus(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    md_file = root / "playbook.md"
    md_file.write_text(
        "# Sales Discovery Playbook\n\n"
        "Ask about quarterly pipeline friction before pitching pricing tiers.\n"
        "Focus on concrete discovery calls and follow-up cadence.\n",
        encoding="utf-8",
    )

    txt_file = root / "notes.txt"
    txt_file.write_text(
        "Enterprise onboarding checklist includes security review and stakeholder alignment.",
        encoding="utf-8",
    )

    pdf_file = root / "pricing_guide.pdf"
    _create_text_pdf(
        pdf_file,
        pages=[
            "Page one covers introductory discovery questions for operations leads.",
            "Page two covers pricing tiers, annual commitments, and procurement approval.",
        ],
        title="Pricing Guide",
    )

    blank_pdf = root / "scanned_blank.pdf"
    _create_text_pdf(blank_pdf, pages=["", "   "])

    # Ignored paths and files
    for ignored_dir in (".git", "node_modules", "__pycache__", ".venv", ".hidden_dir"):
        subdir = root / ignored_dir
        subdir.mkdir()
        (subdir / "ignored.md").write_text("secret ignoredtoken", encoding="utf-8")
    (root / ".secret.md").write_text("hidden ignoredtoken", encoding="utf-8")

    return {
        "md": md_file,
        "txt": txt_file,
        "pdf": pdf_file,
        "blank_pdf": blank_pdf,
    }


def test_chunk_text_overlap_and_validation() -> None:
    sample = " ".join(f"word{i}" for i in range(600))
    chunks = chunk_text(sample, chunk_size=2000, overlap=250)
    assert len(chunks) >= 2
    assert all(0 < len(chunk) <= 2000 for chunk in chunks)
    # Tail of chunk 0 overlaps with head of chunk 1
    overlap_probe = chunks[0][-100:].strip()
    assert overlap_probe in chunks[1]

    assert chunk_text("   \n\t ") == []

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=-1)


def test_incremental_indexing_skip_reindex_and_zero_text_pdf(
    tmp_path: Path,
    db_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    corpus_dir = tmp_path / "library"
    files = _create_sample_corpus(corpus_dir)

    with caplog.at_level(logging.WARNING, logger="deskpilot.indexer"):
        first = index_folders([corpus_dir], db_path=db_path)

    assert first.indexed == 3
    assert first.updated == 0
    assert first.skipped == 0
    assert first.chunks_written == 4  # md (1) + txt (1) + pdf (2 pages)
    assert first.zero_text_pdfs == [str(files["blank_pdf"].resolve())]
    assert any("Zero-text PDF" in rec.message for rec in caplog.records)

    # Ignored dirs and hidden files must not be indexed
    assert search_local_docs("ignoredtoken", db_path=db_path) == []

    # Second run skips unchanged files via SHA-256 and still warns about zero-text PDF
    second = index_folders([corpus_dir], db_path=db_path)
    assert second.indexed == 0
    assert second.updated == 0
    assert second.skipped == 3
    assert second.chunks_written == 0
    assert second.zero_text_pdfs == [str(files["blank_pdf"].resolve())]

    # Modify the markdown file and ensure old chunks are replaced cleanly in FTS5
    files["md"].write_text(
        "# Updated Sales Playbook\n\n"
        "Switch messaging to executive ROI outcomes and pilot guarantees.\n",
        encoding="utf-8",
    )
    third = index_folders([corpus_dir], db_path=db_path)
    assert third.indexed == 0
    assert third.updated == 1
    assert third.skipped == 2
    assert third.chunks_written == 1

    # Old phrase from playbook.md must no longer match
    assert search_local_docs("cadence", db_path=db_path) == []
    # New phrase must match with updated title
    hits = search_local_docs("guarantees", db_path=db_path)
    assert len(hits) == 1
    assert hits[0].title == "Updated Sales Playbook"
    assert hits[0].doc_type == DocumentType.NOTE

    # Audit log records every index run
    with get_connection(db_path) as conn:
        actions = [
            row["action"]
            for row in conn.execute("SELECT action FROM audit_log ORDER BY id ASC").fetchall()
        ]
        chunk_count = conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0]
        fts_count = conn.execute("SELECT COUNT(*) FROM doc_chunks_fts").fetchone()[0]
    assert actions == ["index.run", "index.run", "index.run"]
    assert chunk_count == 4
    assert fts_count == 4


def test_search_ranking_page_citations_and_safe_punctuation(
    tmp_path: Path,
    db_path: Path,
) -> None:
    corpus_dir = tmp_path / "docs"
    _create_sample_corpus(corpus_dir)
    index_folders([corpus_dir], db_path=db_path)

    # PDF page citation is 1-indexed and points to page 2
    hits = search_local_docs(
        "procurement approval pricing tiers",
        top_k=5,
        doc_type=DocumentType.WEB_PDF,
        db_path=db_path,
    )
    assert len(hits) >= 1
    assert hits[0].title == "Pricing Guide"
    assert hits[0].page_number == 2
    assert hits[0].doc_type == DocumentType.WEB_PDF
    assert hits[0].score > 0
    assert "[" in hits[0].snippet and "]" in hits[0].snippet

    # Doc matching more terms ranks higher than partial match
    ranked = search_local_docs("pricing tiers annual procurement", top_k=5, db_path=db_path)
    assert ranked[0].title == "Pricing Guide"
    assert ranked[0].page_number == 2

    # Special FTS5 characters and reserved keywords must never crash SQLite
    punctuated_query = 'pricing* "tiers": (annual)?, [procurement]!'
    assert sanitize_fts_query(punctuated_query)
    safe_hits = search_local_docs(punctuated_query, db_path=db_path)
    assert len(safe_hits) >= 1
    assert safe_hits[0].title == "Pricing Guide"

    operator_query = 'pricing (NOT OR AND) + C++ "unclosed'
    assert isinstance(search_local_docs(operator_query, db_path=db_path), list)

    assert search_local_docs('!!! ??? *** () ""', db_path=db_path) == []
    assert search_local_docs("   ", db_path=db_path) == []

    with pytest.raises(ValueError):
        search_local_docs("pricing", top_k=0, db_path=db_path)


def test_search_router_local_cache_and_miss(tmp_path: Path, db_path: Path) -> None:
    corpus_dir = tmp_path / "kb"
    _create_sample_corpus(corpus_dir)
    index_folders([corpus_dir], db_path=db_path)

    base_time = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Local hit takes precedence even if cached
    save_cached_query(
        QueryCacheEntry(
            query_text="procurement approval",
            summary="Cached fallback that should not be used",
            ttl_days=7,
            created_at=base_time.isoformat(),
        ),
        db_path=db_path,
    )
    local_res = search_router("procurement approval", now=base_time, db_path=db_path)
    assert local_res.source == "local"
    assert len(local_res.local_results) >= 1
    assert local_res.cache_entry is None

    # 2. Cache hit when no local document matches and TTL is valid
    save_cached_query(
        QueryCacheEntry(
            query_text="competitor seat pricing 2026",
            summary="Vendor X charges $49 per seat annually.",
            sources_json='["https://example.com/pricing"]',
            ttl_days=7,
            created_at=base_time.isoformat(),
        ),
        db_path=db_path,
    )
    cache_res = search_router(
        "Competitor Seat Pricing 2026",
        now=base_time + timedelta(days=3),
        db_path=db_path,
    )
    assert cache_res.source == "cache"
    assert cache_res.cache_entry is not None
    assert "49 per seat" in cache_res.cache_entry.summary

    # 3. An expired cache entry is never used; the router falls back to partial local matches
    expired_res = search_router(
        "competitor seat pricing 2026",
        now=base_time + timedelta(days=8),
        db_path=db_path,
    )
    assert expired_res.cache_entry is None
    assert expired_res.source == "local" and expired_res.local_results

    # 4. Miss for completely unknown query
    miss_res = search_router("quantum widgets", now=base_time, db_path=db_path)
    assert miss_res.source == "miss"


def _create_encrypted_pdf(path: Path, text: str, password: str = "secret") -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=f"{password}-owner",
    )
    doc.close()


def _create_minimal_epub(path: Path, title: str, body_text: str) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{title}</dc:title><dc:language>en</dc:language>"
        '<dc:identifier id="uid">urn:uuid:12345678-1234-1234-1234-1234567890ab</dc:identifier>'
        "</metadata>"
        '<manifest><item id="ch1" href="chapter1.xhtml" media-type="application/xhtml+xml"/></manifest>'
        '<spine><itemref idref="ch1"/></spine>'
        "</package>"
    )
    chapter_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head>'
        f"<title>{title}</title></head><body><h1>{title}</h1><p>{body_text}</p></body></html>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/chapter1.xhtml", chapter_xhtml)


def test_corrupted_and_encrypted_pdfs_recorded_without_aborting(
    tmp_path: Path,
    db_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    folder = tmp_path / "mixed"
    folder.mkdir()
    good_md = folder / "good.md"
    good_md.write_text("# Valid Note\nResilient indexing continues smoothly.", encoding="utf-8")

    corrupt_pdf = folder / "corrupted.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4 this is corrupted garbage data")

    encrypted_pdf = folder / "locked.pdf"
    _create_encrypted_pdf(encrypted_pdf, "Secret text inside locked PDF.")

    with caplog.at_level(logging.WARNING, logger="deskpilot.indexer"):
        summary = index_folders([folder], db_path=db_path)

    assert summary.indexed == 1
    error_paths = {item.file_path for item in summary.skipped_errors}
    assert str(corrupt_pdf.resolve()) in error_paths
    assert str(encrypted_pdf.resolve()) in error_paths
    assert any(
        "password" in item.reason.lower() or "encrypt" in item.reason.lower()
        for item in summary.skipped_errors
        if item.file_path == str(encrypted_pdf.resolve())
    )
    assert any("Skipping" in rec.message for rec in caplog.records)

    hits = search_local_docs("Resilient", db_path=db_path)
    assert len(hits) == 1
    assert hits[0].title == "Valid Note"


def test_missing_or_unmounted_folder_skipped_without_pruning(
    tmp_path: Path,
    db_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = CliRunner()
    portable_dir = tmp_path / "portable_drive_books"
    portable_dir.mkdir()
    book_note = portable_dir / "field_guide.md"
    book_note.write_text("# Field Guide\nOffline portablebooktoken remains searchable.", encoding="utf-8")

    first = index_folders([portable_dir], doc_type="book", db_path=db_path)
    assert first.indexed == 1

    # Simulate unmounted portable drive + a second active folder
    unmounted_dir = tmp_path / "unmounted_media_drive"
    local_dir = tmp_path / "local_notes"
    local_dir.mkdir()
    (local_dir / "daily.txt").write_text("Fresh localnotetoken indexed cleanly.", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="deskpilot.indexer"):
        cli_res = runner.invoke(
            app,
            ["index", str(unmounted_dir), str(local_dir), "--db", str(db_path)],
        )

    assert cli_res.exit_code == 0
    assert "unavailable, skipping" in cli_res.stdout
    assert "Indexed: 1" in cli_res.stdout
    assert any("Folder unavailable" in rec.message for rec in caplog.records)

    # Both the previously indexed portable-drive doc and the newly indexed local doc are searchable
    assert len(search_local_docs("portablebooktoken", db_path=db_path)) == 1
    assert len(search_local_docs("localnotetoken", db_path=db_path)) == 1


def test_epub_indexing_dedup_and_search(tmp_path: Path, db_path: Path) -> None:
    folder = tmp_path / "ebooks"
    folder.mkdir()
    epub_path = folder / "outbound_handbook.epub"
    _create_minimal_epub(
        epub_path,
        title="Outbound Handbook",
        body_text="Disciplined follow-ups turn quiet epubsignal leads into discovery calls.",
    )

    first = index_folders([folder], db_path=db_path)
    assert first.indexed == 1
    assert first.skipped_errors == []
    assert first.chunks_written >= 1

    hits = search_local_docs("epubsignal", db_path=db_path)
    assert len(hits) == 1
    assert hits[0].title == "Outbound Handbook"
    assert hits[0].doc_type == DocumentType.BOOK
    assert hits[0].page_number == 1

    # Second run skips unchanged EPUB via SHA-256
    second = index_folders([folder], db_path=db_path)
    assert second.indexed == 0
    assert second.skipped == 1
    assert second.skipped_errors == []


def test_cli_index_and_search(tmp_path: Path) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli_p2.db"
    corpus_dir = tmp_path / "cli_docs"
    _create_sample_corpus(corpus_dir)

    assert runner.invoke(app, ["init", "--db", str(db_file)]).exit_code == 0

    idx_res = runner.invoke(
        app,
        ["index", str(corpus_dir), "--doc-type", "book", "--db", str(db_file)],
    )
    assert idx_res.exit_code == 0
    assert "Indexed: 3" in idx_res.stdout
    assert "Zero-text PDFs (1):" in idx_res.stdout

    local_search = runner.invoke(
        app,
        ["search", "procurement", "--doc-type", "book", "--top-k", "3", "--db", str(db_file)],
    )
    assert local_search.exit_code == 0
    assert "Source: local" in local_search.stdout
    assert "Pricing Guide p.2" in local_search.stdout

    save_cached_query(
        QueryCacheEntry(
            query_text="aiops market size",
            summary="Analyst estimate saved locally.",
            ttl_days=30,
        ),
        db_path=db_file,
    )
    cache_search = runner.invoke(
        app,
        ["search", "aiops market size", "--db", str(db_file)],
    )
    assert cache_search.exit_code == 0
    assert "Source: cache" in cache_search.stdout
    assert "Analyst estimate saved locally." in cache_search.stdout

    miss_search = runner.invoke(
        app,
        ["search", "nonexistenttopic", "--db", str(db_file)],
    )
    assert miss_search.exit_code == 0
    assert "Source: miss" in miss_search.stdout
