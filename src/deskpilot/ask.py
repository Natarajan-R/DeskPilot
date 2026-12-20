"""Ask your library: grounded question answering over the local knowledge base.

The question is answered by the local LLM from the most relevant passages of the user's own books
and reference documents (keyword + optional semantic retrieval). Every statement taken from the
library carries a numbered citation that maps to a book and page. The model may add its own general
knowledge, but only in a clearly labelled section, and optional web results are cited separately.
Conversations are stored locally so follow-up questions keep their context.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from deskpilot.db import get_connection, utc_now_iso, write_audit_log
from deskpilot.embeddings import embed_enabled
from deskpilot.llm import LLMClient, LLMError, LocalLLMClient, fence, with_untrusted_rule
from deskpilot.tools.search import clean_excerpt_text, search_local_docs

Grounding = Literal["library", "partial", "general", "none", "error"]

DEFAULT_TOP_K = 10
MAX_PER_DOCUMENT = 3
EXCERPT_CHARS = 1800
HISTORY_TURNS = 3
GENERAL_HEADING = "General knowledge (not from your library):"
DEFAULT_ASK_TIMEOUT = 600.0
DEFAULT_CONTEXT_TOKENS = 8192
_RESERVED_TOKENS = 2600  # system prompt, question, history and room for a full answer
_CHARS_PER_TOKEN = 3.2


def _env_number(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


def excerpt_budget(count: int) -> int:
    """Characters per excerpt so all excerpts fit the model's context window.

    ``DESKPILOT_LLM_CONTEXT`` is the server's context size in tokens (llama.cpp ``-c``), 8192 by default.
    """
    context = _env_number("DESKPILOT_LLM_CONTEXT", DEFAULT_CONTEXT_TOKENS)
    total_chars = max(2000, int((context - _RESERVED_TOKENS) * _CHARS_PER_TOKEN))
    return max(400, min(EXCERPT_CHARS, total_chars // max(count, 1)))

_CITATION_RE = re.compile(r"\[(W?\d+)\]")
_SPACE_RE = re.compile(r"\s+")

_SYSTEM_PROMPT = """You are the user's private research assistant. The user is a consultant and founder
who asks business, sales, strategy and technical questions. Answer from the numbered excerpts of the
user's own library first, and use your general knowledge to fill gaps.

Rules:
1. Use the library excerpts wherever they are relevant. After every sentence or bullet that relies on
   an excerpt, cite it with its number in square brackets, for example [2] or [1][4]. Web results, if
   any, are numbered W1, W2 and are cited as [W1].
2. Only cite numbers that appear in the excerpts. Never invent a citation, a book title, an author or
   a page number, and never cite an excerpt for something it does not say.
3. If the excerpts do not cover the question, or cover it only partly, say so in one plain sentence.
4. {general_rule}
5. Be accurate, specific and practical. Prefer short paragraphs and bullets. Do not repeat the question.
"""

_GENERAL_ALLOWED = (
    "You may add useful knowledge of your own that the excerpts lack. Put all of it in a final "
    f'section that starts with the exact line "{GENERAL_HEADING}" and contains no citations. '
    "Never mix uncited general knowledge into the cited part of the answer."
)
_GENERAL_FORBIDDEN = (
    "Do not use general knowledge. If the excerpts do not answer the question, say so and stop."
)


class AskSource(BaseModel):
    """One numbered passage (or web result) given to the model."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    kind: Literal["library", "web"] = "library"
    chunk_id: int | None = None
    document_id: int | None = None
    title: str
    file_path: str | None = None
    url: str | None = None
    page_number: int | None = None
    excerpt: str
    cited: bool = False

    @property
    def label(self) -> str:
        page = f", p.{self.page_number}" if self.page_number else ""
        return f"{self.title}{page}"


class AskMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    conversation_id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[AskSource] = Field(default_factory=list)
    grounding: Grounding | None = None
    model: str | None = None
    created_at: str


class AskConversation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    title: str
    created_at: str
    updated_at: str
    messages: list[AskMessage] = Field(default_factory=list)


class AskResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: int
    message_id: int
    answer: str
    grounding: Grounding
    sources: list[AskSource]
    warning: str | None = None


# --- retrieval -------------------------------------------------------------------------------


def _retrieval_query(question: str, history: list[AskMessage]) -> str:
    """Short follow-ups ("and for SaaS?") borrow the previous question so retrieval keeps context."""
    previous = [m.content for m in history if m.role == "user"]
    if previous and len(question.split()) < 8:
        return f"{previous[-1]} {question}"
    return question


def _fingerprint(text: str) -> str:
    return _SPACE_RE.sub(" ", text.lower())[:240]


def retrieve_sources(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    semantic: bool | None = None,
    embedder: Any = None,
    db_path: str | Path | None = None,
) -> list[AskSource]:
    """Return up to ``top_k`` distinct passages, at most ``MAX_PER_DOCUMENT`` from one document.

    Hybrid retrieval (keyword + semantic, fused) when embeddings are enabled; duplicate passages
    (for example the same book indexed from two folders) are dropped.
    """
    use_semantic = embed_enabled() if semantic is None else semantic
    hits = search_local_docs(
        question,
        top_k=top_k * 3,
        match_mode="auto",
        semantic=use_semantic,
        embedder=embedder,
        db_path=db_path,
    )
    chunk_ids = [hit.chunk_id for hit in hits if hit.chunk_id is not None]
    texts: dict[int, str] = {}
    if chunk_ids:
        marks = ",".join("?" for _ in chunk_ids)
        with get_connection(db_path) as conn:
            for row in conn.execute(f"SELECT id, chunk_text FROM doc_chunks WHERE id IN ({marks})", chunk_ids):
                texts[int(row["id"])] = row["chunk_text"]

    sources: list[AskSource] = []
    seen_text: set[str] = set()
    per_doc: dict[str, int] = {}
    for hit in hits:
        text = clean_excerpt_text(texts.get(hit.chunk_id or -1, hit.snippet))
        fingerprint = _fingerprint(text)
        doc_key = (hit.title or hit.file_path).lower()
        if not text or fingerprint in seen_text or per_doc.get(doc_key, 0) >= MAX_PER_DOCUMENT:
            continue
        seen_text.add(fingerprint)
        per_doc[doc_key] = per_doc.get(doc_key, 0) + 1
        excerpt = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"
        sources.append(
            AskSource(
                ref=str(len(sources) + 1),
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                title=hit.title or Path(hit.file_path).stem,
                file_path=hit.file_path,
                page_number=hit.page_number,
                excerpt=excerpt,
            )
        )
        if len(sources) >= top_k:
            break
    return sources


def web_sources(question: str, *, max_results: int = 4, db_path: str | Path | None = None) -> tuple[list[AskSource], str | None]:
    """Optional live web results (Tavily). Returns (sources, warning)."""
    from deskpilot.tools.web_search import WebSearchError, search_web, web_search_enabled

    if not web_search_enabled():
        return [], "Web search is turned off (DESKPILOT_WEB_SEARCH_ENABLED)."
    try:
        result = search_web(question, max_results=max_results, db_path=db_path)
    except (WebSearchError, ValueError) as exc:
        return [], f"Web search unavailable: {exc}"
    sources = [
        AskSource(ref=f"W{i}", kind="web", title=item.title or item.url, url=item.url, excerpt=clean_excerpt_text(item.snippet))
        for i, item in enumerate(result.results, start=1)
        if item.url.startswith(("http://", "https://"))
    ]
    return sources, None


# --- answering -------------------------------------------------------------------------------


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def _build_prompt(question: str, history: list[AskMessage], sources: list[AskSource]) -> str:
    parts: list[str] = []
    budget = excerpt_budget(len(sources))
    recent = history[-HISTORY_TURNS * 2 :]
    if recent:
        lines = []
        for message in recent:
            text = message.content if message.role == "user" else _trim(message.content, 900)
            lines.append(f"{'User' if message.role == 'user' else 'Assistant'}: {text}")
        parts.append("Conversation so far (for context only):\n" + fence("conversation", "\n".join(lines)))
    if sources:
        blocks = []
        for source in sources:
            where = source.url if source.kind == "web" else source.label
            blocks.append(fence(f"excerpt {source.ref}", f"[{source.ref}] {where}\n{_trim(source.excerpt, budget)}"))
        parts.append("Library excerpts:\n" + "\n\n".join(blocks))
    else:
        parts.append("Library excerpts: none matched this question.")
    parts.append(f"Question: {question.strip()}")
    return "\n\n".join(parts)


def _grounding(answer: str, cited: set[str], has_sources: bool) -> Grounding:
    has_general = GENERAL_HEADING.lower() in answer.lower()
    if cited and has_general:
        return "partial"
    if cited:
        return "library"
    if answer.strip():
        return "general"
    return "none" if not has_sources else "general"


def clean_citations(answer: str, sources: list[AskSource]) -> tuple[str, set[str]]:
    """Drop citations that point at no source; return the cleaned text and the refs actually cited."""
    valid = {source.ref for source in sources}
    cited: set[str] = set()

    def keep(match: re.Match[str]) -> str:
        ref = match.group(1)
        if ref in valid:
            cited.add(ref)
            return match.group(0)
        return ""

    cleaned = _CITATION_RE.sub(keep, answer)
    return cleaned.strip(), cited


def ask(
    question: str,
    *,
    conversation_id: int | None = None,
    allow_general: bool = True,
    include_web: bool = False,
    top_k: int = DEFAULT_TOP_K,
    semantic: bool | None = None,
    llm: LLMClient | None = None,
    embedder: Any = None,
    db_path: str | Path | None = None,
) -> AskResult:
    """Answer ``question`` from the local library and store both turns in a conversation."""
    question = question.strip()
    if not question:
        raise ValueError("Type a question first.")
    if len(question) > 4000:
        raise ValueError("Keep the question under 4,000 characters.")

    if conversation_id is None:
        conversation_id = create_conversation(question, db_path=db_path)
    conversation = get_conversation(conversation_id, db_path=db_path)
    history = conversation.messages

    sources = retrieve_sources(
        _retrieval_query(question, history), top_k=top_k, semantic=semantic, embedder=embedder, db_path=db_path
    )
    warning: str | None = None
    if include_web:
        found, warning = web_sources(question, db_path=db_path)
        sources = sources + found

    client = llm if llm is not None else LocalLLMClient(timeout=_env_number("DESKPILOT_ASK_TIMEOUT", DEFAULT_ASK_TIMEOUT))
    model_name = getattr(client, "model", None)
    if not sources and not allow_general:
        answer = (
            "Your library doesn't cover this question. Try other words, index more books on the "
            "Knowledge page, or allow general knowledge."
        )
        grounding: Grounding = "none"
    else:
        system = _SYSTEM_PROMPT.format(general_rule=_GENERAL_ALLOWED if allow_general else _GENERAL_FORBIDDEN)
        try:
            raw = client.generate(with_untrusted_rule(system), _build_prompt(question, history, sources), temperature=0.2)
            answer, cited = clean_citations(raw, sources)
            for source in sources:
                source.cited = source.ref in cited
            grounding = _grounding(answer, cited, bool(sources))
            if not answer:
                answer = "The local model returned an empty answer. The most relevant passages are listed below."
                grounding = "error"
        except LLMError as exc:
            answer = f"The local model is not responding ({exc}). The most relevant passages from your library are listed below."
            grounding = "error"

    _add_message(conversation_id, "user", question, db_path=db_path)
    message_id = _add_message(
        conversation_id, "assistant", answer, sources=sources, grounding=grounding, model=model_name, db_path=db_path
    )
    with get_connection(db_path) as conn:
        write_audit_log(
            conn,
            "ask.answer",
            {
                "conversation_id": conversation_id,
                "sources": len(sources),
                "cited": sum(1 for s in sources if s.cited),
                "grounding": grounding,
                "web": include_web,
            },
        )
    return AskResult(
        conversation_id=conversation_id,
        message_id=message_id,
        answer=answer,
        grounding=grounding,
        sources=sources,
        warning=warning,
    )


# --- storage ---------------------------------------------------------------------------------


def create_conversation(first_question: str, *, db_path: str | Path | None = None) -> int:
    title = _SPACE_RE.sub(" ", first_question).strip()
    title = title if len(title) <= 80 else title[:77].rsplit(" ", 1)[0] + "…"
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO ask_conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title or "Untitled", now, now),
        )
        return int(cur.lastrowid)


def _add_message(
    conversation_id: int,
    role: str,
    content: str,
    *,
    sources: list[AskSource] | None = None,
    grounding: Grounding | None = None,
    model: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    now = utc_now_iso()
    payload = json.dumps([s.model_dump() for s in (sources or [])], ensure_ascii=False)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO ask_messages (conversation_id, role, content, sources_json, grounding, model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, payload, grounding, model, now),
        )
        conn.execute("UPDATE ask_conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return int(cur.lastrowid)


def get_conversation(conversation_id: int, *, db_path: str | Path | None = None) -> AskConversation:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM ask_conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            raise ValueError(f"Conversation {conversation_id} not found.")
        messages = conn.execute(
            "SELECT * FROM ask_messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
        ).fetchall()
    return AskConversation(
        id=int(row["id"]),
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        messages=[
            AskMessage(
                id=int(m["id"]),
                conversation_id=int(m["conversation_id"]),
                role=m["role"],
                content=m["content"],
                sources=[AskSource(**s) for s in json.loads(m["sources_json"] or "[]")],
                grounding=m["grounding"],
                model=m["model"],
                created_at=m["created_at"],
            )
            for m in messages
        ],
    )


def list_conversations(limit: int = 30, *, db_path: str | Path | None = None) -> list[AskConversation]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ask_conversations ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        AskConversation(id=int(r["id"]), title=r["title"], created_at=r["created_at"], updated_at=r["updated_at"])
        for r in rows
    ]


def delete_conversation(conversation_id: int, *, db_path: str | Path | None = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM ask_conversations WHERE id = ?", (conversation_id,))
        if cur.rowcount:
            write_audit_log(conn, "ask.delete", {"conversation_id": conversation_id})
        return bool(cur.rowcount)


def library_status(*, db_path: str | Path | None = None) -> dict[str, Any]:
    """Counts for the Ask page header: documents, passages and how many have vectors."""
    with get_connection(db_path) as conn:
        documents = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        passages = int(conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0])
        embedded = int(conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0])
    return {
        "documents": documents,
        "passages": passages,
        "embedded": embedded,
        "semantic": embed_enabled() and embedded > 0,
        "embedded_pct": (embedded * 100 // passages) if passages else 0,
    }
