"""Document import: a file becomes text, is chunked and indexed with a retention date, and is
read by the extraction agent for insights, each with a verbatim quote as provenance."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langgraph.store.base import BaseStore
from markitdown import MarkItDown

from csa.config import Settings
from csa.memory.store import NS
from csa.schemas.base import Frozen

if TYPE_CHECKING:
    from csa.context import RunContext

log = logging.getLogger(__name__)

ROLE = "document_extractor"
PROMPT = "extract_document"
PLAIN_TEXT_TYPES = frozenset({"md", "txt"})
CHARS_PER_TOKEN = 4
BYTES_PER_MB = 1024 * 1024
DOC_ID_LENGTH = 16

Scope = Literal["org", "project"]
InsightKind = Literal[
    "constraint",
    "requirement_change",
    "stakeholder_decision",
    "stakeholder_concern",
    "open_question",
]


class DocumentRejected(ValueError):
    """The file is not an allowed type or size, or cannot be read as a document."""


class DocumentInsight(Frozen):
    kind: InsightKind
    text: str
    quote: str
    source: str
    location: str = ""
    raised_by: str | None = None


class ExtractedInsight(Frozen):
    kind: InsightKind
    text: str
    quote: str
    location: str = ""
    raised_by: str | None = None


class Extraction(Frozen):
    insights: list[ExtractedInsight] = []


def convert_to_text(path: Path, settings: Settings) -> str:
    """The document's text. Raises `DocumentRejected` for a disallowed type, an oversize or
    unreadable file, or a document with no text."""
    docs = settings.documents
    kind = path.suffix.removeprefix(".").lower()
    if kind not in docs.allowed_types:
        raise DocumentRejected(
            f"{path.name}: .{kind} is not an allowed type (use {', '.join(docs.allowed_types)})"
        )
    try:
        size = path.stat().st_size
    except OSError as err:
        raise DocumentRejected(f"{path.name}: cannot be read ({err.strerror})") from err
    if size > docs.max_file_mb * BYTES_PER_MB:
        raise DocumentRejected(f"{path.name}: larger than the {docs.max_file_mb} MB limit")
    try:
        if kind in PLAIN_TEXT_TYPES:
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            text = MarkItDown().convert(str(path)).text_content
    except Exception as err:
        raise DocumentRejected(f"{path.name}: cannot be converted ({type(err).__name__})") from err
    if not text.strip():
        raise DocumentRejected(f"{path.name}: has no text")
    return text


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Windows of about `size` characters sharing `overlap` characters, cut at a line break or
    space when one lies in the window's second half."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            floor = start + size // 2
            cut = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end))
            end = cut if cut > 0 else end
        if text[start:end].strip():
            chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _squash(text: str) -> str:
    return " ".join(text.split())


def namespace(scope: Scope, org_id: str, project_id: str) -> tuple[str, ...]:
    return NS.org_docs(org_id) if scope == "org" else NS.project_docs(org_id, project_id)


async def _index(
    store: BaseStore,
    ns: tuple[str, ...],
    *,
    doc_id: str,
    source: str,
    chunks: list[str],
    retain_until: datetime,
) -> None:
    for i, chunk in enumerate(chunks):
        value = {
            "doc_id": doc_id,
            "source": source,
            "chunk": i,
            "text": chunk,
            "retain_until": retain_until.timestamp(),
        }
        await store.aput(ns, f"{doc_id}:{i:05d}", value, index=["text"])


async def _extract(
    ctx: RunContext, source: str, text: str, chunks: list[str]
) -> list[DocumentInsight]:
    system = ctx.prompts.get(PROMPT).text
    found: dict[str, DocumentInsight] = {}
    haystack = _squash(text)
    outs: list[Extraction] = await asyncio.gather(
        *(
            ctx.runner.run(
                ROLE,
                system=system,
                user=f"## Document\n{source}\n\n## Excerpt {i} of {len(chunks)}\n{chunk}",
                schema=Extraction,
            )
            for i, chunk in enumerate(chunks, 1)
        )
    )
    for out in outs:
        for item in out.insights:
            quote = _squash(item.quote)
            if not quote or quote not in haystack:
                log.warning(
                    "dropped %s insight from %s: its quote is not in the document",
                    item.kind,
                    source,
                )
                continue
            fields = item.model_dump()
            found.setdefault(quote, DocumentInsight(source=source, **{**fields, "quote": quote}))
    return list(found.values())


async def import_document(
    store: BaseStore,
    *,
    org_id: str,
    project_id: str,
    path: Path,
    scope: Scope,
    ctx: RunContext,
    now: datetime | None = None,
) -> list[DocumentInsight]:
    """Convert, chunk and index `path` (kept until the retention period ends), then extract its
    insights. An insight whose quote is not verbatim in the converted text is dropped and logged.
    Re-importing the same text replaces its chunks."""
    settings = ctx.settings
    text = await asyncio.to_thread(convert_to_text, path, settings)
    docs = settings.documents
    chunks = chunk_text(
        text, docs.chunk_tokens * CHARS_PER_TOKEN, docs.chunk_overlap_tokens * CHARS_PER_TOKEN
    )
    doc_id = hashlib.sha256(text.encode()).hexdigest()[:DOC_ID_LENGTH]
    retain_until = (now or datetime.now(UTC)) + timedelta(
        days=settings.retention.imported_docs_days
    )
    await _index(
        store, namespace(scope, org_id, project_id),
        doc_id=doc_id, source=path.name, chunks=chunks, retain_until=retain_until,
    )  # fmt: skip
    return await _extract(ctx, path.name, text, chunks)


async def search_documents(
    store: BaseStore, org_id: str, project_id: str, query: str, limit: int
) -> list[dict[str, Any]]:
    """The best-matching chunks of the organisation's documents and this project's, by relevance."""
    hits = [
        h
        for ns in (NS.org_docs(org_id), NS.project_docs(org_id, project_id))
        for h in await store.asearch(ns, query=query, limit=limit)
    ]
    hits.sort(key=lambda h: h.score or 0.0, reverse=True)
    return [
        {"source": h.value["source"], "doc_id": h.value["doc_id"], "text": h.value["text"]}
        for h in hits[:limit]
    ]
