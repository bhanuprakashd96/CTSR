from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langgraph.store.memory import InMemoryStore
from pptx import Presentation

from csa.config import Documents, Settings
from csa.context import RunContext, build_context
from csa.memory.documents import (
    DocumentRejected,
    ExtractedInsight,
    Extraction,
    chunk_text,
    convert_to_text,
    import_document,
    search_documents,
)
from csa.memory.store import NS
from csa.prompts import PromptRegistry
from tests.fakes import FakeAgentRunner, FakeEmbeddings

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
SOP = (
    "# Secrets SOP\n\nAll secrets must be rotated every 90 days.\n\n"
    "The CISO objects to any design that stores keys outside Secret Manager.\n"
)


def found(kind: str, quote: str, **kw: str) -> ExtractedInsight:
    return ExtractedInsight.model_validate({"kind": kind, "text": "t", "quote": quote, **kw})


def ctx_for(s: Settings, *insights: ExtractedInsight, **runner_kw: object) -> RunContext:
    runner = FakeAgentRunner({"document_extractor": [Extraction(insights=list(insights))]})
    return build_context(s, runner=runner, prompts=PromptRegistry())


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})


@pytest.fixture
def sop(tmp_path: Path) -> Path:
    path = tmp_path / "secrets-sop.md"
    path.write_text(SOP)
    return path


def with_docs(s: Settings, **changes: object) -> Settings:
    docs = Documents(**{**s.documents.model_dump(), **changes})
    return s.model_copy(update={"documents": docs})


def test_markdown_and_text_are_read_as_is(s: Settings, sop: Path, tmp_path: Path) -> None:
    assert convert_to_text(sop, s) == SOP
    note = tmp_path / "n.TXT"
    note.write_text("hello")
    assert convert_to_text(note, s) == "hello"


def test_pptx_is_converted(s: Settings, tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Residency"
    slide.placeholders[1].text = "Data stays in the EU"
    path = tmp_path / "deck.pptx"
    deck.save(str(path))
    assert "Data stays in the EU" in convert_to_text(path, s)


def test_disallowed_type_is_rejected(s: Settings, tmp_path: Path) -> None:
    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(DocumentRejected, match=r"\.exe is not an allowed type"):
        convert_to_text(exe, s)


def test_oversize_file_is_rejected(s: Settings, sop: Path) -> None:
    with pytest.raises(DocumentRejected, match="larger than the 0 MB limit"):
        convert_to_text(sop, with_docs(s, max_file_mb=0))


def test_missing_empty_and_unconvertible_files_are_rejected(
    s: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DocumentRejected, match="cannot be read"):
        convert_to_text(tmp_path / "gone.md", s)
    empty = tmp_path / "e.md"
    empty.write_text("  \n")
    with pytest.raises(DocumentRejected, match="has no text"):
        convert_to_text(empty, s)
    broken = tmp_path / "b.docx"
    broken.write_bytes(b"PK")

    def explode(self: object, source: str) -> None:
        raise ValueError("corrupt")

    monkeypatch.setattr("csa.memory.documents.MarkItDown.convert", explode)
    with pytest.raises(DocumentRejected, match="cannot be converted"):
        convert_to_text(broken, s)


def test_chunks_overlap_and_cover_the_text() -> None:
    text = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert chunks[0].startswith("w0 ") and chunks[-1].endswith("w399")
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.split()[0] in a.split()
    assert chunk_text("short", size=300, overlap=60) == ["short"]


async def test_fabricated_quote_is_dropped_and_logged(
    s: Settings, store: InMemoryStore, sop: Path, caplog: pytest.LogCaptureFixture
) -> None:
    real = found("constraint", "All secrets must be rotated every 90 days.")
    wrapped = found("constraint", "All secrets   must be\nrotated every 90 days.")
    fake = found("constraint", "Secrets are rotated every 30 days.")
    ctx = ctx_for(s, real, wrapped, fake)
    with caplog.at_level(logging.WARNING, logger="csa.memory.documents"):
        got = await import_document(
            store, org_id="acme", project_id="p1", path=sop, scope="project", ctx=ctx
        )
    assert [(i.kind, i.quote, i.source) for i in got] == [
        ("constraint", "All secrets must be rotated every 90 days.", "secrets-sop.md")
    ]
    assert "not in the document" in caplog.text


async def test_import_indexes_chunks_with_retention_and_provenance(
    s: Settings, store: InMemoryStore, sop: Path
) -> None:
    concern = found(
        "stakeholder_concern",
        "The CISO objects to any design that stores keys outside Secret Manager.",
        location="Secrets SOP",
        raised_by="CISO",
    )
    got = await import_document(
        store, org_id="acme", project_id="p1", path=sop, scope="project",
        ctx=ctx_for(s, concern), now=NOW,
    )  # fmt: skip
    assert got[0].raised_by == "CISO" and got[0].location == "Secrets SOP"
    items = await store.asearch(NS.project_docs("acme", "p1"), limit=10)
    assert len(items) == 1 and await store.asearch(NS.org_docs("acme"), limit=10) == []
    value = items[0].value
    assert value["source"] == "secrets-sop.md" and value["text"] == SOP
    assert value["retain_until"] == NOW.timestamp() + 365 * 86400


async def test_org_scope_and_reimport_replace_not_duplicate(
    s: Settings, store: InMemoryStore, sop: Path
) -> None:
    for _ in range(2):
        await import_document(
            store, org_id="acme", project_id="p1", path=sop, scope="org", ctx=ctx_for(s)
        )
    assert len(await store.asearch(NS.org_docs("acme"), limit=10)) == 1


async def test_search_documents_reads_org_and_this_projects_documents(
    s: Settings, store: InMemoryStore, sop: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.md"
    other.write_text("Weekly retro notes about the office move")
    ctx = ctx_for(s)
    await import_document(store, org_id="acme", project_id="p1", path=sop, scope="org", ctx=ctx)
    ctx = ctx_for(s)
    await import_document(
        store, org_id="acme", project_id="p2", path=other, scope="project", ctx=ctx
    )
    hits = await search_documents(store, "acme", "p1", "secrets rotated every 90 days", 5)
    assert [h["source"] for h in hits] == ["secrets-sop.md"]
    elsewhere = await search_documents(store, "acme", "p3", "retro notes office move", 5)
    assert [h["source"] for h in elsewhere] == ["secrets-sop.md"]
