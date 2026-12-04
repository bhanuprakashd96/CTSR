from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.context import build_context
from csa.memory.documents import Extraction, import_document
from csa.memory.retention import purge_document, purge_expired
from csa.memory.store import NS
from csa.prompts import PromptRegistry
from tests.fakes import FakeAgentRunner, FakeEmbeddings

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})


async def add(
    store: InMemoryStore,
    s: Settings,
    tmp_path: Path,
    name: str,
    text: str,
    scope: str,
    at: datetime,
) -> None:
    path = tmp_path / name
    path.write_text(text)
    ctx = build_context(
        s,
        runner=FakeAgentRunner({"document_extractor": [Extraction() for _ in range(50)]}),
        prompts=PromptRegistry(),
    )
    await import_document(
        store, org_id="acme", project_id="p1", path=path, scope=scope,  # type: ignore[arg-type]
        ctx=ctx, now=at,
    )  # fmt: skip


async def test_purge_expired_removes_only_chunks_past_retention_with_their_index_entries(
    store: InMemoryStore, s: Settings, tmp_path: Path
) -> None:
    days = s.retention.imported_docs_days
    await add(
        store, s, tmp_path, "old.md", "legacy firewall rules", "org", NOW - timedelta(days=days + 1)
    )
    await add(store, s, tmp_path, "new.md", "current firewall rules", "project", NOW)

    removed = await purge_expired(store, NOW)

    assert removed == 1
    assert await store.asearch(NS.org_docs("acme"), limit=10) == []
    assert await store.asearch(NS.org_docs("acme"), query="legacy firewall rules", limit=10) == []
    [kept] = await store.asearch(
        NS.project_docs("acme", "p1"), query="current firewall rules", limit=10
    )
    assert kept.value["source"] == "new.md"


async def test_purge_document_removes_every_chunk_and_index_entry(
    store: InMemoryStore, s: Settings, tmp_path: Path
) -> None:
    long_text = "\n".join(f"Line {i} about network segmentation policy." for i in range(900))
    await add(store, s, tmp_path, "big.md", long_text, "project", NOW)
    await add(store, s, tmp_path, "keep.md", "keep me", "project", NOW)
    ns = NS.project_docs("acme", "p1")
    chunks = [i for i in await store.asearch(ns, limit=100) if i.value["source"] == "big.md"]
    assert len(chunks) > 1

    assert await purge_document(store, chunks[0].value["doc_id"]) == len(chunks)

    left = await store.asearch(ns, query="network segmentation policy", limit=100)
    assert [i.value["source"] for i in left] == ["keep.md"]


async def test_purge_without_documents_is_a_no_op(store: InMemoryStore) -> None:
    assert await purge_expired(store, NOW) == 0
    assert await purge_document(store, "nope") == 0
