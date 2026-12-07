import os
import uuid
from collections.abc import Iterator

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from csa.config import Settings
from csa.memory.store import NS, make_checkpointer, make_store
from tests.fakes import FakeEmbeddings

EMBED = FakeEmbeddings(8)


def test_namespaces_start_with_org_except_cache() -> None:
    org, project, thread = "acme", "p1", "t1"
    built = [
        NS.profile(org), NS.org_docs(org), NS.project_docs(org, project), NS.versions(org, project),
        NS.design_summaries(org), NS.requirements(org), NS.programs(org), NS.audit(org, thread),
        NS.budget(org, thread, 2), NS.evidence(org, project), NS.version_idem(org, project),
        NS.req_idem(org), NS.standards_changes(org), NS.enterprise_packs(org),
        NS.standards_index(org),
    ]  # fmt: skip
    assert all(ns[0] == org for ns in built)
    assert len(set(built)) == len(built)
    assert NS.cache() == ("cache",)
    assert NS.budget(org, thread, 2) == NS.budget(org, thread, "2")


def test_org_and_project_docs_do_not_nest() -> None:
    assert NS.project_docs("o", "p")[: len(NS.org_docs("o"))] != NS.org_docs("o")


async def test_in_memory_fallbacks_when_no_postgres(s: Settings) -> None:
    assert s.secrets.postgres_uri is None
    assert isinstance(make_store(s, embed=EMBED), InMemoryStore)
    assert isinstance(await make_checkpointer(s), InMemorySaver)


async def test_in_memory_store_semantic_search_finds_put_item(s: Settings) -> None:
    store = make_store(s, embed=EMBED)
    ns = NS.org_docs("acme")
    await store.aput(ns, "k1", {"text": "all data must stay in the EU"})
    await store.aput(ns, "k2", {"text": "weekly retro notes"})
    hits = await store.asearch(ns, query="all data must stay in the EU", limit=1)
    assert [h.key for h in hits] == ["k1"]


async def test_store_without_an_embedding_model_has_no_index(s: Settings) -> None:
    plain = s.model_copy(
        update={
            "models": s.models.model_copy(update={"embedding_model": None, "embedding_dims": None})
        }
    )
    store = make_store(plain)
    ns = NS.org_docs("acme")
    await store.aput(ns, "k1", {"text": "all data must stay in the EU"})
    assert [h.key for h in await store.asearch(ns)] == ["k1"]


@pytest.fixture
def postgres_settings(s: Settings) -> Iterator[Settings]:
    uri = os.environ.get("CSA_POSTGRES_URI")
    if not uri:
        pytest.skip("CSA_POSTGRES_URI not set")
    secrets = s.secrets.model_copy(update={"postgres_uri": SecretStr(uri)})
    yield s.model_copy(update={"secrets": secrets})


@pytest.mark.integration
async def test_postgres_checkpointer_survives_new_connection(postgres_settings: Settings) -> None:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    config = {"configurable": {"thread_id": f"t-{uuid.uuid4().hex}", "checkpoint_ns": ""}}
    checkpoint = {
        "v": 4, "id": "1ef4f797-8335-6428-8001-8a1503f9b875", "ts": "2026-12-04T00:00:00+00:00",
        "channel_values": {"k": "v"}, "channel_versions": {}, "versions_seen": {},
    }  # fmt: skip
    first = await make_checkpointer(postgres_settings)
    assert isinstance(first, AsyncPostgresSaver)
    await first.aput(config, checkpoint, {"source": "input", "step": 0, "parents": {}}, {})  # type: ignore[arg-type]
    await first.conn.close()  # type: ignore[union-attr]

    second = await make_checkpointer(postgres_settings)
    assert isinstance(second, AsyncPostgresSaver)
    tup = await second.aget_tuple(config)  # type: ignore[arg-type]
    assert tup is not None and tup.checkpoint["channel_values"] == {"k": "v"}
    await second.conn.close()  # type: ignore[union-attr]


@pytest.mark.integration
def test_postgres_store_semantic_search(postgres_settings: Settings) -> None:
    from langgraph.store.postgres import PostgresStore

    store = make_store(postgres_settings, embed=FakeEmbeddings(768))
    assert isinstance(store, PostgresStore)
    ns = NS.org_docs(f"it-{uuid.uuid4().hex}")
    store.put(ns, "k1", {"text": "all data must stay in the EU"})
    store.put(ns, "k2", {"text": "weekly retro notes"})
    hits = store.search(ns, query="all data must stay in the EU", limit=1)
    assert [h.key for h in hits] == ["k1"]
    store.conn.close()  # type: ignore[union-attr]


def test_build_embeddings_routes_ollama_without_tokenizing() -> None:
    from langchain_openai import OpenAIEmbeddings

    from csa.memory.store import build_embeddings

    emb = build_embeddings("ollama:nomic-embed-text:latest")
    assert isinstance(emb, OpenAIEmbeddings)
    assert emb.model == "nomic-embed-text:latest"
    assert emb.check_embedding_ctx_length is False
    assert str(emb.openai_api_base).rstrip("/") == "http://127.0.0.1:11434/v1"


async def test_aembed_texts_conforms_to_langgraph_ensure_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.store.base import ensure_embeddings

    from csa.memory import store as store_mod

    monkeypatch.setattr(store_mod, "_STORE_EMBEDDINGS", FakeEmbeddings(768))
    wrapped = ensure_embeddings(store_mod.aembed_texts)
    vectors = await wrapped.aembed_documents(["brand guidelines video"])
    assert len(vectors) == 1 and len(vectors[0]) == 768
