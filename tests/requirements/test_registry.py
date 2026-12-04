import asyncio

import pytest
from langgraph.store.memory import InMemoryStore

from csa.memory.store import NS
from csa.requirements.registry import RequirementRegistry, normalise_text
from tests.fakes import FakeEmbeddings


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 8, "embed": FakeEmbeddings(8)})


@pytest.fixture
def reg() -> RequirementRegistry:
    return RequirementRegistry("acme")


async def add(
    reg: RequirementRegistry, store: InMemoryStore, text: str, key: str, project: str = "p1"
):  # type: ignore[no-untyped-def]
    return await reg.register(store, text, "functional", project, "chat:1", idem_key=key)


async def test_ids_stay_sequential_under_concurrent_registers(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    got = await asyncio.gather(*(add(reg, store, f"need {i}", f"k{i}") for i in range(25)))
    assert sorted(r.id for r in got) == [f"REQ-{i:03d}" for i in range(1, 26)]
    assert [r.id for r in await reg.list(store)] == [f"REQ-{i:03d}" for i in range(1, 26)]


async def test_same_idem_key_returns_same_requirement_even_reworded(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    first = await add(reg, store, "Serve 1k rps", "k1")
    again = await add(reg, store, "Handle a thousand requests per second", "k1")
    assert again.id == first.id and again.text == "Serve 1k rps"
    assert len(await reg.list(store)) == 1


async def test_concurrent_same_idem_key_registers_once(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    got = await asyncio.gather(*(add(reg, store, f"w{i}", "same") for i in range(10)))
    assert {r.id for r in got} == {"REQ-001"}


async def test_identical_normalised_text_in_same_project_is_reused(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    a = await add(reg, store, "Data stays in  the EU.", "k1")
    b = await add(reg, store, "data stays in the eu", "k2")
    c = await add(reg, store, "data stays in the eu", "k3", project="p2")
    assert b.id == a.id and c.id != a.id
    assert (await add(reg, store, "data stays in the eu", "k2")).id == a.id


async def test_withdrawn_text_is_not_reused(reg: RequirementRegistry, store: InMemoryStore) -> None:
    a = await add(reg, store, "need x", "k1")
    await reg.withdraw(store, a.id, reason="dropped", source="chat:2")
    assert (await add(reg, store, "need x", "k2")).id != a.id


async def test_history_is_append_only(reg: RequirementRegistry, store: InMemoryStore) -> None:
    req = await add(reg, store, "p99 under 500ms", "k1")
    v2 = await reg.revise(store, req.id, "p99 under 300ms", reason="tighter", source="chat:2")
    v3 = await reg.withdraw(store, req.id, reason="out of scope", source="doc:rfp")
    stored = await reg.get(store, req.id)
    assert stored == v3 and stored.status == "withdrawn"
    assert [h.version for h in stored.history] == [1, 2, 3]
    assert [h.text for h in stored.history] == ["p99 under 500ms", "p99 under 300ms"] + [
        "p99 under 300ms"
    ]
    assert stored.history[:1] == req.history and stored.history[:2] == v2.history
    assert v2.status == "changed" and v2.history[1].reason == "tighter"


async def test_revise_withdrawn_is_rejected_and_withdraw_is_idempotent(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    req = await add(reg, store, "need x", "k1")
    first = await reg.withdraw(store, req.id, reason="r", source="s")
    assert await reg.withdraw(store, req.id, reason="r2", source="s2") == first
    with pytest.raises(ValueError, match="withdrawn"):
        await reg.revise(store, req.id, "new", reason="r", source="s")


async def test_get_unknown_raises(reg: RequirementRegistry, store: InMemoryStore) -> None:
    with pytest.raises(KeyError):
        await reg.get(store, "REQ-999")


async def test_list_filters_and_ids_are_per_org(
    reg: RequirementRegistry, store: InMemoryStore
) -> None:
    a = await add(reg, store, "a", "k1", project="p1")
    await reg.register(store, "b", "non_functional", "p2", "s", idem_key="k2", program_id="g1")
    c = await add(reg, store, "c", "k3", project="p1")
    await reg.withdraw(store, c.id, reason="r", source="s")
    other = await RequirementRegistry("other").register(
        store, "a", "functional", "p1", "s", idem_key="k1"
    )
    assert other.id == "REQ-001"
    assert [r.id for r in await reg.list(store, project_id="p1")] == [a.id, c.id]
    assert [r.id for r in await reg.list(store, program_id="g1")] == ["REQ-002"]
    assert [r.id for r in await reg.list(store, status="withdrawn")] == [c.id]
    assert [r.id for r in await reg.list(store, project_id="p1", status="active")] == [a.id]


async def test_list_paginates_past_one_page(reg: RequirementRegistry, store: InMemoryStore) -> None:
    for i in range(205):
        await add(reg, store, f"n{i}", f"k{i}")
    assert len(await reg.list(store)) == 205
    assert (await add(reg, store, "last", "kz")).id == "REQ-206"


async def test_search_finds_by_text(reg: RequirementRegistry, store: InMemoryStore) -> None:
    await add(reg, store, "all data must stay in the EU", "k1")
    await add(reg, store, "weekly retro notes", "k2")
    hits = await reg.search(store, "all data must stay in the EU", 1)
    assert [h.id for h in hits] == ["REQ-001"]
    assert await store.aget(NS.req_idem("acme"), "k1") is not None


def test_normalise_text() -> None:
    assert normalise_text("  Hello   World!! ") == "hello world"
