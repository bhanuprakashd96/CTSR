from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from langgraph.store.memory import InMemoryStore

from csa.memory.store import NS
from csa.memory.versions import (
    DesignVersion,
    list_versions,
    next_version_number,
    read_decisions,
    record_diff,
    save_version,
    version_for_run,
)
from csa.schemas.decision import CoverageArea
from tests.deliverables.conftest import MANIFEST, rec

ORG, PROJECT = "default", "p1"


def version(n: int, status: str = "draft") -> DesignVersion:
    return DesignVersion(
        version=n,
        created_at=datetime(2026, 12, 4, tzinfo=UTC),
        trigger="t",
        change_summary="s",
        changed_record_ids=[],
        package_path=f"/out/v{n}",
        status=status,
        manifest=MANIFEST,
    )  # type: ignore[arg-type]


def test_record_diff_lists_added_removed_and_changed_ids() -> None:
    a, b, c = (rec(x) for x in (CoverageArea.latency, CoverageArea.cost, CoverageArea.storage))
    changed_b = b.model_copy(update={"chosen": "other"})

    assert record_diff([a, b], [a, changed_b, c]) == sorted([b.id, c.id])
    assert record_diff([a, b], [a]) == [b.id]
    assert record_diff([a], [a]) == []


async def test_save_version_is_idempotent_on_the_run_key() -> None:
    store = InMemoryStore()

    first = await save_version(store, ORG, PROJECT, version(1), "t1:1")
    again = await save_version(store, ORG, PROJECT, version(2), "t1:1")

    assert again == first
    assert [v.version for v in await list_versions(store, ORG, PROJECT)] == [1]
    assert await next_version_number(store, ORG, PROJECT) == 2


async def test_a_new_run_key_saves_the_next_version_and_listing_is_ordered() -> None:
    store = InMemoryStore()
    await save_version(store, ORG, PROJECT, version(1), "t1:1")
    await save_version(store, ORG, PROJECT, version(2), "t1:2")

    assert [v.version for v in await list_versions(store, ORG, PROJECT)] == [1, 2]
    assert (await version_for_run(store, ORG, PROJECT, "t1:2")) == version(2)
    assert await version_for_run(store, ORG, PROJECT, "t1:3") is None


async def test_replay_repairs_a_crash_between_the_two_writes() -> None:
    store = InMemoryStore()
    await store.aput(NS.version_idem(ORG, PROJECT), "t1:1", version(1).model_dump(mode="json"))

    saved = await save_version(store, ORG, PROJECT, version(5), "t1:1")

    assert saved.version == 1
    assert [v.version for v in await list_versions(store, ORG, PROJECT)] == [1]


async def test_list_versions_pages_past_the_store_page_size() -> None:
    store = InMemoryStore()
    for n in range(1, 206):
        await save_version(store, ORG, PROJECT, version(n), f"t:{n}")

    assert len(await list_versions(store, ORG, PROJECT)) == 205


def test_read_decisions_tolerates_a_missing_package(tmp_path: Path) -> None:
    assert read_decisions(tmp_path / "nope") == []
