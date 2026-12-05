from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.store.memory import InMemoryStore

from csa import cli
from csa.config import Settings
from csa.grounding.checks import evidence_defects
from csa.grounding.freshness import is_stale
from csa.grounding.source_map import SourceMap
from csa.schemas.profile import OrgProfile
from sitemapper.docsmap import DocsMap, Reality
from sitemapper.models import Guide, MapConfig, Node
from sitemapper.store import MapStore
from tests.grounding.conftest import NOW, RUN_PAGE, evidence, ledger, record

SITE = "docs.cloud.google.com"
ROOT = f"https://{SITE}/run/docs/"
QUICKSTART = f"{ROOT}quickstarts/deploy-container"
CITED = "https://cloud.google.com/run/docs/quickstarts/deploy-a-container"
YESTERDAY = NOW - timedelta(days=1)


def _node(path: str, title: str, ord_: int) -> Node:
    return Node(url=f"{ROOT}{path}", key=f"{ROOT}{path}", title=title, ord=ord_)


def _load(store: MapStore, toc_hash: str, *pages: tuple[str, str]) -> None:
    nodes = [_node(path, title, i) for i, (path, title) in enumerate(pages)]
    store.replace_guide_tree(
        ROOT, nodes, toc_hash=toc_hash, toc_url=None, etag=None, last_modified=None, now=NOW
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MapStore]:
    opened = MapStore(tmp_path / "map.sqlite")
    opened.upsert_guides(
        [Guide(site=SITE, root=ROOT, name="Cloud Run", tokens="cloud run", seeded=True)]
    )
    yield opened
    opened.close()


@pytest.fixture
async def docs_map(store: MapStore) -> AsyncIterator[DocsMap]:
    def no_network(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("the map checks must not fetch")

    async with httpx.AsyncClient(transport=httpx.MockTransport(no_network)) as client:
        yield DocsMap(store, MapConfig(), client=client, clock=lambda: NOW)


@pytest.fixture
def memory() -> InMemoryStore:
    return InMemoryStore()


async def _defects(
    gcp_map: SourceMap, s: Settings, memory: InMemoryStore, dm: DocsMap | None
) -> list[str]:
    rec = record(layer="api_gateway", evidence=[evidence(CITED)])
    return await evidence_defects(
        rec, gcp_map, OrgProfile(), s, store=memory, org_id="default", project_id="p1",
        today=date(2026, 12, 4), docs_map=dm,
    )  # fmt: skip


def _ledger_defects(found: list[str]) -> list[str]:
    return [d for d in found if "ledger" in d]


async def test_unledgered_citation_gets_nearest_map_hint(
    gcp_map: SourceMap, s: Settings, memory: InMemoryStore, store: MapStore, docs_map: DocsMap
) -> None:
    _load(store, "h1", ("quickstarts/deploy-container", "Deploy a container"), ("faq", "FAQ"))
    found = _ledger_defects(await _defects(gcp_map, s, memory, docs_map))
    assert found == [
        f"r1: citation not in the evidence ledger: {CITED}; closest official page: {QUICKSTART}"
    ]


async def test_empty_store_gives_the_plain_defect_and_no_requests(
    gcp_map: SourceMap, s: Settings, memory: InMemoryStore, docs_map: DocsMap
) -> None:
    found = _ledger_defects(await _defects(gcp_map, s, memory, docs_map))
    assert found == [f"r1: citation not in the evidence ledger: {CITED}"]


async def test_without_a_map_the_defect_is_unchanged(
    gcp_map: SourceMap, s: Settings, memory: InMemoryStore
) -> None:
    found = _ledger_defects(await _defects(gcp_map, s, memory, None))
    assert found == [f"r1: citation not in the evidence ledger: {CITED}"]


async def test_ledgered_citation_never_flagged_by_map(
    gcp_map: SourceMap, s: Settings, memory: InMemoryStore, store: MapStore, docs_map: DocsMap
) -> None:
    _load(store, "h1", ("faq", "FAQ"))
    await ledger(memory, CITED)
    assert _ledger_defects(await _defects(gcp_map, s, memory, docs_map)) == []


def _stale(s: Settings, dm: DocsMap) -> bool:
    return is_stale(
        evidence(RUN_PAGE, retrieved_at=YESTERDAY), s, lambda: NOW,
        guide_changed_at=dm.guide_changed_at,
    )  # fmt: skip


def test_bulk_lastmod_rewrite_does_not_mark_stale(
    s: Settings, store: MapStore, docs_map: DocsMap
) -> None:
    pages = [(f"p{i}", f"Page {i}") for i in range(50)]
    _load(store, "h1", *pages)
    rewritten = [
        _node(path, title, i).model_copy(update={"lastmod": NOW, "source": "sitemap"})
        for i, (path, title) in enumerate(pages)
    ]
    store.merge_l2(ROOT, rewritten, NOW)
    assert not _stale(s, docs_map)


def test_first_guide_load_does_not_mark_evidence_stale(
    s: Settings, store: MapStore, docs_map: DocsMap
) -> None:
    _load(store, "h1", ("faq", "FAQ"))
    assert not _stale(s, docs_map)


def test_changed_guide_toc_marks_evidence_stale(
    s: Settings, store: MapStore, docs_map: DocsMap
) -> None:
    _load(store, "h1", ("faq", "FAQ"))
    _load(store, "h2", ("faq", "FAQ"), ("new", "New page"))
    assert _stale(s, docs_map)


def test_unmapped_url_and_no_callback_follow_the_age_rule(s: Settings, docs_map: DocsMap) -> None:
    other = evidence("https://example.com/x", retrieved_at=YESTERDAY)
    assert not is_stale(other, s, lambda: NOW, guide_changed_at=docs_map.guide_changed_at)
    assert not is_stale(evidence(RUN_PAGE, retrieved_at=YESTERDAY), s, lambda: NOW)


def test_is_stale_positional_call_unchanged(s: Settings) -> None:
    assert not is_stale(evidence(RUN_PAGE, retrieved_at=YESTERDAY), s, lambda: NOW)
    assert is_stale(evidence(RUN_PAGE, retrieved_at=NOW - timedelta(days=40)), s, lambda: NOW)


class FakeMap:
    def __init__(self, verdicts: dict[str, Reality]) -> None:
        self.verdicts = verdicts
        self.closed: list[str] = []
        self.store = self

    async def is_real(self, url: str) -> Reality:
        return self.verdicts.get(url, "unknown")

    async def aclose(self) -> None:
        self.closed.append("map")

    def close(self) -> None:
        self.closed.append("store")


def _patch_check(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    checked: list[str] = []

    async def fake_check(urls: Any, client: Any) -> dict[str, str]:
        found = list(urls)
        checked.extend(found)
        return dict.fromkeys(found, "ok")

    monkeypatch.setattr(cli, "check_links", fake_check)
    return checked


def test_sources_check_use_map_counts_map_hits(
    s: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from csa.grounding.source_map import load_source_maps
    from tests.conftest import REPO_ROOT

    targets = load_source_maps(REPO_ROOT / "config" / "sources")["gcp"].link_targets()
    verdicts: dict[str, Reality] = {targets[0]: "mapped", targets[1]: "head_ok"}
    verdicts[targets[2]] = "missing"
    fake = FakeMap(verdicts)
    monkeypatch.setattr(cli, "open_docs_map", lambda *_a, **_k: fake)
    checked = _patch_check(monkeypatch)
    assert cli.main(["sources", "check", "--cloud", "gcp", "--use-map"], s) == 0
    assert checked == targets[2:]
    assert f"{len(targets)}/{len(targets)} links ok (2 from map)" in capsys.readouterr().out
    assert fake.closed == ["map", "store"]


def test_sources_check_use_map_without_a_map_checks_live(
    s: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "open_docs_map", lambda *_a, **_k: None)
    checked = _patch_check(monkeypatch)
    assert cli.main(["sources", "check", "--cloud", "gcp", "--use-map"], s) == 0
    assert f"{len(checked)}/{len(checked)} links ok (0 from map)" in capsys.readouterr().out


def test_sources_check_default_is_live(
    s: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*_a: Any, **_k: Any) -> None:
        raise AssertionError("the map must not open without --use-map")

    monkeypatch.setattr(cli, "open_docs_map", forbidden)
    checked = _patch_check(monkeypatch)
    assert cli.main(["sources", "check", "--cloud", "gcp"], s) == 0
    assert checked
    assert f"{len(checked)}/{len(checked)} links ok\n" in capsys.readouterr().out
