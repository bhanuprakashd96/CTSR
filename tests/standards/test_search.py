from __future__ import annotations

import json
from datetime import UTC, datetime

from langgraph.store.memory import InMemoryStore

from csa.grounding.fetch import FetchedPage
from csa.memory.store import NS
from csa.standards.library import standards_search_tool
from tests.standards.conftest import control, pack, source_doc

ORG = "acme"
OFFICIAL = "https://owasp.org/Top10/A01_2021-Broken_Access_Control/"


def library() -> list:  # type: ignore[type-arg]
    owasp = pack(
        "owasp",
        [
            control(
                "A01", "must", title="Broken access control", summary="enforce least privilege"
            ),
            control("A02", title="Cryptographic failures", summary="encrypt data at rest"),
        ],
        sources=[source_doc("https://owasp.org/Top10/")],
    )
    return [owasp]


class Fetcher:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def __call__(self, url: str) -> FetchedPage:
        self.urls.append(url)
        return FetchedPage(
            url=url, text="page text", sha256="0" * 64, retrieved_at=datetime.now(UTC)
        )


async def call(tool, **args):  # type: ignore[no-untyped-def]
    return json.loads(await tool.ainvoke(args))


async def test_query_returns_matching_controls_first(store: InMemoryStore) -> None:
    tool = standards_search_tool(library(), store, Fetcher(), org_id=ORG)
    hits = await call(tool, query="encrypt data at rest")
    assert hits[0]["control_id"] == "A02" and hits[0]["pack"] == "owasp"
    assert {h["control_id"] for h in hits} == {"A01", "A02"}


async def test_query_also_searches_imported_sops(store: InMemoryStore) -> None:
    await store.aput(
        NS.org_docs(ORG), "sop-1", {"text": "rotate secrets every 90 days", "source": "sec-sop.md"}
    )
    tool = standards_search_tool(library(), store, Fetcher(), org_id=ORG)
    hits = await call(tool, query="rotate secrets")
    sop = [h for h in hits if h["kind"] == "sop"]
    assert sop and sop[0]["source"] == "sec-sop.md"


async def test_controls_no_longer_in_the_library_are_not_returned(store: InMemoryStore) -> None:
    await standards_search_tool(library(), store, Fetcher(), org_id=ORG).ainvoke({"query": "x"})
    slim = [library()[0].model_copy(update={"controls": library()[0].controls[:1]})]
    hits = await call(standards_search_tool(slim, store, Fetcher(), org_id=ORG), query="encrypt")
    assert {h["control_id"] for h in hits if h["kind"] == "control"} == {"A01"}


async def test_deep_lookup_fetches_an_official_standards_page_once_per_run(
    store: InMemoryStore,
) -> None:
    fetch = Fetcher()
    tool = standards_search_tool(library(), store, fetch, org_id=ORG)
    first = await call(tool, url=OFFICIAL)
    again = await call(tool, url=OFFICIAL)
    assert first["text"] == "page text" and first == again
    assert fetch.urls == [OFFICIAL]


async def test_deep_lookup_rejects_a_non_standards_host(store: InMemoryStore) -> None:
    fetch = Fetcher()
    tool = standards_search_tool(library(), store, fetch, org_id=ORG)
    for url in (
        "https://medium.com/owasp-top-10",
        "http://owasp.org/Top10/",
        "https://evilowasp.org/",
    ):
        assert (await call(tool, url=url))["status"] == "REJECTED"
    assert fetch.urls == []


async def test_deep_lookup_reports_unverified_when_the_fetch_fails(store: InMemoryStore) -> None:
    async def boom(url: str) -> FetchedPage:
        raise RuntimeError("down")

    tool = standards_search_tool(library(), store, boom, org_id=ORG)
    assert (await call(tool, url=OFFICIAL))["status"] == "UNVERIFIED"
