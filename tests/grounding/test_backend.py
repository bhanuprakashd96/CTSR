from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from csa.cloud.profiles import profile_for
from csa.config import Settings
from csa.grounding.backend import PublisherModel
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import MODEL_PAGE, NOW, VENDORS

BEDROCK_PAGE = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"
STAGE1_GCP_TOOLS = {
    "search_gcp_docs", "fetch_official_page", "gcp_price_lookup", "gcp_model_catalog",
    "oss_project_info", "source_map_lookup", "web_search", "fetch_community_page",
    "verify_claim", "search_documents", "search_standards", "browse_docs",
}  # fmt: skip


class FakeBackend:
    """Backend for an AWS-profile box; counts calls so the tests see what the tools forwarded."""

    cloud = "aws"
    credentialed_hosts = frozenset({"pricing.example"})
    models_fallback_entry = "bedrock_models"
    catalog_source_url = None

    def __init__(self) -> None:
        self.prices: list[tuple[Any, ...]] = []

    async def search_docs(self, query: str) -> str | None:
        return f"hit for {query}"

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        self.prices.append((service, region, query, limit))
        return json.dumps({"service": service})

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        return [
            PublisherModel(
                model_id="m", publisher="p", launch_stage="ACTIVE", source_url=MODEL_PAGE
            )
        ]

    async def service_names(self) -> set[str] | None:
        return None


def box(s: Settings, cloud: Any, backend: Any, client: httpx.AsyncClient) -> GroundingTools:
    maps = {
        c: SourceMap.load(REPO_ROOT / "config" / "sources" / f"{c}.yaml") for c in ("gcp", "aws")
    }
    return GroundingTools(
        s, cloud=cloud, backend=backend, source_maps=maps, vendors=VENDORS, client=client,
        clock=lambda: NOW,
    )  # fmt: skip


def test_gcp_backend_tools_keep_their_names(make_tools: Any) -> None:
    names = {t.name for t in make_tools().as_langchain_tools("gcp_lead")}
    assert names == STAGE1_GCP_TOOLS


async def test_tool_names_come_from_the_cloud_profile(
    s: Settings, client: httpx.AsyncClient
) -> None:
    tools = box(s, "aws", FakeBackend(), client)
    p = profile_for("aws")
    assert {p.docs_tool, p.price_tool, p.model_tool} <= {t for t in tools._tools}
    assert "search_gcp_docs" not in tools
    assert tools.credentialed_hosts == frozenset({"pricing.example"})


async def test_tools_forward_to_the_backend_and_cap_the_default_limit(
    s: Settings, client: httpx.AsyncClient
) -> None:
    backend = FakeBackend()
    tools = box(s, "aws", backend, client)
    assert await tools["search_aws_docs"].ainvoke({"query": "q"}) == "hit for q"
    await tools["aws_price_lookup"].ainvoke({"service": "Lambda", "region": "us-east-1"})
    assert backend.prices == [("Lambda", "us-east-1", None, 20)]
    listed = json.loads(await tools["aws_model_catalog"].ainvoke({}))
    assert [m["model_id"] for m in listed] == ["m"]


async def test_gcp_backend_without_docs_tools_has_no_search(client: httpx.AsyncClient) -> None:
    assert await GcpBackend("k", client).search_docs("q") is None


@pytest.mark.parametrize("model", [None, "nomatch"])
async def test_catalog_models_none_when_backend_has_no_catalog(
    s: Settings, client: httpx.AsyncClient, model: str | None
) -> None:
    class NoCatalog(FakeBackend):
        async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
            return None

    assert await box(s, "aws", NoCatalog(), client).catalog_models(model) is None


async def test_model_tool_without_a_catalog_reads_the_fallback_page_not_an_empty_list(
    s: Settings, client: httpx.AsyncClient, router: respx.MockRouter
) -> None:
    class NoCatalog(FakeBackend):
        async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
            return None

    router.get(BEDROCK_PAGE).respond(200, text="<html><body>Bedrock models page</body></html>")
    out = await box(s, "aws", NoCatalog(), client)["aws_model_catalog"].ainvoke({})
    assert "Bedrock models page" in out and out != "[]"


def test_cache_and_evidence_hooks_cover_every_profiled_cloud_tool() -> None:
    from csa.cloud.profiles import PROFILES
    from csa.hooks.cache import TOOL_KINDS
    from csa.hooks.evidence import EVIDENCE_TOOLS

    for p in PROFILES.values():
        assert TOOL_KINDS[p.docs_tool] == "docs"
        assert TOOL_KINDS[p.price_tool] == "price"
        assert TOOL_KINDS[p.model_tool] == "model"
        assert {p.docs_tool, p.price_tool, p.model_tool} <= EVIDENCE_TOOLS
