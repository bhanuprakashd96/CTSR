"""Live checks against the real services. Run with `CSA_LIVE=1 uv run pytest -m live`; they need
GOOGLE_API_KEY (docs MCP, billing catalog) and Application Default Credentials (Vertex)."""

from __future__ import annotations

import os

import httpx
import pytest

from csa.grounding.fetch import check_links
from csa.grounding.gcp_models import GcpModelCatalog, adc_token_provider
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.mcp_tools import SEARCH_TOOL, load_gcp_docs_tools
from csa.grounding.source_map import SourceMap
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.live
CLOUDS = ("gcp", "aws", "azure")


def api_key() -> str:
    return os.environ["GOOGLE_API_KEY"]


async def test_docs_mcp_exposes_search_documents() -> None:
    tools = await load_gcp_docs_tools(api_key())
    assert SEARCH_TOOL in {t.name for t in tools}


async def test_real_cloud_run_sku_list() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        pricing = GcpPricingClient(api_key(), client)
        service = await pricing.find_service("Cloud Run")
        assert service is not None
        skus = await pricing.list_skus(service["name"], region="us-central1")
    assert skus and all(
        s["source_url"].startswith("https://cloudbilling.googleapis.com") for s in skus
    )


async def test_vertex_publisher_list_is_not_empty() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        models = await GcpModelCatalog(client, adc_token_provider).list_publisher_models("google")
    assert models


@pytest.mark.parametrize("cloud", CLOUDS)
async def test_every_root_and_entry_point_resolves(cloud: str) -> None:
    smap = SourceMap.load(REPO_ROOT / "config" / "sources" / f"{cloud}.yaml")
    targets = [f"https://{r}/" for r in smap.roots] + list(smap.entry_points.values())
    async with httpx.AsyncClient(timeout=30, headers={"user-agent": "csa-link-check"}) as client:
        results = await check_links(targets, client)
    assert {u: r for u, r in results.items() if r != "ok"} == {}
