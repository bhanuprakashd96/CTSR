"""Live checks against the real services. Run with `CSA_LIVE=1 uv run pytest -m live`; they need
GOOGLE_API_KEY (docs MCP, billing catalog) and Application Default Credentials (Vertex)."""

from __future__ import annotations

import json
import os

import boto3
import httpx
import pytest

from csa.grounding.aws_backend import AwsBackend
from csa.grounding.azure_backend import AzureBackend
from csa.grounding.fetch import check_links
from csa.grounding.gcp_models import GcpModelCatalog, adc_token_provider
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.mcp_tools import (
    SEARCH_TOOL,
    load_aws_docs_tools,
    load_azure_docs_tools,
    load_gcp_docs_tools,
)
from csa.grounding.source_map import SourceMap
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.live
CLOUDS = ("gcp", "aws", "azure")
needs_aws_credentials = pytest.mark.skipif(
    boto3.Session().get_credentials() is None, reason="no AWS credentials"
)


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


async def test_live_aws_knowledge_mcp_search() -> None:
    backend = AwsBackend(docs_tools=await load_aws_docs_tools(), pricing=None, bedrock=None)
    assert await backend.search_docs("Lambda quotas")


@needs_aws_credentials
async def test_live_aws_price_list_lambda() -> None:
    backend = AwsBackend(pricing=boto3.client("pricing", region_name="us-east-1"), bedrock=None)
    prices = json.loads(await backend.price_lookup("Lambda", "us-east-1", "request", 5))
    assert prices["products"] and prices["products"][0]["prices"]


@needs_aws_credentials
async def test_live_bedrock_catalog_is_not_empty() -> None:
    backend = AwsBackend(bedrock=boto3.client("bedrock", region_name="us-east-1"), pricing=None)
    assert await backend.catalog_models("claude")


@pytest.mark.parametrize("cloud", CLOUDS)
async def test_every_root_and_entry_point_resolves(cloud: str) -> None:
    smap = SourceMap.load(REPO_ROOT / "config" / "sources" / f"{cloud}.yaml")
    targets = [f"https://{r}/" for r in smap.roots] + list(smap.entry_points.values())
    async with httpx.AsyncClient(timeout=30, headers={"user-agent": "csa-link-check"}) as client:
        results = await check_links(targets, client)
    assert {u: r for u, r in results.items() if r != "ok"} == {}


async def test_live_azure_learn_mcp_search() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        backend = AzureBackend(client, docs_tools=await load_azure_docs_tools())
        assert await backend.search_docs("Azure Functions scale limits")


async def test_live_azure_retail_prices_functions_westeurope() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        backend = AzureBackend(client)
        prices = json.loads(await backend.price_lookup("Functions", "westeurope", None, 5))
    assert prices["items"] and prices["items"][0]["currencyCode"] == "USD"
