"""Live checks against the real services. Run with `CSA_LIVE=1 uv run pytest -m live`; they need
GOOGLE_API_KEY (docs MCP, billing catalog) and Application Default Credentials (Vertex)."""

from __future__ import annotations

import asyncio
import json
import os

import boto3
import google.auth
import httpx
import pytest
from google.auth.exceptions import DefaultCredentialsError

from csa.grounding.aws_backend import AwsBackend
from csa.grounding.azure_backend import AzureBackend
from csa.grounding.fetch import check_links
from csa.grounding.gcp_backend import GcpBackend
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
needs_gcp_api_key = pytest.mark.skipif(
    not os.environ.get("GOOGLE_API_KEY"), reason="no GOOGLE_API_KEY"
)


def _has_gcp_adc() -> bool:
    try:
        google.auth.default()
    except DefaultCredentialsError:
        return False
    return True


needs_gcp_adc = pytest.mark.skipif(
    not _has_gcp_adc(), reason="no GCP Application Default Credentials"
)


def api_key() -> str:
    return os.environ["GOOGLE_API_KEY"]


@needs_gcp_api_key
async def test_docs_mcp_exposes_search_documents() -> None:
    tools = await load_gcp_docs_tools(api_key())
    assert SEARCH_TOOL in {t.name for t in tools}


@needs_gcp_api_key
async def test_real_cloud_run_sku_list() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        pricing = GcpPricingClient(api_key(), client)
        service = await pricing.find_service("Cloud Run")
        assert service is not None
        skus = await pricing.list_skus(service["name"], region="us-central1")
    assert skus and all(
        s["source_url"].startswith("https://cloudbilling.googleapis.com") for s in skus
    )


@needs_gcp_adc
async def test_vertex_publisher_list_is_not_empty() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        models = await GcpModelCatalog(client, adc_token_provider).list_publisher_models("google")
    assert models


async def test_live_aws_knowledge_mcp_search() -> None:
    backend = AwsBackend(docs_tools=await load_aws_docs_tools(), pricing=None, bedrock=None)
    assert await backend.search_docs("Lambda quotas")


async def test_live_aws_price_list_lambda() -> None:
    async with httpx.AsyncClient(timeout=60) as client:
        backend = AwsBackend(
            pricing=boto3.client("pricing", region_name="us-east-1"),
            bedrock=None,
            client=client,
        )
        prices = json.loads(await backend.price_lookup("Lambda", "us-east-1", "request", 5))
    assert prices["products"] and prices["products"][0]["prices"]


async def test_live_gcp_public_pricing_page_without_key() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        backend = GcpBackend("", client)
        prices = json.loads(await backend.price_lookup("Cloud Run", "us-central1", "vCPU", 5))
    assert prices["mode"] == "public_pricing_page"
    assert prices["source_url"] == "https://cloud.google.com/run/pricing"
    assert prices["excerpts"]


@needs_aws_credentials
async def test_live_bedrock_catalog_is_not_empty() -> None:
    backend = AwsBackend(bedrock=boto3.client("bedrock", region_name="us-east-1"), pricing=None)
    assert await backend.catalog_models("claude")


@pytest.mark.parametrize("cloud", CLOUDS)
async def test_every_root_and_entry_point_resolves(cloud: str) -> None:
    smap = SourceMap.load(REPO_ROOT / "config" / "sources" / f"{cloud}.yaml")
    # Credentialed API hosts (e.g. cloudbilling/aiplatform) answer 404 on bare `/`; their API
    # entry points are still checked below.
    targets = [
        f"https://{r}/" for r in smap.roots if r not in GcpBackend.credentialed_hosts
    ] + list(smap.entry_points.values())
    async with httpx.AsyncClient(timeout=60, headers={"user-agent": "csa-link-check"}) as client:
        results = await check_links(targets, client)
        transient = [u for u, r in results.items() if r != "ok"]
        if transient:
            await asyncio.sleep(1.0)
            results.update(await check_links(transient, client))
    assert {u: r for u, r in results.items() if r != "ok"} == {}


async def test_live_azure_learn_mcp_search() -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        backend = AzureBackend(client, docs_tools=await load_azure_docs_tools())
        assert await backend.search_docs("Azure Functions scale limits")


async def test_live_azure_retail_prices_functions_westeurope() -> None:
    async with httpx.AsyncClient(timeout=60) as client:
        backend = AzureBackend(client)
        prices = json.loads(await backend.price_lookup("Functions", "westeurope", None, 5))
    assert prices["items"] and prices["items"][0]["currencyCode"] == "USD"
