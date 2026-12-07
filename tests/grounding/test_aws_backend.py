from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from botocore.exceptions import NoCredentialsError
from langchain_core.tools import BaseTool, StructuredTool

from csa.cloud.profiles import AWS_MODEL_PAGE_CHARS, AWS_UNFILTERED_MODEL_CAP
from csa.config import Settings
from csa.grounding.aws_backend import (
    MAX_PRICE_PAGES,
    AwsBackend,
    client_config,
    price_pages,
)
from csa.grounding.backend import MAX_PRICE_RESULTS
from csa.grounding.docs_search import DOCS_RESULT_LIMIT
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.review.critics import _catalog_defects
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import NOW, VENDORS

BEDROCK_PAGE = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"


def product(sku: str, family: str, usage: str, usd: str, **extra: str) -> str:
    return json.dumps(
        {
            "product": {
                "sku": sku,
                "productFamily": family,
                "attributes": {"usagetype": usage, "servicecode": "AWSLambda", "x": "y", **extra},
            },
            "terms": {
                "OnDemand": {
                    f"{sku}.JRTCKXETXF": {
                        "effectiveDate": "2026-12-01T00:00:00Z",
                        "priceDimensions": {
                            f"{sku}.JRTCKXETXF.6YS6EN2CT7": {
                                "unit": "GB-Second",
                                "description": "a very long description " * 20,
                                "pricePerUnit": {"USD": usd},
                            }
                        },
                    }
                }
            },
            "version": "20261201",
        }
    )


class StubPricing:
    def __init__(self, pages: list[list[str]] | None = None) -> None:
        self.pages = pages or [
            [
                product("S1", "Serverless", "USE1-Lambda-GB-Second", "0.0000166667"),
                product("S2", "Serverless", "USE1-Request", "0.0000002"),
            ]
        ]
        self.product_calls: list[dict[str, Any]] = []

    def describe_services(self, **_: Any) -> dict[str, Any]:
        return {"Services": [{"ServiceCode": "AWSLambda"}, {"ServiceCode": "AmazonEC2"}]}

    def get_products(self, **kwargs: Any) -> dict[str, Any]:
        self.product_calls.append(kwargs)
        index = len(self.product_calls) - 1
        body: dict[str, Any] = {"PriceList": self.pages[index]}
        if index + 1 < len(self.pages):
            body["NextToken"] = str(index + 1)
        return body


class StubBedrock:
    def list_foundation_models(self, **_: Any) -> dict[str, Any]:
        def summary(model_id: str, status: str) -> dict[str, Any]:
            return {
                "modelId": model_id,
                "modelName": model_id,
                "providerName": "Anthropic",
                "inputModalities": ["TEXT", "IMAGE"],
                "outputModalities": ["TEXT"],
                "modelLifecycle": {"status": status},
                "responseStreamingSupported": True,
                "customizationsSupported": [],
            }

        return {
            "modelSummaries": [
                summary("anthropic.claude-new-v1:0", "ACTIVE"),
                summary("anthropic.claude-old-v1:0", "LEGACY"),
                summary("amazon.titan-embed-v1", "ACTIVE"),
            ]
        }


class NoCredentials:
    def describe_services(self, **_: Any) -> dict[str, Any]:
        raise NoCredentialsError()

    get_products = list_foundation_models = describe_services


def search_tool(text: str, name: str = "aws___search_documentation") -> BaseTool:
    async def search(search_phrase: str, limit: int = 10) -> str:
        """Docs search."""
        return text

    return StructuredTool.from_function(coroutine=search, name=name)


def box(
    s: Settings,
    client: httpx.AsyncClient,
    *,
    pricing: Any = None,
    bedrock: Any = None,
    docs: list[BaseTool] | None = None,
    timeout_s: float = 30.0,
    price_page_urls: dict[str, str] | None = None,
) -> GroundingTools:
    backend = AwsBackend(
        docs_tools=docs or [], pricing=pricing or StubPricing(), bedrock=bedrock or StubBedrock(),
        timeout_s=timeout_s, price_page_urls=price_page_urls,
    )  # fmt: skip
    maps = {"aws": SourceMap.load(REPO_ROOT / "config" / "sources" / "aws.yaml")}
    return GroundingTools(
        s, cloud="aws", backend=backend, source_maps=maps, vendors=VENDORS, client=client,
        clock=lambda: NOW,
    )  # fmt: skip


async def test_aws_price_lookup_filters_by_region_and_query(
    s: Settings, client: httpx.AsyncClient
) -> None:
    pricing = StubPricing()
    out = json.loads(
        await box(s, client, pricing=pricing)["aws_price_lookup"].ainvoke(
            {"service": "Lambda", "region": "us-east-1", "query": "request"}
        )
    )
    [call] = pricing.product_calls
    assert call["ServiceCode"] == "AWSLambda"
    assert call["Filters"] == [{"Type": "TERM_MATCH", "Field": "regionCode", "Value": "us-east-1"}]
    assert out["region"] == "us-east-1" and out["total_matches"] == 1
    assert "source_url" not in out
    [item] = out["products"]
    assert item == {
        "sku": "S2",
        "product_family": "Serverless",
        "attributes": {"usagetype": "USE1-Request"},
        "prices": [{"unit": "GB-Second", "usd": "0.0000002"}],
        "effective_date": "2026-12-01",
    }


async def test_aws_price_lookup_caps_results_and_pages(
    s: Settings, client: httpx.AsyncClient
) -> None:
    pages = [[product(f"S{i}", "F", "u", "1") for i in range(3)]] * (MAX_PRICE_PAGES + 2)
    pricing = StubPricing(pages)
    out = json.loads(
        await box(s, client, pricing=pricing)["aws_price_lookup"].ainvoke(
            {"service": "AWSLambda", "limit": 2}
        )
    )
    assert len(pricing.product_calls) == MAX_PRICE_PAGES
    assert len(out["products"]) == 2 and out["truncated"] is True


async def test_aws_price_lookup_unknown_service_is_not_found(
    s: Settings, client: httpx.AsyncClient
) -> None:
    out = json.loads(await box(s, client)["aws_price_lookup"].ainvoke({"service": "Nope"}))
    assert out["status"] == "NOT_FOUND"


async def test_aws_catalog_maps_legacy_to_retired(s: Settings, client: httpx.AsyncClient) -> None:
    models = await box(s, client).catalog_models("claude")
    assert models is not None
    by_id = {m.model_id: m for m in models}
    assert set(by_id) == {"anthropic.claude-new-v1:0", "anthropic.claude-old-v1:0"}
    assert by_id["anthropic.claude-old-v1:0"].is_retired_or_deprecated
    assert not by_id["anthropic.claude-new-v1:0"].is_retired_or_deprecated
    assert by_id["anthropic.claude-new-v1:0"].modalities == "in:TEXT,IMAGE out:TEXT"
    listed = json.loads(await box(s, client)["aws_model_catalog"].ainvoke({"model": "titan"}))
    assert listed == {
        "source_url": BEDROCK_PAGE,
        "models": [
            {
                "model_id": "amazon.titan-embed-v1",
                "publisher": "Anthropic",
                "launch_stage": "ACTIVE",
                "modalities": "in:TEXT,IMAGE out:TEXT",
            }
        ],
    }


async def test_aws_catalog_states_source_url_once(s: Settings, client: httpx.AsyncClient) -> None:
    raw = await box(s, client)["aws_model_catalog"].ainvoke({})
    assert raw.count(BEDROCK_PAGE) == 1


async def test_aws_price_query_miss_after_truncation_is_incomplete_not_empty(
    s: Settings, client: httpx.AsyncClient
) -> None:
    pages = [[product(f"S{i}", "F", "u", "1") for i in range(3)]] * (MAX_PRICE_PAGES + 1)
    out = json.loads(
        await box(s, client, pricing=StubPricing(pages))["aws_price_lookup"].ainvoke(
            {"service": "AWSLambda", "query": "m5.large"}
        )
    )
    assert out["status"] == "INCOMPLETE"
    assert out["total_matches"] == 0 and "truncated" in out["reason"]


async def test_aws_price_query_hit_after_truncation_still_flags_truncated(
    s: Settings, client: httpx.AsyncClient
) -> None:
    pages = [[product("S1", "F", "u", "1")]] * (MAX_PRICE_PAGES + 1)
    out = json.loads(
        await box(s, client, pricing=StubPricing(pages))["aws_price_lookup"].ainvoke(
            {"service": "AWSLambda", "query": "S1"}
        )
    )
    assert out["truncated"] is True and out["total_matches"] == MAX_PRICE_PAGES
    assert "status" not in out


async def test_aws_service_names_are_codes_with_and_without_prefix(
    s: Settings, client: httpx.AsyncClient
) -> None:
    assert await box(s, client).service_names() == {"awslambda", "amazonec2", "lambda", "ec2"}


async def test_aws_tools_without_credentials_are_unverified(
    s: Settings, client: httpx.AsyncClient, router: respx.MockRouter
) -> None:
    router.get(BEDROCK_PAGE).respond(200, text="<html><body>Bedrock models</body></html>")
    tools = box(s, client, pricing=NoCredentials(), bedrock=NoCredentials())
    price = json.loads(await tools["aws_price_lookup"].ainvoke({"service": "Lambda"}))
    assert price["status"] == "UNVERIFIED"
    models = await tools["aws_model_catalog"].ainvoke({})
    assert "Bedrock models" in models and "UNVERIFIED" not in models
    assert await tools.catalog_models() is None


async def test_aws_docs_search_unavailable_is_unverified(
    s: Settings, client: httpx.AsyncClient
) -> None:
    out = json.loads(await box(s, client)["search_aws_docs"].ainvoke({"query": "Lambda quotas"}))
    assert out["status"] == "UNVERIFIED"
    other = [search_tool("x", name="aws___read_documentation")]
    out = json.loads(await box(s, client, docs=other)["search_aws_docs"].ainvoke({"query": "q"}))
    assert out["status"] == "UNVERIFIED"


async def test_aws_docs_search_returns_compact_hits(s: Settings, client: httpx.AsyncClient) -> None:
    hits = [
        {"rank_order": i, "url": f"https://docs.aws.amazon.com/{i}", "title": f"T{i}",
         "context": "snippet " * 200, "extra": "dropped"}
        for i in range(DOCS_RESULT_LIMIT + 5)
    ]  # fmt: skip
    tool = search_tool(json.dumps({"content": {"result": hits}}))
    out = json.loads(
        await box(s, client, docs=[tool])["search_aws_docs"].ainvoke({"query": "Lambda quotas"})
    )
    assert len(out) == DOCS_RESULT_LIMIT
    assert set(out[0]) == {"title", "url", "snippet"} and len(out[0]["snippet"]) <= 300


async def test_aws_docs_search_truncates_unstructured_text(
    s: Settings, client: httpx.AsyncClient
) -> None:
    tool = search_tool("plain text " * 1000)
    out = await box(s, client, docs=[tool])["search_aws_docs"].ainvoke({"query": "q"})
    assert out.startswith("plain text") and len(out) <= 2000


class SlowPricing(StubPricing):
    def describe_services(self, **_: Any) -> dict[str, Any]:
        time.sleep(0.5)
        return super().describe_services()


async def test_aws_boto3_calls_time_out_into_unverified(
    s: Settings, client: httpx.AsyncClient
) -> None:
    tools = box(s, client, pricing=SlowPricing(), timeout_s=0.05)
    out = json.loads(await tools["aws_price_lookup"].ainvoke({"service": "Lambda"}))
    assert out["status"] == "UNVERIFIED" and "TimeoutError" in out["reason"]
    assert await tools.service_names() is None


async def test_aws_catalog_models_time_out_into_none(
    s: Settings, client: httpx.AsyncClient
) -> None:
    class SlowBedrock(StubBedrock):
        def list_foundation_models(self, **_: Any) -> dict[str, Any]:
            time.sleep(0.5)
            return super().list_foundation_models()

    tools = box(s, client, bedrock=SlowBedrock(), timeout_s=0.05)
    assert await tools.catalog_models() is None
    backend = AwsBackend(
        docs_tools=[], pricing=StubPricing(), bedrock=SlowBedrock(), timeout_s=0.05
    )
    with pytest.raises(TimeoutError):
        await backend.catalog_models(None)


async def test_aws_service_codes_are_described_once_per_backend(
    s: Settings, client: httpx.AsyncClient
) -> None:
    class Counting(StubPricing):
        calls = 0

        def describe_services(self, **kwargs: Any) -> dict[str, Any]:
            Counting.calls += 1
            return super().describe_services(**kwargs)

    tools = box(s, client, pricing=Counting())
    await tools["aws_price_lookup"].ainvoke({"service": "Lambda"})
    await tools.service_names()
    assert Counting.calls == 1


def test_aws_clients_do_not_retry() -> None:
    config = client_config(30.0)
    assert config.retries == {"total_max_attempts": 1, "mode": "standard"}
    assert config.connect_timeout == config.read_timeout == 15.0


async def test_price_limit_is_clamped_for_every_backend(
    s: Settings, client: httpx.AsyncClient
) -> None:
    pages = [[product(f"S{i}", "F", "u", "1") for i in range(MAX_PRICE_RESULTS + 10)]]
    out = json.loads(
        await box(s, client, pricing=StubPricing(pages))["aws_price_lookup"].ainvoke(
            {"service": "AWSLambda", "limit": 10_000}
        )
    )
    assert len(out["products"]) == MAX_PRICE_RESULTS


async def test_unfiltered_aws_model_catalog_is_compact_but_the_critic_list_is_whole(
    s: Settings, client: httpx.AsyncClient
) -> None:
    class Many(StubBedrock):
        def list_foundation_models(self, **_: Any) -> dict[str, Any]:
            return {
                "modelSummaries": [
                    {
                        "modelId": f"m{i}",
                        "providerName": "P",
                        "modelLifecycle": {"status": "ACTIVE"},
                    }
                    for i in range(AWS_UNFILTERED_MODEL_CAP + 10)
                ]
            }

    tools = box(s, client, bedrock=Many())
    listed = json.loads(await tools["aws_model_catalog"].ainvoke({}))
    assert len(listed["models"]) == AWS_UNFILTERED_MODEL_CAP
    filtered = json.loads(await tools["aws_model_catalog"].ainvoke({"model": "m"}))
    assert len(filtered["models"]) == AWS_UNFILTERED_MODEL_CAP + 10
    assert len(await tools.catalog_models() or []) == AWS_UNFILTERED_MODEL_CAP + 10


async def test_bedrock_fallback_page_is_truncated_to_the_small_cap(
    s: Settings, client: httpx.AsyncClient, router: respx.MockRouter
) -> None:
    router.get(BEDROCK_PAGE).respond(200, text="<html><body>" + "model " * 5000 + "</body></html>")
    tools = box(s, client, bedrock=NoCredentials())
    page = json.loads(await tools["aws_model_catalog"].ainvoke({}))
    assert len(page["text"]) == AWS_MODEL_PAGE_CHARS and page["truncated"] is True


async def test_aws_price_source_url_comes_from_the_source_map_or_is_omitted(
    s: Settings, client: httpx.AsyncClient
) -> None:
    source_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "aws.yaml")
    pages = price_pages(source_map)
    assert pages["bedrock"] == "https://aws.amazon.com/bedrock/pricing/"
    assert all("{" not in url for url in pages.values())

    class Bedrock(StubPricing):
        def describe_services(self, **_: Any) -> dict[str, Any]:
            return {"Services": [{"ServiceCode": "AmazonBedrock"}]}

    tools = box(s, client, pricing=Bedrock(), price_page_urls=pages)
    out = json.loads(await tools["aws_price_lookup"].ainvoke({"service": "Amazon Bedrock"}))
    assert out["source_url"] == pages["bedrock"]


async def test_aws_catalog_ids_such_as_amazon_s3_pass_the_catalog_critic(
    s: Settings, client: httpx.AsyncClient
) -> None:
    class WithS3(StubPricing):
        def describe_services(self, **_: Any) -> dict[str, Any]:
            return {"Services": [{"ServiceCode": c} for c in ("AmazonS3", "AWSLambda")]}

    services = await box(s, client, pricing=WithS3()).service_names()
    records = [
        SimpleNamespace(id="r1", catalog_ids=["Amazon S3", "AWS Lambda", "Lambda", "S3"]),
        SimpleNamespace(id="r2", catalog_ids=["Amazon Funky"]),
    ]
    assert _catalog_defects(records, services, "aws") == [  # type: ignore[arg-type]
        "r2: catalog id 'Amazon Funky' is not in the AWS price list"
    ]


async def test_aws_bulk_pricing_fallback_without_credentials(
    s: Settings, client: httpx.AsyncClient, router: respx.MockRouter
) -> None:
    from csa.grounding.aws_backend import BULK_BASE_URL, BULK_INDEX_URL, PRICING_HOME_URL

    router.get(BULK_INDEX_URL).respond(
        json={
            "offers": {
                "AWSLambda": {
                    "offerCode": "AWSLambda",
                    "currentRegionIndexUrl": "/offers/v1.0/aws/AWSLambda/current/region_index.json",
                    "currentVersionUrl": "/offers/v1.0/aws/AWSLambda/current/index.json",
                }
            }
        }
    )
    router.get(f"{BULK_BASE_URL}/offers/v1.0/aws/AWSLambda/current/region_index.json").respond(
        json={
            "regions": {
                "us-east-1": {
                    "regionCode": "us-east-1",
                    "currentVersionUrl": "/offers/v1.0/aws/AWSLambda/20261201/us-east-1/index.json",
                }
            }
        }
    )
    sku_item = json.loads(product("S1", "Serverless", "USE1-Request", "0.0000002"))
    router.get(
        f"{BULK_BASE_URL}/offers/v1.0/aws/AWSLambda/20261201/us-east-1/index.json"
    ).respond(
        json={
            "products": {"S1": sku_item["product"]},
            "terms": {"OnDemand": {"S1": sku_item["terms"]["OnDemand"]}},
        }
    )
    backend = AwsBackend(pricing=NoCredentials(), bedrock=NoCredentials(), client=client)
    maps = {"aws": SourceMap.load(REPO_ROOT / "config" / "sources" / "aws.yaml")}
    tools = GroundingTools(
        s, cloud="aws", backend=backend, source_maps=maps, vendors=VENDORS, client=client,
        clock=lambda: NOW,
    )  # fmt: skip
    out = json.loads(
        await tools["aws_price_lookup"].ainvoke(
            {"service": "Lambda", "region": "us-east-1", "query": "request"}
        )
    )
    assert out["service"] == "AWSLambda" and out["total_matches"] == 1
    assert out["source_url"] == PRICING_HOME_URL
    assert out["products"][0]["sku"] == "S1"
    assert await tools.service_names() == {"awslambda", "lambda"}
    missing_region = json.loads(
        await tools["aws_price_lookup"].ainvoke({"service": "Lambda", "region": "ap-south-9"})
    )
    assert missing_region["total_matches"] == 0 and missing_region["products"] == []
    missing_service = json.loads(await tools["aws_price_lookup"].ainvoke({"service": "Nope"}))
    assert missing_service["status"] == "NOT_FOUND"
