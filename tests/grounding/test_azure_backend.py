from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
from langchain_core.tools import BaseTool, StructuredTool

from csa.cloud.profiles import profile_for
from csa.config import Settings
from csa.grounding.azure_backend import (
    AZURE_MAX_PAGES,
    PRICES_URL,
    AzureBackend,
)
from csa.grounding.backend import MAX_PRICE_RESULTS
from csa.grounding.docs_search import DOCS_RESULT_LIMIT
from csa.grounding.source_map import SourceEntry, SourceMap
from csa.grounding.tools import GroundingTools
from tests.grounding.conftest import NOW, VENDORS

FOUNDRY_PAGE = "https://learn.microsoft.com/azure/ai-foundry/foundry-models/concepts/models"


def item(sku: str, meter: str = "Execution Time", service: str = "Functions", **extra: Any) -> dict:
    return {
        "currencyCode": "USD", "retailPrice": 0.000016, "unitPrice": 0.000016,
        "armRegionName": "westeurope", "location": "EU West", "effectiveStartDate": "2026-12-01",
        "meterId": "m-id", "meterName": meter, "productId": "p-id", "skuId": "s-id",
        "productName": "Functions", "skuName": sku, "serviceName": service, "serviceId": "x",
        "serviceFamily": "Compute", "unitOfMeasure": "1 Second", "type": "Consumption",
        "isPrimaryMeterRegion": True, "armSkuName": "a", **extra,
    }  # fmt: skip


def foundry_map() -> dict[str, SourceMap]:
    entry = SourceEntry(
        name="foundry_models", url_pattern=FOUNDRY_PAGE, holds="models", tool="fetch",
        when=["always"], queries=[], evidence_kind="model", max_age_days=7,
    )  # fmt: skip
    return {
        "azure": SourceMap(
            cloud="azure",
            map_version="t",
            roots=["learn.microsoft.com", "prices.azure.com"],
            entry_points={},
            areas={"models": [entry]},  # type: ignore[dict-item]
        )
    }


def search_tool(text: str, name: str = "microsoft_docs_search") -> BaseTool:
    async def search(query: str) -> str:
        """Docs search."""
        return text

    return StructuredTool.from_function(coroutine=search, name=name)


def box(
    s: Settings,
    handler: Any = None,
    docs: list[BaseTool] | None = None,
) -> tuple[GroundingTools, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if handler is None:
            return httpx.Response(200, json={"Items": [item("Standard")]})
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    backend = AzureBackend(client, docs_tools=docs or [])
    tools = GroundingTools(
        s, cloud="azure", backend=backend, source_maps=foundry_map(), vendors=VENDORS,
        client=client, clock=lambda: NOW,
    )  # fmt: skip
    return tools, seen


async def test_azure_prices_follow_next_page_and_escape_quotes(s: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "page2" in str(request.url):
            return httpx.Response(200, json={"Items": [item("Premium")]})
        return httpx.Response(
            200, json={"Items": [item("Standard")], "NextPageLink": f"{PRICES_URL}?page2=1"}
        )

    tools, seen = box(s, handler)
    out = json.loads(
        await tools["azure_price_lookup"].ainvoke(
            {"service": "Bob's Functions", "region": "westeurope"}
        )
    )
    assert len(seen) == 2 and "page2" in str(seen[1].url)
    flt = parse_qs(urlsplit(str(seen[0].url)).query)["$filter"][0]
    assert flt == "serviceName eq 'Bob''s Functions' and armRegionName eq 'westeurope'"
    assert out["total_matches"] == 2 and out["region"] == "westeurope"
    assert out["source_url"] == str(seen[0].url)
    assert out["truncated"] is False


async def test_azure_prices_return_the_compact_projection_only(s: Settings) -> None:
    tools, _ = box(s)
    out = json.loads(await tools["azure_price_lookup"].ainvoke({"service": "Functions"}))
    assert set(out["items"][0]) == {
        "skuName", "productName", "serviceName", "armRegionName", "meterName", "unitOfMeasure",
        "retailPrice", "currencyCode", "type", "effectiveStartDate",
    }  # fmt: skip


async def test_azure_prices_filter_by_query_and_clamp_limit(s: Settings) -> None:
    items = [item(f"S{i}", meter="Execution Time") for i in range(MAX_PRICE_RESULTS + 10)]
    items.append(item("Odd", meter="Requests"))
    tools, _ = box(s, lambda r: httpx.Response(200, json={"Items": items}))
    hit = json.loads(
        await tools["azure_price_lookup"].ainvoke({"service": "Functions", "query": "requests"})
    )
    assert hit["total_matches"] == 1 and hit["items"][0]["skuName"] == "Odd"
    many = json.loads(
        await tools["azure_price_lookup"].ainvoke({"service": "Functions", "limit": 10_000})
    )
    assert len(many["items"]) == MAX_PRICE_RESULTS and many["total_matches"] > MAX_PRICE_RESULTS


async def test_azure_prices_stop_at_max_pages(s: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"Items": [item("S")], "NextPageLink": f"{PRICES_URL}?again=1"}
        )

    tools, seen = box(s, handler)
    out = json.loads(await tools["azure_price_lookup"].ainvoke({"service": "Functions"}))
    assert len(seen) == AZURE_MAX_PAGES
    assert out["truncated"] is True and out["total_matches"] == AZURE_MAX_PAGES


async def test_azure_price_query_miss_after_truncation_is_incomplete(s: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"Items": [item("S")], "NextPageLink": f"{PRICES_URL}?again=1"}
        )

    tools, _ = box(s, handler)
    out = json.loads(
        await tools["azure_price_lookup"].ainvoke({"service": "Functions", "query": "nomatch"})
    )
    assert out["status"] == "INCOMPLETE" and out["total_matches"] == 0


async def test_azure_price_http_failure_is_unverified(s: Settings) -> None:
    tools, _ = box(s, lambda r: httpx.Response(500))
    out = json.loads(await tools["azure_price_lookup"].ainvoke({"service": "Functions"}))
    assert out["status"] == "UNVERIFIED"


async def test_azure_service_names_confirms_each_wanted_id_with_a_filtered_query(
    s: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        flt = parse_qs(urlsplit(str(request.url)).query).get("$filter", [""])[0]
        found = flt == "tolower(serviceName) eq 'azure cosmos db'"
        return httpx.Response(200, json={"Items": [item("a", service="Azure Cosmos DB")] * found})

    tools, seen = box(s, handler)
    wanted = ["Azure Cosmos DB", "Azure Funky"]
    assert await tools.service_names(wanted) == {"Azure Cosmos DB"}
    assert len(seen) == 2
    assert await tools.service_names(wanted) == {"Azure Cosmos DB"}
    assert len(seen) == 2
    assert await tools.service_names(["azure cosmos db"]) == {"azure cosmos db"}


async def test_azure_service_names_escape_quotes_and_fail_to_none(s: Settings) -> None:
    tools, seen = box(s, lambda r: httpx.Response(200, json={"Items": []}))
    assert await tools.service_names(["Bob's"]) == set()
    sent = parse_qs(urlsplit(str(seen[0].url)).query)["$filter"]
    assert sent == ["tolower(serviceName) eq 'bob''s'"]
    failing, _ = box(s, lambda r: httpx.Response(500))
    assert await failing.service_names(["Functions"]) is None


async def test_azure_model_tool_reads_the_foundry_page(s: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == FOUNDRY_PAGE
        return httpx.Response(
            200, text="<html><body>Foundry models gpt-4o</body></html>",
            headers={"content-type": "text/html"},
        )  # fmt: skip

    tools, _ = box(s, handler)
    out = await tools["azure_model_catalog"].ainvoke({})
    assert "Foundry models gpt-4o" in out and "UNVERIFIED" not in out
    assert await tools.catalog_models() is None


async def test_azure_docs_search_unavailable_is_unverified(s: Settings) -> None:
    tools, _ = box(s)
    out = json.loads(await tools["search_azure_docs"].ainvoke({"query": "Functions limits"}))
    assert out["status"] == "UNVERIFIED"
    other = [search_tool("x", name="microsoft_docs_fetch")]
    tools, _ = box(s, docs=other)
    out = json.loads(await tools["search_azure_docs"].ainvoke({"query": "q"}))
    assert out["status"] == "UNVERIFIED"


async def test_azure_docs_search_returns_compact_hits(s: Settings) -> None:
    hits = [
        {"title": f"T{i}", "contentUrl": f"https://learn.microsoft.com/{i}",
         "content": "snippet " * 200, "extra": "dropped"}
        for i in range(DOCS_RESULT_LIMIT + 5)
    ]  # fmt: skip
    tools, _ = box(s, docs=[search_tool(json.dumps({"results": hits}))])
    out = json.loads(await tools["search_azure_docs"].ainvoke({"query": "q"}))
    assert len(out) == DOCS_RESULT_LIMIT
    assert set(out[0]) == {"title", "url", "snippet"} and len(out[0]["snippet"]) <= 300
    assert out[0]["url"] == "https://learn.microsoft.com/0"


def test_azure_profile_names_its_tools() -> None:
    p = profile_for("azure")
    assert (p.docs_tool, p.price_tool, p.model_tool) == (
        "search_azure_docs", "azure_price_lookup", "azure_model_catalog",
    )  # fmt: skip


async def test_azure_retries_429_rate_limit(s: Settings, monkeypatch: Any) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("csa.grounding.azure_backend.asyncio.sleep", no_sleep)
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"Items": [item("Standard")]})

    tools, _ = box(s, handler)
    out = json.loads(await tools["azure_price_lookup"].ainvoke({"service": "Functions"}))
    assert attempts == 2 and out["total_matches"] == 1
