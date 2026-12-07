"""Azure behind `CloudBackend`: Microsoft Learn MCP, Retail Prices API, Foundry model pages.

Every result is a compact projection of the API payload: the agent's context pays for what
these tools return."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection, Sequence
from typing import Any

import httpx
from langchain_core.tools import BaseTool

from csa.grounding.backend import PublisherModel
from csa.grounding.docs_search import find_search_tool, search_with_tool
from csa.schemas.cloud import Cloud

SEARCH_TOOL_MARKER = "docs_search"
PRICES_URL = "https://prices.azure.com/api/retail/prices"
AZURE_MAX_PAGES = 10
AZURE_RATE_LIMIT_RETRIES = 3
AZURE_RETRY_BASE_S = 1.0
AZURE_MAX_RETRY_DELAY_S = 10.0
PRICE_FIELDS = (
    "skuName", "productName", "serviceName", "armRegionName", "meterName", "unitOfMeasure",
    "retailPrice", "currencyCode", "type", "effectiveStartDate",
)  # fmt: skip
QUERY_FIELDS = ("productName", "meterName", "skuName")
DEFAULT_TOOL_TIMEOUT_S = 30.0


def _odata_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _retry_delay_s(response: httpx.Response, attempt: int) -> float:
    raw = response.headers.get("retry-after")
    if raw:
        try:
            return min(max(float(raw), 0.5), AZURE_MAX_RETRY_DELAY_S)
        except ValueError:
            pass
    return float(min(AZURE_RETRY_BASE_S * (2**attempt), AZURE_MAX_RETRY_DELAY_S))


def project_price(item: dict[str, Any]) -> dict[str, Any]:
    return {k: item[k] for k in PRICE_FIELDS if k in item}


class AzureBackend:
    cloud: Cloud = "azure"
    credentialed_hosts: frozenset[str] = frozenset()  # public APIs, no keys
    models_fallback_entry: str = "foundry_models"
    catalog_source_url: str | None = None

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        docs_tools: Sequence[BaseTool] = (),
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
    ) -> None:
        self._client = client
        self._docs_search = find_search_tool(docs_tools, SEARCH_TOOL_MARKER)
        self._timeout_s = timeout_s
        self._known_services: dict[str, bool] = {}

    async def search_docs(self, query: str) -> str | None:
        tool = self._docs_search
        return None if tool is None else await search_with_tool(tool, query)

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        async with asyncio.timeout(self._timeout_s):
            return await self._price_lookup(service, region, query, limit)

    async def _price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        odata = f"serviceName eq {_odata_literal(service)}"
        if region:
            odata += f" and armRegionName eq {_odata_literal(region)}"
        request = self._client.build_request("GET", PRICES_URL, params={"$filter": odata})
        source_url = str(request.url)
        items: list[dict[str, Any]] = []
        next_url = source_url
        for _ in range(AZURE_MAX_PAGES):
            body = await self._get_json(next_url)
            items += body.get("Items", [])
            next_url = body.get("NextPageLink") or ""
            if not next_url:
                break
        if query:
            wanted = query.lower()
            items = [
                i for i in items if any(wanted in str(i.get(f, "")).lower() for f in QUERY_FIELDS)
            ]
        if query and next_url and not items:
            return json.dumps(
                {
                    "status": "INCOMPLETE",
                    "reason": (
                        f"no match in the first {AZURE_MAX_PAGES} pages and the list was "
                        "truncated; narrow with region or a more specific service"
                    ),
                    "total_matches": 0,
                }
            )
        return json.dumps(
            {
                "service": service,
                "source_url": source_url,
                "region": region,
                "total_matches": len(items),
                "truncated": bool(next_url),
                "items": [project_price(i) for i in items[: max(1, limit)]],
            }
        )

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        return None  # no documented REST list for the Foundry catalog

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        """The members of `wanted` that are a Retail Prices `serviceName`; the price list is too
        large to enumerate, so each id gets one filtered query, cached for the run."""
        async with asyncio.timeout(self._timeout_s):
            return {name for name in wanted if await self._has_service(name)}

    async def _get_json(
        self, url: str, *, params: dict[str, str] | None = None
    ) -> dict[str, Any]:
        for attempt in range(AZURE_RATE_LIMIT_RETRIES + 1):
            response = await self._client.get(url, params=params)
            if response.status_code == 429 and attempt < AZURE_RATE_LIMIT_RETRIES:
                await asyncio.sleep(_retry_delay_s(response, attempt))
                continue
            response.raise_for_status()
            return dict(response.json())
        raise AssertionError("unreachable")  # pragma: no cover

    async def _has_service(self, name: str) -> bool:
        if name not in self._known_services:
            # serviceName eq is case-sensitive and the API ignores $top
            odata = f"tolower(serviceName) eq {_odata_literal(name.lower())}"
            body = await self._get_json(PRICES_URL, params={"$filter": odata})
            self._known_services[name] = bool(body.get("Items"))
        return self._known_services[name]
