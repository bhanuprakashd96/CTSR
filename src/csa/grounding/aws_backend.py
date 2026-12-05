"""AWS behind `CloudBackend`: Knowledge MCP, Price List Query API, Bedrock model catalog.

Every result is a compact projection of the API payload: the agent's context pays for what
these tools return."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from botocore.config import Config
from langchain_core.tools import BaseTool

from csa.grounding.backend import PublisherModel, status_json
from csa.grounding.docs_search import find_search_tool, search_with_tool
from csa.grounding.source_map import SourceMap
from csa.schemas.cloud import Cloud

SEARCH_TOOL_MARKER = "search_documentation"
PRICE_PAGE_SIZE = 100
MAX_PRICE_PAGES = 5
MAX_PRICE_DIMENSIONS = 3
KEY_PRICE_ATTRIBUTES = (
    "usagetype", "instanceType", "vcpu", "memory", "operatingSystem", "tenancy", "storageClass",
    "volumeType", "databaseEngine", "deploymentOption", "group", "groupDescription",
)  # fmt: skip
BEDROCK_MODELS_URL = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"
DEFAULT_TOOL_TIMEOUT_S = 30.0
CLIENT_TIMEOUT_SHARE = 0.5  # one boto3 call must end well inside the whole-tool timeout
PRICING_SUFFIX = "_pricing"


def client_config(tool_timeout_s: float) -> Config:
    """No botocore retries: `with_fallback` is the only retry layer."""
    seconds = tool_timeout_s * CLIENT_TIMEOUT_SHARE
    return Config(
        retries={"total_max_attempts": 1, "mode": "standard"},
        connect_timeout=seconds,
        read_timeout=seconds,
    )


def price_pages(source_map: SourceMap) -> dict[str, str]:
    """Official pricing pages the source map names outright, by service key (`bedrock`). Pages
    that need a guessed `{product}` slug are left out."""
    entries = (e for group in source_map.areas.values() for e in group)
    return {
        e.name.removesuffix(PRICING_SUFFIX): e.url_pattern
        for e in entries
        if e.name.endswith(PRICING_SUFFIX) and "{" not in e.url_pattern
    }


def _normalised(name: str) -> str:
    """`AWSLambda`, `Amazon EC2` and `lambda` compare equal to `lambda`, `ec2`, `lambda`."""
    return re.sub(r"^(aws|amazon)", "", re.sub(r"[^a-z0-9]", "", name.lower()))


def project_product(item: dict[str, Any]) -> dict[str, Any]:
    """sku, family, key attributes, on-demand unit prices (USD) and effective date."""
    product = item.get("product", {})
    attributes = product.get("attributes", {})
    offers = list(item.get("terms", {}).get("OnDemand", {}).values())
    offer = offers[0] if offers else {}
    prices = [
        {"unit": d.get("unit"), "usd": d["pricePerUnit"]["USD"]}
        for d in offer.get("priceDimensions", {}).values()
        if "USD" in d.get("pricePerUnit", {})
    ]
    return {
        "sku": product.get("sku"),
        "product_family": product.get("productFamily"),
        "attributes": {k: attributes[k] for k in KEY_PRICE_ATTRIBUTES if k in attributes},
        "prices": prices[:MAX_PRICE_DIMENSIONS],
        "effective_date": str(offer.get("effectiveDate", ""))[:10] or None,
    }


class AwsBackend:
    cloud: Cloud = "aws"
    credentialed_hosts: frozenset[str] = frozenset()  # boto3 signs its own requests
    models_fallback_entry: str = "bedrock_models"
    catalog_source_url: str | None = BEDROCK_MODELS_URL

    def __init__(
        self,
        *,
        docs_tools: Sequence[BaseTool] = (),
        pricing: Any,
        bedrock: Any,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        price_page_urls: Mapping[str, str] | None = None,
    ) -> None:
        self._docs_search = find_search_tool(docs_tools, SEARCH_TOOL_MARKER)
        self._pricing = pricing
        self._bedrock = bedrock
        self._timeout_s = timeout_s
        self._price_pages = price_page_urls or {}
        self._codes: list[str] | None = None

    async def search_docs(self, query: str) -> str | None:
        tool = self._docs_search
        return None if tool is None else await search_with_tool(tool, query)

    async def _service_codes(self) -> list[str]:
        if self._codes is None:
            self._codes = await self._describe_services()
        return self._codes

    async def _describe_services(self) -> list[str]:
        codes: list[str] = []
        token = ""
        while True:
            response = await asyncio.to_thread(
                self._pricing.describe_services, **({"NextToken": token} if token else {})
            )
            codes += [s["ServiceCode"] for s in response["Services"]]
            token = response.get("NextToken", "")
            if not token:
                return codes

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        async with asyncio.timeout(self._timeout_s):
            return await self._price_lookup(service, region, query, limit)

    async def _price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        wanted = _normalised(service)
        code = next((c for c in await self._service_codes() if _normalised(c) == wanted), None)
        if code is None:
            return status_json("NOT_FOUND", f"no price list service named {service!r}")
        arguments: dict[str, Any] = {"ServiceCode": code, "MaxResults": PRICE_PAGE_SIZE}
        if region:
            arguments["Filters"] = [{"Type": "TERM_MATCH", "Field": "regionCode", "Value": region}]
        items: list[dict[str, Any]] = []
        token = ""
        for _ in range(MAX_PRICE_PAGES):
            response = await asyncio.to_thread(
                self._pricing.get_products, **arguments, **({"NextToken": token} if token else {})
            )
            items += [json.loads(p) for p in response["PriceList"]]
            token = response.get("NextToken", "")
            if not token:
                break
        if query:
            items = [i for i in items if query.lower() in json.dumps(i).lower()]
        if query and token and not items:
            return json.dumps(
                {
                    "status": "INCOMPLETE",
                    "reason": (
                        f"no match in the first {MAX_PRICE_PAGES * PRICE_PAGE_SIZE} products and "
                        "the list was truncated; narrow with region or a more specific service"
                    ),
                    "total_matches": 0,
                }
            )
        return json.dumps(
            {
                "service": code,
                **({"source_url": page} if (page := self._price_pages.get(wanted)) else {}),
                "region": region,
                "total_matches": len(items),
                "truncated": bool(token),
                "products": [project_product(i) for i in items[: max(1, limit)]],
            }
        )

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        async with asyncio.timeout(self._timeout_s):
            response = await asyncio.to_thread(self._bedrock.list_foundation_models)
        models = [
            PublisherModel(
                model_id=m["modelId"],
                publisher=m.get("providerName", ""),
                launch_stage=m.get("modelLifecycle", {}).get("status"),
                modalities=(
                    f"in:{','.join(m.get('inputModalities', []))} "
                    f"out:{','.join(m.get('outputModalities', []))}"
                ),
                source_url=BEDROCK_MODELS_URL,
            )
            for m in response["modelSummaries"]
        ]
        return [m for m in models if model.lower() in m.model_id.lower()] if model else models

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        """Price List service codes, each also without its `AWS`/`Amazon` prefix, so `AmazonS3`
        confirms `Amazon S3`, `S3` and `AmazonS3`."""
        async with asyncio.timeout(self._timeout_s):
            codes = await self._service_codes()
        return {c.lower() for c in codes} | {_normalised(c) for c in codes}
