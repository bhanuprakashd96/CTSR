"""AWS behind `CloudBackend`: Knowledge MCP, Price List Query API, Bedrock model catalog.

Every result is a compact projection of the API payload: the agent's context pays for what
these tools return."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import httpx
from botocore.config import Config
from botocore.exceptions import NoCredentialsError, PartialCredentialsError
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
BULK_BASE_URL = "https://pricing.us-east-1.amazonaws.com"
BULK_INDEX_URL = f"{BULK_BASE_URL}/offers/v1.0/aws/index.json"
PRICING_HOME_URL = "https://aws.amazon.com/pricing/"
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
        client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        price_page_urls: Mapping[str, str] | None = None,
    ) -> None:
        self._docs_search = find_search_tool(docs_tools, SEARCH_TOOL_MARKER)
        self._pricing = pricing
        self._bedrock = bedrock
        self._client = client
        self._timeout_s = timeout_s
        self._price_pages = price_page_urls or {}
        self._codes: list[str] | None = None
        self._bulk_offers: dict[str, dict[str, Any]] | None = None
        self._use_bulk = pricing is None

    async def search_docs(self, query: str) -> str | None:
        tool = self._docs_search
        return None if tool is None else await search_with_tool(tool, query)

    async def _get_bulk_json(self, url_or_path: str) -> dict[str, Any]:
        assert self._client is not None
        url = url_or_path if url_or_path.startswith("http") else f"{BULK_BASE_URL}{url_or_path}"
        response = await self._client.get(url)
        response.raise_for_status()
        return dict(response.json())

    async def _bulk_offer_index(self) -> dict[str, dict[str, Any]]:
        if self._bulk_offers is None:
            payload = await self._get_bulk_json(BULK_INDEX_URL)
            self._bulk_offers = dict(payload.get("offers", {}))
        return self._bulk_offers

    async def _service_codes(self) -> list[str]:
        if self._codes is None:
            self._codes = await self._describe_services()
        return self._codes

    async def _describe_services(self) -> list[str]:
        if not self._use_bulk:
            try:
                codes: list[str] = []
                token = ""
                seen: set[str] = set()
                while True:
                    response = await asyncio.to_thread(
                        self._pricing.describe_services, **({"NextToken": token} if token else {})
                    )
                    codes += [s["ServiceCode"] for s in response["Services"]]
                    token = response.get("NextToken", "")
                    if not token or token in seen:  # a repeated token would page forever
                        return codes
                    seen.add(token)
            except (NoCredentialsError, PartialCredentialsError):
                if self._client is None:
                    raise
                self._use_bulk = True
        if self._client is None:
            raise NoCredentialsError()
        return list(await self._bulk_offer_index())

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        async with asyncio.timeout(self._timeout_s):
            return await self._price_lookup(service, region, query, limit)

    async def _price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        if self._use_bulk:
            return await self._bulk_price_lookup(service, region, query, limit)
        try:
            wanted = _normalised(service)
            code = next((c for c in await self._service_codes() if _normalised(c) == wanted), None)
            if code is None:
                return status_json("NOT_FOUND", f"no price list service named {service!r}")
            if self._use_bulk:
                return await self._bulk_price_lookup(service, region, query, limit)
            arguments: dict[str, Any] = {"ServiceCode": code, "MaxResults": PRICE_PAGE_SIZE}
            if region:
                arguments["Filters"] = [
                    {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region}
                ]
            items: list[dict[str, Any]] = []
            token = ""
            seen: set[str] = set()
            for _ in range(MAX_PRICE_PAGES):
                response = await asyncio.to_thread(
                    self._pricing.get_products,
                    **arguments,
                    **({"NextToken": token} if token else {}),
                )
                items += [json.loads(p) for p in response["PriceList"]]
                token = response.get("NextToken", "")
                if not token or token in seen:  # a repeated token would page forever
                    break
                seen.add(token)
        except (NoCredentialsError, PartialCredentialsError):
            if self._client is None:
                raise
            self._use_bulk = True
            return await self._bulk_price_lookup(service, region, query, limit)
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

    async def _bulk_price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        """Credential-free fallback via AWS's public Price List Bulk JSON endpoints."""
        if self._client is None:
            raise NoCredentialsError()
        offers = await self._bulk_offer_index()
        wanted = _normalised(service)
        code = next((c for c in offers if _normalised(c) == wanted), None)
        if code is None:
            return status_json("NOT_FOUND", f"no price list service named {service!r}")
        offer = offers[code]
        source_url = self._price_pages.get(wanted) or PRICING_HOME_URL
        region_index_url = offer.get("currentRegionIndexUrl")
        if region and region_index_url:
            regions = (await self._get_bulk_json(region_index_url)).get("regions", {})
            reg_entry = regions.get(region)
            if reg_entry is None:
                return json.dumps(
                    {
                        "service": code,
                        "source_url": source_url,
                        "bulk_url": f"{BULK_BASE_URL}{region_index_url}",
                        "region": region,
                        "total_matches": 0,
                        "truncated": False,
                        "products": [],
                    }
                )
            version_path = str(reg_entry["currentVersionUrl"])
        else:
            version_path = str(offer["currentVersionUrl"])
        payload = await self._get_bulk_json(version_path)
        products: Mapping[str, dict[str, Any]] = payload.get("products", {})
        on_demand: Mapping[str, dict[str, Any]] = payload.get("terms", {}).get("OnDemand", {})
        needle = query.lower() if query else None
        matched: list[dict[str, Any]] = []
        for sku, prod in products.items():
            if region and prod.get("attributes", {}).get("regionCode") not in (None, region):
                continue
            raw_item = {"product": prod, "terms": {"OnDemand": on_demand.get(sku, {})}}
            if needle and needle not in json.dumps(raw_item).lower():
                continue
            matched.append(raw_item)
        return json.dumps(
            {
                "service": code,
                "source_url": source_url,
                "bulk_url": f"{BULK_BASE_URL}{version_path}",
                "region": region,
                "total_matches": len(matched),
                "truncated": False,
                "products": [project_product(i) for i in matched[: max(1, limit)]],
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
