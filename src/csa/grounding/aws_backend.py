"""AWS behind `CloudBackend`: Knowledge MCP, Price List Query API, Bedrock model catalog.

Every result is a compact projection of the API payload: the agent's context pays for what
these tools return."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool

from csa.grounding.backend import PublisherModel, status_json
from csa.schemas.cloud import Cloud

SEARCH_TOOL_MARKER = "search_documentation"
DOCS_RESULT_LIMIT = 5
DOCS_SNIPPET_CHARS = 300
MAX_DOCS_TEXT_CHARS = 2000
PRICE_PAGE_SIZE = 100
MAX_PRICE_PAGES = 5
MAX_PRICE_DIMENSIONS = 3
KEY_PRICE_ATTRIBUTES = (
    "usagetype", "instanceType", "vcpu", "memory", "operatingSystem", "tenancy", "storageClass",
    "volumeType", "databaseEngine", "deploymentOption", "group", "groupDescription",
)  # fmt: skip
BEDROCK_MODELS_URL = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"
QUERY_ARGUMENTS = ("search_phrase", "query")


def _normalised(name: str) -> str:
    """`AWSLambda`, `Amazon EC2` and `lambda` compare equal to `lambda`, `ec2`, `lambda`."""
    return re.sub(r"^(aws|amazon)", "", re.sub(r"[^a-z0-9]", "", name.lower()))


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list) and all(isinstance(b, dict) and "text" in b for b in result):
        return "".join(str(b["text"]) for b in result)
    return json.dumps(result, default=str)


def _find_hits(data: Any) -> list[dict[str, Any]] | None:
    if isinstance(data, list):
        return data if data and all(isinstance(h, dict) for h in data) else None
    if isinstance(data, dict):
        return next((h for v in data.values() if (h := _find_hits(v))), None)
    return None


def compact_docs_hits(text: str) -> str:
    """Title, url and a short snippet for the first hits; plain text is cut to a fixed size."""
    try:
        hits = _find_hits(json.loads(text))
    except ValueError:
        hits = None
    if hits is None:
        return text[:MAX_DOCS_TEXT_CHARS]
    return json.dumps(
        [
            {
                "title": h.get("title"),
                "url": h.get("url"),
                "snippet": str(h.get("context") or h.get("snippet") or "")[:DOCS_SNIPPET_CHARS],
            }
            for h in hits[:DOCS_RESULT_LIMIT]
        ]
    )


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

    def __init__(self, *, docs_tools: Sequence[BaseTool] = (), pricing: Any, bedrock: Any) -> None:
        self._docs_search = next((t for t in docs_tools if SEARCH_TOOL_MARKER in t.name), None)
        self._pricing = pricing
        self._bedrock = bedrock

    async def search_docs(self, query: str) -> str | None:
        tool = self._docs_search
        if tool is None:
            return None
        key = next((k for k in QUERY_ARGUMENTS if k in tool.args), QUERY_ARGUMENTS[0])
        arguments: dict[str, Any] = {key: query}
        if "limit" in tool.args:
            arguments["limit"] = DOCS_RESULT_LIMIT
        return compact_docs_hits(_result_text(await tool.ainvoke(arguments)))

    async def _service_codes(self) -> list[str]:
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
                "source_url": f"https://aws.amazon.com/{wanted}/pricing/",
                "region": region,
                "total_matches": len(items),
                "truncated": bool(token),
                "products": [project_product(i) for i in items[: max(1, limit)]],
            }
        )

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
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

    async def service_names(self) -> set[str] | None:
        return {c.lower() for c in await self._service_codes()}
