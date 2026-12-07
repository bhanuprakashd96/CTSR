"""GCP behind `CloudBackend`: Developer Knowledge MCP, Cloud Billing Catalog, Vertex catalog."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import httpx
from langchain_core.tools import BaseTool

from csa.grounding.backend import PublisherModel, status_json
from csa.grounding.docs_search import _result_text, compact_docs_hits
from csa.grounding.fetch import html_to_text
from csa.grounding.gcp_models import GcpModelCatalog, TokenProvider, adc_token_provider
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.mcp_tools import SEARCH_TOOL
from csa.schemas.cloud import Cloud

PUBLISHER = "google"
_SKU_FIELDS = ("skuId", "description", "category", "serviceRegions", "pricingInfo", "source_url")
GCP_PRICING_HOME = "https://cloud.google.com/pricing"
MAX_PRICING_EXCERPTS = 20
_GCP_SERVICE_SLUGS: dict[str, str] = {
    "compute engine": "compute",
    "compute": "compute",
    "cloud run": "run",
    "run": "run",
    "cloud storage": "storage",
    "storage": "storage",
    "bigquery": "bigquery",
    "cloud sql": "sql",
    "sql": "sql",
    "kubernetes engine": "kubernetes-engine",
    "google kubernetes engine": "kubernetes-engine",
    "gke": "kubernetes-engine",
    "cloud functions": "functions",
    "cloud run functions": "functions",
    "vertex ai": "vertex-ai",
    "pubsub": "pubsub",
    "cloud pub/sub": "pubsub",
    "pub/sub": "pubsub",
    "memorystore": "memorystore",
    "cloud spanner": "spanner",
    "spanner": "spanner",
    "cloud bigtable": "bigtable",
    "bigtable": "bigtable",
    "firestore": "firestore",
    "cloud cdn": "cdn",
    "cloud armor": "armor",
    "cloud load balancing": "load-balancing",
    "secret manager": "secret-manager",
    "cloud kms": "kms",
    "cloud logging": "logging",
    "cloud monitoring": "monitoring",
    "dataflow": "dataflow",
    "dataproc": "dataproc",
    "cloud composer": "composer",
    "workflows": "workflows",
    "apigee": "apigee",
}


def _compact_sku(sku: dict[str, Any]) -> dict[str, Any]:
    return {field: sku[field] for field in _SKU_FIELDS if field in sku}


def _extract_price_excerpts(
    text: str, region: str | None, query: str | None
) -> tuple[list[str], bool]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    excerpts: list[str] = []
    seen: set[str] = set()
    prev_end = -1
    for i, line in enumerate(lines):
        if "$" not in line or not any(ch.isdigit() for ch in line):
            continue
        start = max(prev_end + 1, i - 2)
        chunk = [ln for ln in lines[start:i] if "$" not in ln]
        chunk.append(line)
        prev_end = i
        if i + 1 < len(lines) and "$" not in lines[i + 1] and len(lines[i + 1]) <= 80:
            chunk.append(lines[i + 1])
            prev_end = i + 1
        joined = " | ".join(chunk)[:300]
        if joined not in seen:
            seen.add(joined)
            excerpts.append(joined)
    if not excerpts:
        return [], False
    terms = [t.lower() for t in (query or "").split() if len(t) >= 2]
    if region:
        terms.append(region.lower())
    if terms:
        matched = [e for e in excerpts if any(t in e.lower() for t in terms)]
        if matched:
            return matched, True
    return excerpts, not bool(query)


class GcpBackend:
    cloud: Cloud = "gcp"
    credentialed_hosts: frozenset[str] = frozenset(
        {"cloudbilling.googleapis.com", "aiplatform.googleapis.com"}
    )
    models_fallback_entry: str = "vertex_model_versions"
    catalog_source_url: str | None = None

    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient,
        *,
        docs_tools: Sequence[BaseTool] = (),
        token_provider: TokenProvider = adc_token_provider,
        timeout_s: float = 30.0,
        price_page_urls: Mapping[str, str] | None = None,
    ) -> None:
        self._api_key = api_key
        self._client = client
        self._docs_search = next((t for t in docs_tools if t.name == SEARCH_TOOL), None)
        self._pricing = GcpPricingClient(api_key, client)
        self._catalog = GcpModelCatalog(client, token_provider)
        self._timeout_s = timeout_s
        self._price_pages = price_page_urls or {}

    async def search_docs(self, query: str) -> str | None:
        if self._docs_search is None:
            return None
        async with asyncio.timeout(self._timeout_s):
            result = await self._docs_search.ainvoke({"query": query})
        return compact_docs_hits(_result_text(result))

    def _pricing_urls(self, service: str) -> list[str]:
        norm = service.strip().lower()
        compact = norm.replace("cloud ", "").replace(" ", "")
        candidates: list[str] = []
        if explicit := (self._price_pages.get(compact) or self._price_pages.get(norm)):
            candidates.append(explicit)
        if slug := _GCP_SERVICE_SLUGS.get(norm):
            candidates.append(f"https://cloud.google.com/{slug}/pricing")
        auto = norm.removeprefix("google ").removeprefix("cloud ").replace(" ", "-")
        if auto:
            candidates.append(f"https://cloud.google.com/{auto}/pricing")
        candidates.append(GCP_PRICING_HOME)
        return list(dict.fromkeys(candidates))

    async def _public_price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        """Credential-free fallback reading official public cloud.google.com pricing pages."""
        async with asyncio.timeout(self._timeout_s):
            for url in self._pricing_urls(service):
                response = await self._client.get(url, follow_redirects=True)
                if response.status_code != 200:
                    continue
                excerpts, query_matched = _extract_price_excerpts(
                    html_to_text(response.text), region, query
                )
                return json.dumps(
                    {
                        "service": service,
                        "source_url": str(response.url),
                        "region": region,
                        "mode": "public_pricing_page",
                        "query_matched": query_matched,
                        "total_matches": len(excerpts),
                        "excerpts": excerpts[: max(1, min(limit, MAX_PRICING_EXCERPTS))],
                    }
                )
        return status_json("NOT_FOUND", f"no public pricing page found for {service!r}")

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        if not self._api_key:
            return await self._public_price_lookup(service, region, query, limit)
        async with asyncio.timeout(self._timeout_s):
            found = await self._pricing.find_service(service)
            if found is None:
                return status_json("NOT_FOUND", f"no billing service named {service!r}")
            skus = await self._pricing.list_skus(found["name"], region)
        if query:
            skus = [s for s in skus if query.lower() in s.get("description", "").lower()]
        return json.dumps(
            {
                "service": found["displayName"],
                "source_url": found["source_url"],
                "region": region,
                "total_matches": len(skus),
                "skus": [_compact_sku(s) for s in skus[: max(1, limit)]],
            }
        )

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        async with asyncio.timeout(self._timeout_s):
            models = await self._catalog.list_publisher_models(PUBLISHER)
        if model:
            models = [m for m in models if model.lower() in m.model_id.lower()]
        return models

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        if not self._api_key:
            return None
        async with asyncio.timeout(self._timeout_s):
            services = await self._pricing.list_services()
        return {str(s.get("displayName", "")).lower() for s in services}
