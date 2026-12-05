"""GCP behind `CloudBackend`: Developer Knowledge MCP, Cloud Billing Catalog, Vertex catalog."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence

import httpx
from langchain_core.tools import BaseTool

from csa.grounding.backend import PublisherModel, status_json
from csa.grounding.gcp_models import GcpModelCatalog, TokenProvider, adc_token_provider
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.mcp_tools import SEARCH_TOOL
from csa.schemas.cloud import Cloud

PUBLISHER = "google"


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
    ) -> None:
        self._docs_search = next((t for t in docs_tools if t.name == SEARCH_TOOL), None)
        self._pricing = GcpPricingClient(api_key, client)
        self._catalog = GcpModelCatalog(client, token_provider)

    async def search_docs(self, query: str) -> str | None:
        if self._docs_search is None:
            return None
        result = await self._docs_search.ainvoke({"query": query})
        return result if isinstance(result, str) else json.dumps(result, default=str)

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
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
                "skus": skus[: max(1, limit)],
            }
        )

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        models = await self._catalog.list_publisher_models(PUBLISHER)
        if model:
            models = [m for m in models if model.lower() in m.model_id.lower()]
        return models

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        services = await self._pricing.list_services()
        return {str(s.get("displayName", "")).lower() for s in services}
