"""Cloud Billing Catalog API (v1): public list prices."""

from __future__ import annotations

from typing import Any

import httpx

BASE_URL = "https://cloudbilling.googleapis.com/v1"
PAGE_SIZE = 5000
GLOBAL_REGION = "global"


class GcpPricingClient:
    """Reads the public catalog. The API key travels in a header, so it never appears in a
    URL, a `source_url` or a log line."""

    def __init__(self, api_key: str, client: httpx.AsyncClient) -> None:
        self._headers = {"X-Goog-Api-Key": api_key}
        self._client = client

    async def _pages(self, path: str, field: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        token = ""
        seen: set[str] = set()
        while True:
            response = await self._client.get(
                f"{BASE_URL}{path}",
                headers=self._headers,
                params={**params, "pageSize": PAGE_SIZE, **({"pageToken": token} if token else {})},
            )
            response.raise_for_status()
            body = response.json()
            items.extend(body.get(field, []))
            token = body.get("nextPageToken", "")
            if not token or token in seen:  # a repeated token would page forever
                return items
            seen.add(token)

    async def list_services(self) -> list[dict[str, Any]]:
        services = await self._pages("/services", "services", {})
        return [{**s, "source_url": f"{BASE_URL}/{s['name']}"} for s in services]

    async def find_service(self, display_name: str) -> dict[str, Any] | None:
        """The service whose display name equals `display_name`, ignoring case."""
        wanted = display_name.strip().lower()
        return next(
            (s for s in await self.list_services() if s.get("displayName", "").lower() == wanted),
            None,
        )

    async def list_skus(self, service_id: str, region: str | None = None) -> list[dict[str, Any]]:
        """USD SKUs of a service (`service_id` as in `services/6F81-5844-456A` or the bare id),
        restricted to `region` plus global SKUs when given."""
        bare = service_id.removeprefix("services/")
        skus = await self._pages(f"/services/{bare}/skus", "skus", {"currencyCode": "USD"})
        if region:
            skus = [s for s in skus if {region, GLOBAL_REGION} & set(s.get("serviceRegions", []))]
        source = f"{BASE_URL}/services/{bare}/skus"
        return [{**s, "source_url": source} for s in skus]
