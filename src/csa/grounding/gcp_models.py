"""Vertex AI publisher model catalog (`publishers.models.list`)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import google.auth
import google.auth.transport.requests
import httpx

from csa.grounding.backend import PublisherModel

BASE_URL = "https://aiplatform.googleapis.com/v1beta1"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
PAGE_SIZE = 100

TokenProvider = Callable[[], Awaitable[str]]
__all__ = ["GcpModelCatalog", "PublisherModel", "TokenProvider", "adc_token_provider"]


async def adc_token_provider() -> str:
    """Access token from Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS`)."""

    def refresh() -> str:
        credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
        credentials.refresh(google.auth.transport.requests.Request())  # type: ignore[no-untyped-call]
        return str(credentials.token)

    return await asyncio.to_thread(refresh)


class GcpModelCatalog:
    def __init__(self, client: httpx.AsyncClient, token_provider: TokenProvider) -> None:
        self._client = client
        self._token_provider = token_provider

    async def list_publisher_models(self, publisher: str) -> list[PublisherModel]:
        """Every model (all versions) a publisher lists, with the lifecycle fields the API
        returns (`launchStage`, `versionState`)."""
        headers = {"Authorization": f"Bearer {await self._token_provider()}"}
        models: list[PublisherModel] = []
        token = ""
        seen: set[str] = set()
        while True:
            response = await self._client.get(
                f"{BASE_URL}/publishers/{publisher}/models",
                headers=headers,
                params={
                    "listAllVersions": "true",
                    "pageSize": PAGE_SIZE,
                    **({"pageToken": token} if token else {}),
                },
            )
            response.raise_for_status()
            body = response.json()
            for item in body.get("publisherModels", []):
                name = str(item["name"])
                models.append(
                    PublisherModel(
                        model_id=name.rsplit("/", 1)[-1],
                        publisher=publisher,
                        version_id=item.get("versionId"),
                        launch_stage=item.get("launchStage"),
                        version_state=item.get("versionState"),
                        source_url=f"{BASE_URL}/{name}",
                    )
                )
            token = body.get("nextPageToken", "")
            if not token or token in seen:  # a repeated token would page forever
                return models
            seen.add(token)
