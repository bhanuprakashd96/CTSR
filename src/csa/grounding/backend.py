"""What a cloud supplies to the grounding tools: docs search, prices and a model catalog."""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from typing import Protocol

from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud

RETIRED_MARKERS = ("DEPRECAT", "RETIRE", "LEGACY", "SHUTDOWN")
DEFAULT_PRICE_LIMIT = 20
MAX_CATALOG_MODELS = 100
MAX_PRICE_RESULTS = 50  # ceiling on an agent-supplied price limit: it bounds input tokens


def catalog_key(name: str) -> str:
    """`Amazon S3`, `amazon-s3` and `AmazonS3` compare equal."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_BRAND = re.compile(r"^(?:microsoft|amazon|google|azure|aws|gcp)+")


def service_key(name: str) -> str:
    """One service however it is named: `Azure SQL Database` and `SQL Database`, `Amazon S3`
    and `S3` compare equal."""
    key = catalog_key(name)
    return _BRAND.sub("", key) or key


def model_matches(model_id: str, chosen: str) -> bool:
    """True when `model_id` appears in `chosen` as a complete model identifier."""
    return bool(
        re.search(
            rf"(?<![a-z0-9._:-]){re.escape(model_id.lower())}(?![a-z0-9._:-])",
            chosen.lower(),
        )
    )


def status_json(status: str, reason: str | None = None) -> str:
    return json.dumps({"status": status, "reason": reason})


class PublisherModel(Frozen):
    model_id: str
    publisher: str
    version_id: str | None = None
    launch_stage: str | None = None
    version_state: str | None = None
    modalities: str | None = None
    source_url: str

    @property
    def is_retired_or_deprecated(self) -> bool:
        lifecycle = f"{self.launch_stage or ''} {self.version_state or ''}".upper()
        return any(marker in lifecycle for marker in RETIRED_MARKERS)


class CloudBackend(Protocol):
    """One per cloud. Methods raise on transport failure; `GroundingTools` owns retry and the
    `UNVERIFIED` fallback."""

    cloud: Cloud
    credentialed_hosts: frozenset[str]
    models_fallback_entry: str  # source-map entry fetched when the catalog call fails
    catalog_source_url: str | None  # one page citing every catalog entry; None: per-entry urls

    async def search_docs(self, query: str) -> str | None:
        """None: docs search is unavailable."""

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        """JSON text of the matching public USD prices."""

    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None:
        """None: the cloud has no catalog API."""

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        """Billable service names (compared through `catalog_key`); None when the cloud has no
        such list. A cloud that cannot list every name returns the members of `wanted` it
        confirmed."""
