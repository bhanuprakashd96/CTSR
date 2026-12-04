"""Evidence construction, source tiers and the vendor registry."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml

from csa.grounding.source_map import SourceMap
from csa.hooks.evidence import UNVERIFIED, Clock, canonical_url, utcnow
from csa.hooks.policy import host_allowed
from csa.schemas.decision import Evidence, EvidenceKind

Tier = Literal["official", "vendor", "community"]
VendorRegistry = Mapping[str, Sequence[str]]

__all__ = [
    "UNVERIFIED",
    "Tier",
    "VendorRegistry",
    "all_vendor_hosts",
    "canonical_url",
    "classify_tier",
    "is_official",
    "load_vendors",
    "make_evidence",
    "unverified",
    "vendor_hosts",
]


def load_vendors(path: str | Path) -> dict[str, list[str]]:
    """The curated vendor registry: vendor name -> its official domains."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {name: [h.lower() for h in hosts] for name, hosts in (raw.get("vendors") or {}).items()}


def vendor_hosts(vendor: str, registry: VendorRegistry) -> frozenset[str]:
    """Domains of one vendor; an unknown vendor has none."""
    return frozenset(registry.get(vendor, ()))


def all_vendor_hosts(registry: VendorRegistry) -> frozenset[str]:
    """Every registered vendor domain: the third-party half of the fetch allow-list that
    `hooks.stack.middleware_for(..., vendor_hosts=...)` takes."""
    return frozenset(h for hosts in registry.values() for h in hosts)


def is_official(url: str, source_map: SourceMap) -> bool:
    return host_allowed(url, source_map.official_hosts())


def classify_tier(url: str, source_map: SourceMap, vendors: VendorRegistry) -> Tier:
    if is_official(url, source_map):
        return "official"
    return "vendor" if host_allowed(url, all_vendor_hosts(vendors)) else "community"


def make_evidence(
    claim: str,
    url: str,
    kind: EvidenceKind,
    content: str,
    surface: str | None = None,
    *,
    strip_params: Sequence[str],
    tier: Tier = "official",
    clock: Clock = utcnow,
) -> Evidence:
    """Evidence for a claim read from `url`: the URL is canonicalised and the content hashed.
    Community evidence is built directly, since it also needs author and publish date."""
    return Evidence(
        claim=claim,
        source_url=canonical_url(url, strip_params),
        retrieved_at=clock(),
        kind=kind,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
        surface=surface,
        tier=tier,
    )


def unverified(claim: str, kind: EvidenceKind, *, retrieved_at: datetime | None = None) -> Evidence:
    """The literal `UNVERIFIED` marker for a fact no source could confirm."""
    return Evidence(
        claim=claim,
        source_url=UNVERIFIED,
        retrieved_at=retrieved_at or utcnow(),
        kind=kind,
        verification="community_unverified",
    )
