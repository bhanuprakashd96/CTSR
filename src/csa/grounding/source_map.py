"""Per-cloud official source maps: which pages, tools and queries ground each coverage area."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import model_validator

from csa.schemas.base import Frozen
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea, DecisionRecord, EvidenceKind
from csa.schemas.profile import OrgProfile

Tool = Literal["docs_mcp", "fetch", "pricing_api", "model_catalog", "oss"]
QUOTA_GROUPS = ("non_functional_targets", "resilience")
SLA_AREAS = frozenset(
    {
        CoverageArea.availability_slo,
        CoverageArea.multizone_failover,
        CoverageArea.disaster_recovery,
    }
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")


class SourceEntry(Frozen):
    name: str
    url_pattern: str
    holds: str
    tool: Tool
    when: list[str]
    queries: list[str]
    evidence_kind: EvidenceKind
    max_age_days: int
    surface: str | None = None

    def resolved(self, **values: str) -> Self:
        """Copy with `{placeholder}` values substituted in the URL and queries; unknown
        placeholders are left as they are."""

        def fill(text: str) -> str:
            return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)

        return self.model_copy(
            update={
                "url_pattern": fill(self.url_pattern),
                "queries": [fill(q) for q in self.queries],
            }
        )


class SourceMap(Frozen):
    cloud: str
    map_version: str
    roots: list[str]
    entry_points: dict[str, str]
    areas: dict[CoverageArea, list[SourceEntry]] = {}
    link_samples: dict[str, str] = {}
    google_model_families: list[str] = []
    native_markers: list[str] = []

    @model_validator(mode="after")
    def _entry_points_are_on_roots(self) -> Self:
        roots = self.official_hosts()
        off = [n for n, u in self.entry_points.items() if (urlsplit(u).hostname or "") not in roots]
        if off:
            raise ValueError(f"entry points off the official roots: {off}")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Self:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(
            {
                **{k: v for k, v in raw.items() if k not in ("version", "x-entries")},
                "map_version": str(raw["version"]),
            }
        )

    def version(self) -> str:
        return self.map_version

    def official_hosts(self) -> frozenset[str]:
        return frozenset(r.lower() for r in self.roots)

    def entries_for(
        self, area: CoverageArea | str, product: str | None = None
    ) -> list[SourceEntry]:
        """The area's sources; with `product`, `{product}` is substituted."""
        entries = self.areas.get(CoverageArea(area), [])
        return [e.resolved(product=product) for e in entries] if product else list(entries)

    def required_kinds(self, record: DecisionRecord, profile: OrgProfile) -> set[EvidenceKind]:
        """Evidence kinds a decision record must carry. A `not_needed` record asserts nothing
        about a service, so it requires none."""
        if record.not_needed:
            return set()
        kinds: set[EvidenceKind] = {"docs", "launch_stage"}
        if record.catalog_ids:
            kinds.add("price")
        if record.layer is not None:
            if any(record.layer in COVERAGE_GROUPS[g] for g in QUOTA_GROUPS):
                kinds.add("quota")
            if record.layer in SLA_AREAS:
                kinds.add("sla")
            if record.layer == CoverageArea.models:
                kinds.add("model")
        if profile.approved_regions:
            kinds.add("region")
        return kinds

    def link_targets(self) -> list[str]:
        """Every URL the link checker must resolve: roots, entry points and each entry pattern
        filled in with `link_samples`."""
        urls = {f"https://{r}/" for r in self.roots} | set(self.entry_points.values())
        for entries in self.areas.values():
            urls.update(e.resolved(**self.link_samples).url_pattern for e in entries)
        return sorted(urls)


def load_source_maps(sources_dir: str | Path) -> dict[str, SourceMap]:
    """Every `<cloud>.yaml` in the directory, keyed by cloud."""
    maps = [SourceMap.load(p) for p in sorted(Path(sources_dir).glob("*.yaml"))]
    return {m.cloud: m for m in maps}
