"""Per-cloud official source maps: which pages, tools and queries ground each coverage area."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import model_validator

from csa.schemas.base import Frozen
from csa.schemas.decision import (
    COVERAGE_GROUPS,
    PRACTICE_AREAS,
    CoverageArea,
    DecisionRecord,
    EvidenceKind,
)
from csa.schemas.profile import OrgProfile
from sitemapper.models import Guide, Scope
from sitemapper.sites import guide_tokens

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


class DocsMapSeed(Frozen):
    root: str
    name: str
    aliases: str = ""
    areas: list[CoverageArea] = []


class DocsMapConfig(Frozen):
    """Where a cloud's lazy docs map starts: the site, its scope and the guides loaded first."""

    crawl: bool = False
    render: bool = False
    site: str
    root: str
    mode: Literal["root_path", "domain"]
    locale: str | None = None
    exclude: list[str] = []
    seeds: list[DocsMapSeed] = []

    def scope(self) -> Scope:
        return Scope(
            root=self.root, mode=self.mode, exclude=tuple(self.exclude), locale=self.locale
        )

    def guides(self) -> list[Guide]:
        return [
            Guide(
                site=self.site,
                root=s.root,
                name=s.name,
                tokens=guide_tokens(
                    s.root, name=s.name, aliases=s.aliases, areas=[a.value for a in s.areas]
                ),
                seeded=True,
                areas=tuple(a.value for a in s.areas),
            )
            for s in self.seeds
        ]


def required_kinds_for(
    layer: CoverageArea | None, *, billed: bool, profile: OrgProfile
) -> set[EvidenceKind]:
    """Evidence kinds a decision record of `layer` must carry: docs and launch stage always,
    price for a billed pick, quota, SLA or model evidence where the area needs it, and region
    evidence when the organisation approves regions."""
    kinds: set[EvidenceKind] = {"docs", "launch_stage"}
    if billed and layer not in PRACTICE_AREAS:  # a practice's services are priced on their own
        kinds.add("price")
    if layer is not None:
        if any(layer in COVERAGE_GROUPS[g] for g in QUOTA_GROUPS):
            kinds.add("quota")
        if layer in SLA_AREAS:
            kinds.add("sla")
        if layer == CoverageArea.models:
            kinds.add("model")
    if profile.approved_regions:
        kinds.add("region")
    return kinds


class SourceMap(Frozen):
    cloud: str
    map_version: str
    roots: list[str]
    entry_points: dict[str, str]
    areas: dict[CoverageArea, list[SourceEntry]] = {}
    link_samples: dict[str, str] = {}
    google_model_families: list[str] = []
    native_markers: list[str] = []
    docs_map: DocsMapConfig | None = None

    @model_validator(mode="after")
    def _docs_map_is_official_and_covers_every_area(self) -> Self:
        cfg = self.docs_map
        if cfg is None:
            return self
        hosts = self.official_hosts()
        urls = [cfg.root, *(s.root for s in cfg.seeds)]
        off = [u for u in urls if (urlsplit(u).hostname or "") not in hosts]
        if cfg.site.lower() not in hosts or off:
            raise ValueError(f"docs_map hosts off the official roots: {[cfg.site, *off]}")
        seeded = {a for s in cfg.seeds for a in s.areas}
        unknown = sorted(seeded - set(self.areas))
        if unknown:
            raise ValueError(f"docs_map seed areas not in areas: {unknown}")
        unseeded = sorted(a.value for a in self.areas if a not in seeded)
        if unseeded:
            raise ValueError(f"docs_map has no seed for areas: {unseeded}")
        return self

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
        return required_kinds_for(record.layer, billed=bool(record.catalog_ids), profile=profile)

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
