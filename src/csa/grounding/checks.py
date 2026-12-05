"""Deterministic evidence checks shared by the stages (11, 12) and the critics (14)."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import cast
from urllib.parse import urlsplit

from langgraph.store.base import BaseStore

from csa.cloud.profiles import profile_for
from csa.config import Settings
from csa.grounding.source_map import SourceMap
from csa.hooks.evidence import cited_ok
from csa.schemas.cloud import Cloud
from csa.schemas.decision import (
    UNVERIFIED,
    CoverageArea,
    DecisionRecord,
    Evidence,
    EvidenceKind,
)
from csa.schemas.profile import OrgProfile
from sitemapper.docsmap import DocsMap

DECISION_CRITICAL: frozenset[EvidenceKind] = frozenset(
    {"docs", "price", "quota", "sla", "launch_stage", "region", "model"}
)
SURFACES = ("vertex_ai", "gemini_api")


def _community_only_kinds(evidence: list[Evidence]) -> list[EvidenceKind]:
    kinds = sorted({e.kind for e in evidence if e.kind in DECISION_CRITICAL})
    return [k for k in kinds if all(e.tier == "community" for e in evidence if e.kind == k)]


def _lacks_native_alternative(record: DecisionRecord, source_map: SourceMap) -> bool:
    """Markers match whole tokens, so `s3` is not found inside `s3cmd` nor `backup` in a vendor's
    product name."""
    markers = [m.strip().lower() for m in source_map.native_markers]
    pattern = re.compile(
        "|".join(rf"(?<![a-z0-9]){re.escape(m)}(?![a-z0-9])" for m in markers if m)
    )
    return bool(markers) and not any(
        pattern.search(alt.name.lower()) for alt in record.alternatives
    )


async def evidence_defects(
    record: DecisionRecord,
    source_map: SourceMap,
    profile: OrgProfile,
    settings: Settings,
    *,
    store: BaseStore,
    org_id: str,
    project_id: str,
    today: date | None = None,
    docs_map: DocsMap | None = None,
) -> list[str]:
    """Why a decision record's evidence is not good enough; empty when it is. A `not_needed`
    record is exempt. Community evidence always carries author and date (the schema enforces
    it), so only its age is checked. An unledgered citation gets the closest loaded page of the
    `docs_map` as a hint; the map is only read, never fetched, and never raises a defect."""
    if record.not_needed:
        return []
    defects: list[str] = []
    rid = record.id
    if not record.evidence:
        return [f"{rid}: no evidence"]
    present = {e.kind for e in record.evidence}
    missing = sorted(source_map.required_kinds(record, profile) - present)
    defects += [f"{rid}: missing {kind} evidence" for kind in missing]
    defects += [
        f"{rid}: {kind} rests only on community sources; confirm it on an official page"
        for kind in _community_only_kinds(record.evidence)
    ]
    limit = settings.grounding.community.max_age_days
    today = today or datetime.now(UTC).date()
    defects += [
        f"{rid}: community source {e.source_url} is older than {limit} days"
        for e in record.evidence
        if e.tier == "community" and e.published_at and (today - e.published_at).days > limit
    ]
    defects += [
        f"{rid}: claim {e.claim!r} conflicts with an official source; use the official value"
        for e in record.evidence
        if e.verification == "conflicts_official"
    ]
    if record.provider in ("third_party", "oss") and _lacks_native_alternative(record, source_map):
        cloud = profile_for(cast(Cloud, source_map.cloud)).display_name
        defects.append(f"{rid}: third-party pick {record.chosen!r} lacks the {cloud} alternative")
    for e in record.evidence:
        if not await cited_ok(e, store, org_id, project_id):
            defects.append(
                f"{rid}: citation not in the evidence ledger: {e.source_url}"
                + _closest_page_hint(str(e.source_url), source_map, docs_map)
            )
    return defects


def _closest_page_hint(url: str, source_map: SourceMap, docs_map: DocsMap | None) -> str:
    cfg = source_map.docs_map
    if docs_map is None or cfg is None:
        return ""
    nearest = docs_map.nearest(urlsplit(url).path, site=cfg.site)
    return f"; closest official page: {nearest}" if nearest else ""


def _on_page(url: str, page: str) -> bool:
    cited, wanted = urlsplit(url), urlsplit(page)
    return cited.hostname == wanted.hostname and cited.path.startswith(wanted.path)


def _cites_model_page(record: DecisionRecord, source_map: SourceMap, entry_name: str) -> bool:
    """A model evidence URL on the host and path prefix of the source-map entry's page; an
    `UNVERIFIED` marker stands in when the page cannot be found."""
    entry = next(e for e in source_map.entries_for(CoverageArea.models) if e.name == entry_name)
    return any(
        e.source_url == UNVERIFIED or _on_page(str(e.source_url), entry.url_pattern)
        for e in record.evidence
        if e.kind == "model"
    )


def _provider_model_defects(
    record: DecisionRecord, source_map: SourceMap, cloud: Cloud
) -> list[str]:
    profile = profile_for(cloud)
    defects: list[str] = []
    if record.model_surface not in profile.model_surfaces:
        defects.append(
            f"{record.id}: model surface {record.model_surface} is not an "
            f"{profile.display_name} model surface ({', '.join(profile.model_surfaces)})"
        )
    entry = profile.model_page_entry or ""
    if not _cites_model_page(record, source_map, entry):
        defects.append(
            f"{record.id}: models record must cite the {profile.display_name} model page ({entry})"
        )
    return defects


def model_surface_defects(record: DecisionRecord, source_map: SourceMap, cloud: Cloud) -> list[str]:
    """A models record cites the cloud's model page. GCP: the page of the chosen surface, and for
    a Google model (family listed in the source map) both the Vertex AI and the Gemini API / AI
    Studio pages, an `UNVERIFIED` marker for a surface standing in when a page cannot be found.
    Other clouds: the source map's model page entry, on a surface the cloud offers."""
    if record.layer != CoverageArea.models or record.not_needed:
        return []
    if profile_for(cloud).model_page_entry:
        return _provider_model_defects(record, source_map, cloud)
    cited = {e.surface for e in record.evidence if e.kind == "model" and e.surface}
    defects: list[str] = []
    if record.model_surface and record.model_surface not in cited:
        defects.append(
            f"{record.id}: no model evidence from the chosen surface {record.model_surface}"
        )
    chosen = record.chosen.lower()
    if any(family in chosen for family in source_map.google_model_families):
        defects += [
            f"{record.id}: Google model needs {surface} model-page evidence"
            for surface in SURFACES
            if surface not in cited
        ]
    return defects
