"""Deterministic evidence checks shared by the stages (11, 12) and the critics (14)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import cast

from langgraph.store.base import BaseStore

from csa.cloud.profiles import profile_for
from csa.config import Settings
from csa.grounding.source_map import SourceMap
from csa.hooks.evidence import cited_ok
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea, DecisionRecord, Evidence, EvidenceKind
from csa.schemas.profile import OrgProfile

DECISION_CRITICAL: frozenset[EvidenceKind] = frozenset(
    {"docs", "price", "quota", "sla", "launch_stage", "region", "model"}
)
SURFACES = ("vertex_ai", "gemini_api")


def _community_only_kinds(evidence: list[Evidence]) -> list[EvidenceKind]:
    kinds = sorted({e.kind for e in evidence if e.kind in DECISION_CRITICAL})
    return [k for k in kinds if all(e.tier == "community" for e in evidence if e.kind == k)]


def _lacks_native_alternative(record: DecisionRecord, source_map: SourceMap) -> bool:
    markers = [m.lower() for m in source_map.native_markers]
    return bool(markers) and not any(
        any(m in alt.name.lower() for m in markers) for alt in record.alternatives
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
) -> list[str]:
    """Why a decision record's evidence is not good enough; empty when it is. A `not_needed`
    record is exempt. Community evidence always carries author and date (the schema enforces
    it), so only its age is checked."""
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
            defects.append(f"{rid}: citation not in the evidence ledger: {e.source_url}")
    return defects


def model_surface_defects(record: DecisionRecord, source_map: SourceMap) -> list[str]:
    """A models record cites the provider's model page for its chosen surface; a Google model
    (family listed in the source map) cites both the Vertex AI and the Gemini API / AI Studio
    pages, an `UNVERIFIED` marker for a surface standing in when a page cannot be found."""
    if record.layer != CoverageArea.models or record.not_needed:
        return []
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
