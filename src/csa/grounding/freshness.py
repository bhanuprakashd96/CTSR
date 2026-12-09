"""Evidence freshness: age limits per kind and re-validation of a reopened design."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable
from datetime import datetime

from csa.cloud.profiles import profile_for
from csa.config import Settings
from csa.grounding.backend import model_matches
from csa.grounding.fetch import FetchedPage
from csa.grounding.tools import GroundingTools, judge_claim
from csa.hooks.evidence import UNVERIFIED, Clock, utcnow
from csa.hooks.policy import host_allowed
from csa.schemas.decision import CoverageArea, DecisionRecord, Evidence
from csa.schemas.design import CloudDesign

DEFAULT_AGE_KEY = "docs"
AGE_KEY_BY_KIND = {"price": "price", "model": "model", "oss": "oss", "standard": "standard"}
UNAGED_KINDS = frozenset({"document"})
PAGE_READS = 8  # pages re-read at once, so one design does not flood a docs host
RETIREMENT = re.compile(r"deprecat|retire|sunset|end of life|discontinu|shut ?down", re.IGNORECASE)
NAME_TOKEN = re.compile(r"[a-z0-9]+")
PARENTHETICAL = re.compile(r"\([^)]*\)")
CONTEXT_CHARS = 200


def is_stale(
    evidence: Evidence,
    settings: Settings,
    now: Clock = utcnow,
    *,
    guide_changed_at: Callable[[str], datetime | None] | None = None,
) -> bool:
    """True when the evidence is older than `grounding.max_evidence_age_days` for its kind
    (price/model/oss/standard have their own limit, every other kind uses docs), or when its
    docs guide's table of contents changed after it was retrieved. `UNVERIFIED` markers and
    imported documents never go stale: there is nothing to re-read."""
    if evidence.source_url == UNVERIFIED or evidence.kind in UNAGED_KINDS:
        return False
    limit = settings.grounding.max_evidence_age_days[
        AGE_KEY_BY_KIND.get(evidence.kind, DEFAULT_AGE_KEY)
    ]
    if (now() - evidence.retrieved_at).days > limit:
        return True
    changed = guide_changed_at(str(evidence.source_url)) if guide_changed_at else None
    return changed is not None and changed > evidence.retrieved_at


def _name_pattern(chosen: str) -> re.Pattern[str] | None:
    """The whole chosen name as a phrase (case-insensitive, any separators between its tokens,
    bounded so 'Run' does not match 'running'); None when the name has no tokens."""
    tokens = NAME_TOKEN.findall(PARENTHETICAL.sub(" ", chosen).lower())
    if not tokens:
        return None
    phrase = r"[\W_]+".join(re.escape(t) for t in tokens)
    return re.compile(rf"(?<![a-z0-9]){phrase}(?![a-z0-9])", re.IGNORECASE)


def _retirement_flags(record: DecisionRecord, page: FetchedPage) -> list[str]:
    """One flag when the page speaks of deprecation or retirement within a few hundred
    characters of the chosen service's full name."""
    name = _name_pattern(record.chosen)
    if name is None:
        return []
    for match in RETIREMENT.finditer(page.text):
        window = page.text[max(0, match.start() - CONTEXT_CHARS) : match.end() + CONTEXT_CHARS]
        if name.search(window):
            word = match.group(0).lower()
            return [f"{record.id}: {page.url} mentions '{word}' near {record.chosen!r}"]
    return []


async def _refresh(
    record: DecisionRecord,
    tools: GroundingTools,
    settings: Settings,
    now: Clock,
    gate: asyncio.Semaphore,
) -> tuple[DecisionRecord, list[str]]:
    flags: list[str] = []
    refreshed: list[Evidence] = []
    for evidence in record.evidence:
        if not is_stale(evidence, settings, now, guide_changed_at=tools.docs_guide_changed_at):
            refreshed.append(evidence)
            continue
        url = str(evidence.source_url)
        if host_allowed(url, tools.credentialed_hosts):
            flags.append(f"{record.id}: {url} is a credentialed API; re-query it with the tools")
            refreshed.append(evidence)
            continue
        async with gate:
            page = await tools.refetch(url)
        if page is None:
            flags.append(f"{record.id}: could not re-validate {url}")
            refreshed.append(evidence)
            continue
        flags += _retirement_flags(record, page)
        # Decided on the verdict alone: stored hashes cover extracted text or tool JSON, never
        # the raw body, so they cannot tell whether the page changed.
        verdict = judge_claim(evidence.claim, page.text, settings.grounding.verify_subject_match)
        if verdict == "conflicts":
            flags.append(f"{record.id}: {url} now conflicts with {evidence.claim!r}")
            refreshed.append(evidence)
            continue
        sha = hashlib.sha256(page.text.encode()).hexdigest()
        refreshed.append(
            evidence.model_copy(update={"retrieved_at": page.retrieved_at, "sha256": sha})
        )
    return record.model_copy(update={"evidence": refreshed}), flags


async def revalidate(
    design: CloudDesign, tools: GroundingTools, settings: Settings, *, clock: Clock = utcnow
) -> tuple[CloudDesign, list[str]]:
    """Re-read every stale evidence page, restamp it, and flag records whose chosen service or
    model is deprecated or retired (page text near its name; the cloud's model catalog lifecycle for
    models). Returns the refreshed design and the flags for the review to raise."""
    gate = asyncio.Semaphore(PAGE_READS)
    results = await asyncio.gather(
        *(_refresh(record, tools, settings, clock, gate) for record in design.records)
    )
    records = [refreshed for refreshed, _ in results]
    flags = [flag for _, found in results for flag in found]
    models = [r for r in records if r.layer == CoverageArea.models and not r.not_needed]
    if models and profile_for(design.cloud).has_model_catalog_api:
        catalog = await tools.catalog_models()
        for record in models:
            if catalog is None:
                flags.append(f"{record.id}: model lifecycle could not be read from the catalog")
                continue
            chosen = record.chosen.lower()
            flags += [
                f"{record.id}: model {m.model_id} is {m.launch_stage or m.version_state}"
                for m in catalog
                if model_matches(m.model_id, chosen) and m.is_retired_or_deprecated
            ]
    return design.model_copy(update={"records": records}), flags
