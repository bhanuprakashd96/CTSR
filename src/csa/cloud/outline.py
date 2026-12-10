"""Outline first: one structured call fixes the architecture, code checks it against the org
profile before any specialist starts, and the lead's merge checks records against it."""

from __future__ import annotations

import re
from collections.abc import Sequence

from csa.cloud.profiles import cloud_section, profile_for
from csa.cloud.specialists import profile_section
from csa.context import RunContext
from csa.graph.state import DesignState
from csa.schemas.cloud import Cloud
from csa.schemas.decision import DecisionRecord
from csa.schemas.outline import ArchitectureOutline
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import _names_in, _region_allowed

PROMPT = "outline"
CHANGE_MARK = "outline change:"


def outline_defects(outline: ArchitectureOutline, profile: OrgProfile) -> list[str]:
    """Banned services and unapproved regions in the outline."""
    banned = [
        f"{c.name}: {name} is a banned service"
        for c in outline.components
        for name in _names_in(profile.banned_services, c.service)
    ]
    regions = (
        [
            f"region {r} is not approved"
            for r in outline.regions
            if not _region_allowed(r, profile.approved_regions)
        ]
        if profile.approved_regions
        else []
    )
    return [*banned, *regions]


def _user(state: DesignState) -> str:
    reqs = "\n".join(f"- {r.id}: {r.text}" for r in state.get("requirements") or [])
    brief = state.get("brief")
    approach = state.get("approach_record")
    return "\n\n".join(
        [
            f"## Requirement\n{state.get('requirement', '')}",
            f"## Requirement ids\n{reqs or '(none registered)'}",
            f"## Brief\n{brief.model_dump_json(exclude_defaults=True) if brief else '(none)'}",
            f"## Chosen approach\n{approach.chosen if approach else '(none)'}",
        ]
    )


async def draft_outline(
    state: DesignState, ctx: RunContext, cloud: Cloud, profile: OrgProfile, lessons: str = ""
) -> tuple[ArchitectureOutline, list[str]]:
    """The lead's outline, repaired once when code finds a banned service or region; returns
    the outline and whatever defects remain. `lessons` is a prompt section from earlier runs."""
    role = profile_for(cloud).lead_role
    system = "\n\n".join(
        [ctx.prompts.get(PROMPT).text, cloud_section(cloud), profile_section(profile)]
    )
    user = "\n\n".join(p for p in (_user(state), lessons) if p)
    outline = await ctx.runner.run(role, system=system, user=user, schema=ArchitectureOutline)
    defects = outline_defects(outline, profile)
    if defects:
        fix = "\n".join(f"- {d}" for d in defects)
        outline = await ctx.runner.run(
            role,
            system=system,
            user=f"{user}\n\n## Your outline broke these rules; fix them\n{fix}",
            schema=ArchitectureOutline,
        )
        defects = outline_defects(outline, profile)
    return outline, defects


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _same(service: str, chosen: str) -> bool:
    a, b = _norm(service), _norm(chosen)
    return bool(a and b) and (a in b or b in a)


def mismatch_defects(
    records: Sequence[DecisionRecord], outline: ArchitectureOutline | None
) -> list[str]:
    """Records that pick a service other than the outline's for their area without saying why."""
    if outline is None:
        return []
    out = []
    for r in records:
        planned = [c.service for c in outline.components if c.area == r.layer]
        if r.layer is None or r.not_needed or not planned:
            continue
        if any(_same(s, r.chosen) for s in planned) or CHANGE_MARK in r.why.lower():
            continue
        out.append(
            f"{r.id}: chooses {r.chosen!r} for {r.layer.value} but the outline names "
            f"{', '.join(planned)}; follow the outline or start `why` with 'Outline change:' "
            "and the reason"
        )
    return out
