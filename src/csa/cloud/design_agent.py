"""The cloud design stage: a Deep Agent lead with one specialist per coverage group, a
deterministic precheck, one re-ask, and the merge into the run's design."""

from __future__ import annotations

import inspect
from collections.abc import Collection, Iterable, Sequence
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from langchain_core.messages import HumanMessage
from langgraph.config import get_store
from langgraph.store.base import BaseStore
from langgraph.types import Command

from csa.cloud.collector import CollectResult, collect, seed_files
from csa.cloud.profiles import library_for_cloud, profile_for, source_map_for, tools_for
from csa.cloud.specialists import (
    SPECIALIST_SKILLS,
    STAGE,
    agent_middleware,
    design_sections,
    groups_for,
    role_model,
    role_skills,
    skill_files,
    skill_source,
    specialist_specs,
)
from csa.context import RunContext
from csa.graph.routing import next_stage
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.grounding.checks import DECISION_CRITICAL, evidence_defects, model_surface_defects
from csa.runtime.attempts import run_identity
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign, ExceptionApproval
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import check_hard_guardrails
from csa.standards.model import StandardsPack

LEAD_SKILLS = (*SPECIALIST_SKILLS, "c4-diagramming", "fmea", "stride-threat-modelling")
COMPLIANCE_GATE = "compliance_gate"
PREVIEW = "preview"
REASK = (
    "Your design has these defects. Send each record defect to the specialist that owns the "
    "record: a community-only or `community_unverified` fact must be checked with verify_claim, "
    "and a value that conflicts with an official source is replaced by the official value. Then "
    "rewrite every artefact over the full merged record set.\n"
)


def _areas(areas: Iterable[CoverageArea | str] | None) -> list[CoverageArea] | None:
    return None if areas is None else [CoverageArea(a) for a in areas]


def lead_prompt(
    ctx: RunContext,
    cloud: Cloud,
    areas: Sequence[CoverageArea] | None,
    *,
    profile: OrgProfile,
    library: Sequence[StandardsPack],
    shared: Sequence[Any],
) -> str:
    groups = groups_for(areas)
    scope = list(CoverageArea) if areas is None else list(areas)
    sections = [
        ctx.prompts.get(profile_for(cloud).lead_role).text,
        "## Specialists to run\n" + "\n".join(f"- {g}" for g in groups),
        *design_sections(ctx, scope, profile=profile, library=library, shared=shared),
    ]
    return "\n\n".join(s for s in sections if s)


def default_design_agent_factory(
    ctx: RunContext,
    cloud: Cloud,
    areas: Iterable[CoverageArea | str] | None,
    *,
    profile: OrgProfile,
    library: Sequence[StandardsPack],
    shared: Sequence[Any] = (),
) -> Any:
    """The lead Deep Agent over the specialists touching `areas`. It has no checkpointer: each
    invocation is self-contained and the calling graph node is the unit of durability."""
    scope = _areas(areas)
    lead = profile_for(cloud).lead_role
    return create_deep_agent(
        model=role_model(ctx, lead, "reasoning"),
        tools=tools_for(ctx, cloud).as_langchain_tools(lead),
        system_prompt=lead_prompt(
            ctx, cloud, scope, profile=profile, library=library, shared=shared
        ),
        subagents=specialist_specs(
            ctx, cloud, scope, profile=profile, library=library, shared=shared
        ),
        skills=[skill_source(lead)],
        middleware=agent_middleware(ctx, lead, "reasoning"),
        checkpointer=False,
    )


def agent_skill_files(
    ctx: RunContext, cloud: Cloud, areas: Sequence[CoverageArea] | None
) -> dict[str, str]:
    """Skill files for the cloud's lead and each specialist that runs over `areas`."""
    lead = profile_for(cloud).lead_role
    skills = {lead: role_skills(ctx, lead, LEAD_SKILLS)}
    skills |= {g: role_skills(ctx, g, SPECIALIST_SKILLS) for g in groups_for(areas)}
    return skill_files(skills)


def _hard_violations(
    records: Sequence[DecisionRecord],
    library: Sequence[StandardsPack],
    profile: OrgProfile,
    exceptions: Sequence[ExceptionApproval],
) -> list[tuple[str, str]]:
    return [
        (r.id, v) for r in records for v in check_hard_guardrails(r, library, profile, exceptions)
    ]


def _hard_defect(record_id: str, violation: str) -> str:
    return f"{record_id}: hard guardrail violated: {violation}"


def _record_defects(record: DecisionRecord, known: Collection[str]) -> list[str]:
    rid = record.id
    out = [
        f"{rid}: {e.kind} claim {e.claim!r} is community_unverified; run verify_claim on it"
        for e in record.evidence
        if e.verification == "community_unverified" and e.kind in DECISION_CRITICAL
    ]
    if record.launch_stage == PREVIEW and PREVIEW not in record.why.lower():
        out.append(f"{rid}: preview-stage pick {record.chosen!r} needs an explicit defence in why")
    if known:
        out += [
            f"{rid}: unknown requirement id {i}" for i in record.requirement_ids if i not in known
        ]
    return out


async def precheck(
    records: Sequence[DecisionRecord],
    ctx: RunContext,
    profile: OrgProfile,
    *,
    cloud: Cloud,
    library: Sequence[StandardsPack],
    exceptions: Sequence[ExceptionApproval] = (),
    requirement_ids: Collection[str] = (),
    store: BaseStore | None = None,
    org_id: str | None = None,
    project_id: str | None = None,
) -> list[str]:
    """Defects of the records before they leave the design stage: hard guardrails, evidence and
    model-surface checks, community-only or unverified critical facts, undefended preview picks
    and unknown requirement ids (checked when `requirement_ids` is given). Store and identity
    default to the current run's."""
    ident = run_identity() if org_id is None or project_id is None else None
    store = get_store() if store is None else store
    org = org_id or (ident.org_id if ident else "")
    project = project_id or (ident.project_id if ident else "")
    source_map = source_map_for(ctx, cloud)
    defects = [_hard_defect(*h) for h in _hard_violations(records, library, profile, exceptions)]
    for r in records:
        defects += await evidence_defects(
            r,
            source_map,
            profile,
            ctx.settings,
            store=store,
            org_id=org,
            project_id=project,
            docs_map=ctx.docs_map,
        )
        defects += model_surface_defects(r, source_map, cloud)
        defects += _record_defects(r, requirement_ids)
    return list(dict.fromkeys(defects))


def merge_records(
    previous: CloudDesign | None,
    areas: Sequence[CoverageArea] | None,
    emitted: Sequence[DecisionRecord],
) -> list[DecisionRecord]:
    """Merge by record id: earlier records outside the re-run areas stay unless re-emitted;
    earlier records of a re-run area that were not re-emitted are dropped."""
    if previous is None or areas is None:
        return list(emitted)
    rerun = set(areas)
    ids = {r.id for r in emitted}
    kept = [r for r in previous.records if r.layer not in rerun and r.id not in ids]
    return [*kept, *emitted]


def _design(cloud: Cloud, records: list[DecisionRecord], found: CollectResult) -> CloudDesign:
    return CloudDesign(
        cloud=cloud,
        records=records,
        views=found.views,
        failure_modes=found.failure_modes,
        not_applicable=found.not_applicable,
        threats=found.threats,
        data_classes=found.data_classes,
        edge_cases=found.edge_cases,
        resilience_tests=found.resilience_tests,
    )


def _objections_to_address(state: DesignState) -> str:
    """The board objections ruled `revise` and the open human objections, one line each."""
    revise = {r.objection_id for r in state.get("rulings") or [] if r.outcome == "revise"}
    board = [o for o in state.get("objections") or [] if o.id in revise and not o.is_human]
    found = {o.id: o for o in [*board, *(state.get("human_objections") or [])]}
    lines = [
        f"- {o.id} ({o.raised_by}{', must' if o.severity == 'must' else ''}) on "
        f"{o.record_id or o.target}: {o.text}"
        for o in found.values()
    ]
    return "\n".join(lines)


def _task_message(state: DesignState, areas: Sequence[CoverageArea] | None, seeded: bool) -> str:
    reqs = "\n".join(f"- {r.id}: {r.text}" for r in state.get("requirements") or [])
    brief = state.get("brief")
    scope = "all coverage areas" if areas is None else ", ".join(a.value for a in areas)
    parts = [
        f"## Requirement\n{state.get('requirement', '')}",
        f"## Requirement ids\n{reqs or '(none registered)'}",
        f"## Brief\n{brief.model_dump_json(indent=1) if brief else '(none)'}",
        f"## Design these areas\n{scope}",
    ]
    objections = _objections_to_address(state)
    if objections:
        parts.append(f"## Review objections to address\n{objections}")
    if seeded:
        parts.append(
            "## Earlier design\nThe earlier records and artefacts are under `/existing/`. "
            "Re-design only the areas above; regenerate every artefact over the full merged set."
        )
    return "\n\n".join(parts)


async def _library(
    ctx: RunContext, store: BaseStore, profile: OrgProfile, org: str, cloud: Cloud
) -> list[StandardsPack]:
    library = ctx.library_for(store, profile, org)
    return library_for_cloud(await library if inspect.isawaitable(library) else library, cloud)


def _start_docs_prewarm(
    ctx: RunContext, cloud: Cloud, areas: Sequence[CoverageArea] | None
) -> None:
    """Warm the seed guides of the areas being designed in the background."""
    docs_map = ctx.docs_map
    cfg = ctx.source_maps[cloud].docs_map if docs_map is not None and ctx.source_maps else None
    if docs_map is not None and cfg is not None:
        docs_map.start_prewarm(cfg.site, areas or list(CoverageArea))


async def cloud_design_node(state: DesignState, *, ctx: RunContext) -> Command[str]:
    """Run the design agent over `rerun_areas` (all areas when unset), precheck, re-ask once with
    the defects, merge by record id and route: residual hard-guardrail violations go to the
    compliance gate, everything else continues with its residual defects as stage notes."""
    cloud = design_cloud(state)
    profile = effective_profile(state)
    store = get_store()
    library = await _library(ctx, store, profile, state["org_id"], cloud)
    areas = _areas(state.get("rerun_areas"))
    _start_docs_prewarm(ctx, cloud, areas)
    previous = state.get("design")
    exceptions = state.get("exceptions") or []
    found = ctx.shared_decisions_for(state, ctx)
    shared = await found if inspect.isawaitable(found) else found
    agent = ctx.design_agent_factory(
        ctx, cloud, areas, profile=profile, library=library, shared=shared
    )
    seed = {**agent_skill_files(ctx, cloud, areas), **(seed_files(previous) if previous else {})}
    task = HumanMessage(_task_message(state, areas, previous is not None))
    known = {r.id for r in state.get("requirements") or []}

    async def check(found: CollectResult) -> list[str]:
        return found.defects + await precheck(
            found.records,
            ctx,
            profile,
            cloud=cloud,
            library=library,
            exceptions=exceptions,
            requirement_ids=known,
            store=store,
            org_id=state["org_id"],
            project_id=state["project_id"],
        )

    out = await agent.ainvoke(
        {"messages": [task], "files": {p: create_file_data(t) for p, t in seed.items()}}
    )
    found = collect(out["files"])
    defects = await check(found)
    if defects:
        reask = HumanMessage(REASK + "\n".join(f"- {d}" for d in defects))
        out = await agent.ainvoke({"messages": [task, reask], "files": out["files"]})
        found = collect(out["files"])
        defects = await check(found)

    design = _design(cloud, merge_records(previous, areas, found.records), found)
    hard = _hard_violations(found.records, library, profile, exceptions)
    hard_defects = {_hard_defect(*h) for h in hard}
    update: dict[str, Any] = {
        "design": design,
        "rerun_areas": None,
        "start_stage": None,
        "stage_notes": [f"{STAGE}: {d}" for d in defects if d not in hard_defects],
    }
    if hard:
        update["compliance_block"] = {
            "origin": "design",
            "violations": list(dict.fromkeys(v for _, v in hard)),
            "record_ids": list(dict.fromkeys(rid for rid, _ in hard)),
        }
        return Command(goto=COMPLIANCE_GATE, update=update)
    return Command(goto=next_stage(STAGE, state), update=update)
