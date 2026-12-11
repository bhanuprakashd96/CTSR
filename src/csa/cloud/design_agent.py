"""The cloud design stage: a Deep Agent lead with one specialist per coverage group, a
deterministic precheck, one re-ask, and the merge into the run's design."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from collections.abc import Collection, Iterable, Sequence
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from langchain_core.messages import HumanMessage
from langgraph.config import get_store
from langgraph.store.base import BaseStore
from langgraph.types import Command

from csa.cloud.collector import (
    APIS,
    DATA_CLASSES,
    DATA_MODELS,
    DIAGRAMS,
    EDGE_CASES,
    EVENTS,
    FMEA,
    IAM_MATRIX,
    LINKS,
    RESILIENCE_TESTS,
    SLOS,
    STATE_MACHINE,
    TEST_PLAN,
    THREATS,
    CollectResult,
    collect,
    seed_files,
)
from csa.cloud.lessons import product_hints
from csa.cloud.outline import draft_outline, mismatch_defects
from csa.cloud.pack import design_pack, synthesis
from csa.cloud.profiles import library_for_cloud, profile_for, source_map_for, tools_for
from csa.cloud.specialists import (
    SPECIALIST_SKILLS,
    STAGE,
    SpecialistFailureMiddleware,
    agent_middleware,
    design_groups,
    design_sections,
    groups_for,
    role_model,
    role_skills,
    skill_files,
    skill_source,
    specialist_specs,
)
from csa.cloud.synthesis import SynthesisDesigner
from csa.context import RunContext
from csa.deliverables.diagram_agent import generate_design_diagrams
from csa.deliverables.diagram_planner import fallback_diagram_plan
from csa.deliverables.diagram_views import fallback_views_from_plan
from csa.graph.routing import next_stage
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.grounding.checks import DECISION_CRITICAL, evidence_defects, model_surface_defects
from csa.observability import tracing_callbacks
from csa.review.critics import fmea_category_gaps, fmea_uncovered
from csa.review.fact_check import quote_defects
from csa.runtime.attempts import run_identity
from csa.runtime.runner import LangChainAgentRunner, MalformedModelOutput
from csa.runtime.stage_cache import (
    load_design_files_checkpoint,
    payload_hash,
    save_checkpoint,
    write_intermediate,
)
from csa.schemas.cloud import Cloud
from csa.schemas.decision import MIN_REJECTION_WORDS, CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign, ExceptionApproval
from csa.schemas.diagram import is_navigation
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import check_hard_guardrails
from csa.standards.model import StandardsPack

LEAD_SKILLS = (*SPECIALIST_SKILLS, "c4-diagramming", "fmea", "stride-threat-modelling")
COMPLIANCE_GATE = "compliance_gate"
PREVIEW = "preview"
REASK_FILE = "cloud_design_reask.json"  # the defects a pass was re-asked for
MAX_REASKS = 2
REASK = (
    "Your design has these defects. Fix ONLY the affected records and artefacts listed below — "
    "do NOT re-run unaffected specialists or rewrite valid files:\n"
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
    groups = groups_for(areas, design_groups(ctx))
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
    revising: bool = False,
    outline: str | None = None,
) -> Any:
    """The lead Deep Agent over the specialists touching `areas`; `revising` narrows their tools
    (see `specialist_specs`) and `outline` is the fixed architecture every specialist follows.
    It has no checkpointer: each invocation is self-contained and the calling graph node is the
    unit of durability."""
    scope = _areas(areas)
    lead = profile_for(cloud).lead_role
    return create_deep_agent(
        model=role_model(ctx, lead, "reasoning"),
        tools=tools_for(ctx, cloud).as_langchain_tools(lead),
        system_prompt=lead_prompt(
            ctx, cloud, scope, profile=profile, library=library, shared=shared
        ),
        subagents=specialist_specs(
            ctx,
            cloud,
            scope,
            profile=profile,
            library=library,
            shared=shared,
            revising=revising,
            outline=outline,
        ),
        skills=[skill_source(lead)],
        middleware=[*agent_middleware(ctx, lead, "reasoning"), SpecialistFailureMiddleware()],
        checkpointer=False,
    )


def agent_skill_files(
    ctx: RunContext, cloud: Cloud, areas: Sequence[CoverageArea] | None
) -> dict[str, str]:
    """Skill files for the cloud's lead and each specialist that runs over `areas`."""
    lead = profile_for(cloud).lead_role
    skills = {lead: role_skills(ctx, lead, LEAD_SKILLS)}
    groups = groups_for(areas, design_groups(ctx))
    skills |= {g: role_skills(ctx, g, SPECIALIST_SKILLS) for g in groups}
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
    out += [
        f"{rid}: why_rejected for {a.name!r} is too thin; name the requirement, constraint or "
        "cost it fails"
        for a in record.alternatives
        if len(a.why_rejected.split()) < MIN_REJECTION_WORDS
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
        defects += [d for e in r.evidence for d in quote_defects(r.id, e)]
    return list(dict.fromkeys(defects))


def drawn_view_defects(design: CloudDesign, max_views: int) -> list[str]:
    """What the views the package draws from this design's data still lack: a stated
    connection for each drawn component, and a failure mode for each component and
    connection, each naming the record or exact target to write; and the failure
    categories the FMEA leaves open."""
    views, _ = fallback_views_from_plan(fallback_diagram_plan(design, max_views=max_views), design)
    drawn = design.model_copy(update={"views": views})
    orphans = [
        f"{LINKS}: drawn component `{rid}` has no stated connection; add a link saying what it "
        "serves, uses or deploys to"
        for v in views
        for n in v.nodes
        if len(v.nodes) > 1
        and n.record_ids
        and not (n.external or is_navigation(n))
        and n.id not in {x for e in v.edges for x in (e.src, e.dst)}
        for rid in n.record_ids[:1]
    ]
    fmea = [
        f"{FMEA}: add a {kind} failure mode with target `{target}`"
        for _, kind, target in fmea_uncovered(drawn)
    ]
    categories = [f"{FMEA}: {gap}" for gap in fmea_category_gaps(design)]
    return list(dict.fromkeys([*_unknown_records(design), *orphans, *fmea, *categories]))


def _may_reask(done: int, defects: Sequence[str], asked: Collection[str]) -> bool:
    """The first re-ask fixes any defect; one more is spent only on new defects in the
    artefact files (`/fmea.json: ...`), which a re-ask leaves when it restates those files.
    Defects a re-ask already named and left are not asked again."""
    if not defects or done >= MAX_REASKS:
        return False
    return done == 0 or (all(d.startswith("/") for d in defects) and not set(defects) <= set(asked))


def _unknown_records(design: CloudDesign) -> list[str]:
    """Interactions that cite a record the design does not hold, so they draw nothing."""
    live = {r.id for r in design.records if not r.not_needed}
    stated = [
        *((APIS, e.id, e.record_ids) for e in design.api_endpoints),
        *((EVENTS, e.id, e.record_ids) for e in design.event_contracts),
        *((LINKS, f"link {k.src}->{k.dst}", [k.src, k.dst]) for k in design.links),
    ]
    return [
        f"{path}: {name} names unknown record {rid}"
        for path, name, rids in stated
        for rid in rids
        if rid not in live
    ]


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


def _design(
    cloud: Cloud,
    records: list[DecisionRecord],
    found: CollectResult,
    *,
    previous: CloudDesign | None = None,
    files: dict[str, Any] | None = None,
) -> CloudDesign:
    """Assemble the CloudDesign; if a partial re-run omitted an artefact file, keep the prior
    artefacts rather than wiping them to empty lists."""
    keep = previous is not None and files is not None
    has_diagrams = bool(
        files and any(p.startswith(DIAGRAMS) and p.endswith(".json") for p in files)
    )
    has_fmea = bool(files and FMEA in files)
    return CloudDesign(
        cloud=cloud,
        records=records,
        views=found.views if (not keep or has_diagrams) else previous.views,  # type: ignore[union-attr]
        failure_modes=found.failure_modes if (not keep or has_fmea) else previous.failure_modes,  # type: ignore[union-attr]
        not_applicable=found.not_applicable if (not keep or has_fmea) else previous.not_applicable,  # type: ignore[union-attr]
        threats=found.threats if (not keep or THREATS in files) else previous.threats,  # type: ignore[operator, union-attr]
        data_classes=(
            found.data_classes if (not keep or DATA_CLASSES in files) else previous.data_classes  # type: ignore[operator, union-attr]
        ),
        edge_cases=found.edge_cases if (not keep or EDGE_CASES in files) else previous.edge_cases,  # type: ignore[operator, union-attr]
        resilience_tests=(
            found.resilience_tests
            if (not keep or RESILIENCE_TESTS in files)  # type: ignore[operator]
            else previous.resilience_tests  # type: ignore[union-attr]
        ),
        api_endpoints=(
            found.api_endpoints
            if (not keep or APIS in files)  # type: ignore[operator]
            else previous.api_endpoints  # type: ignore[union-attr]
        ),
        event_contracts=(
            found.event_contracts
            if (not keep or EVENTS in files)  # type: ignore[operator]
            else previous.event_contracts  # type: ignore[union-attr]
        ),
        state_transitions=(
            found.state_transitions
            if (not keep or STATE_MACHINE in files)  # type: ignore[operator]
            else previous.state_transitions  # type: ignore[union-attr]
        ),
        data_stores=(
            found.data_stores
            if (not keep or DATA_MODELS in files)  # type: ignore[operator]
            else previous.data_stores  # type: ignore[union-attr]
        ),
        iam_bindings=(
            found.iam_bindings
            if (not keep or IAM_MATRIX in files)  # type: ignore[operator]
            else previous.iam_bindings  # type: ignore[union-attr]
        ),
        links=(
            found.links
            if (not keep or LINKS in files)  # type: ignore[operator]
            else previous.links  # type: ignore[union-attr]
        ),
        slo_targets=(
            found.slo_targets
            if (not keep or SLOS in files)  # type: ignore[operator]
            else previous.slo_targets  # type: ignore[union-attr]
        ),
        verification_cases=(
            found.verification_cases
            if (not keep or TEST_PLAN in files)  # type: ignore[operator]
            else previous.verification_cases  # type: ignore[union-attr]
        ),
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


def _task_message(
    state: DesignState, areas: Sequence[CoverageArea] | None, seeded: bool, reuse: bool = False
) -> str:
    reqs = "\n".join(f"- {r.id}: {r.text}" for r in state.get("requirements") or [])
    brief = state.get("brief")
    if areas is None:
        scope = "all coverage areas"
    elif areas:
        scope = ", ".join(a.value for a in areas)
    else:
        scope = "none: delegate to no specialist; fix the design-wide artefacts yourself"
    parts = [
        f"## Requirement\n{state.get('requirement', '')}",
        f"## Requirement ids\n{reqs or '(none registered)'}",
        f"## Brief\n{brief.model_dump_json(exclude_defaults=True) if brief else '(none)'}",
        f"## Design these areas\n{scope}",
    ]
    objections = _objections_to_address(state)
    if objections:
        parts.append(f"## Review objections to address\n{objections}")
    if seeded:
        parts.append(
            "## Earlier design\nThe earlier records and artefacts are under `/existing/`. "
            "Re-design only the areas above; regenerate every artefact over the full merged set."
            + (
                " Specialists cannot search again: tell them to reuse the evidence on the "
                "earlier records and only re-check or fetch the pages a fix needs."
                if reuse
                else ""
            )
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


class _Deadline:
    """An optional wall-clock limit shared by several awaits."""

    def __init__(self, seconds: float | None) -> None:
        self._clock = asyncio.get_running_loop().time
        self._stop = None if seconds is None else self._clock() + seconds

    async def run(self, work: Any) -> Any:
        """Await `work`; raises TimeoutError once the limit has passed."""
        if self._stop is None:
            return await work
        return await asyncio.wait_for(work, max(self._stop - self._clock(), 0.0))

    def passed(self) -> bool:
        return self._stop is not None and self._clock() >= self._stop


def _routed(
    state: DesignState, update: dict[str, Any], hard: Sequence[tuple[str, str]]
) -> Command[str]:
    """Residual hard-guardrail violations go to the compliance gate, anything else onwards."""
    if hard:
        block = {
            "origin": "design",
            "violations": list(dict.fromkeys(v for _, v in hard)),
            "record_ids": list(dict.fromkeys(rid for rid, _ in hard)),
        }
        return Command(goto=COMPLIANCE_GATE, update={**update, "compliance_block": block})
    return Command(goto=next_stage(STAGE, state), update=update)


def _uncovered(records: Sequence[DecisionRecord], areas: Sequence[CoverageArea] | None) -> str:
    """The areas in scope that no record decides, comma separated."""
    done = {r.layer for r in records}
    return ", ".join(a.value for a in (areas or list(CoverageArea)) if a not in done)


async def _salvaged_files(
    state: DesignState, ctx: RunContext, store: BaseStore, seed: dict[str, str], seconds: float
) -> dict[str, Any]:
    """The files a first design pass saved before its time ran out, as agent files; with no
    saved decision record the stage ends like any stage past its deadline."""
    from csa.graph.build import StageDeadlineExceeded

    ident = run_identity()
    saved = (
        await load_design_files_checkpoint(
            store,
            org_id=state["org_id"],
            thread_id=ident.thread_id,
            run_seq=state.get("run_seq", ident.run_seq),
        )
        if ctx.settings.cache.save_intermediate
        else {}
    )
    if not any(p.startswith("/decisions/") for p in saved):
        raise StageDeadlineExceeded(STAGE, seconds)
    return {p: create_file_data(t) for p, t in {**seed, **saved}.items()}


def _without_diagram_agent(ctx: RunContext) -> RunContext:
    diagramming = ctx.settings.diagramming.model_copy(update={"use_agent": False})
    settings = ctx.settings.model_copy(update={"diagramming": diagramming})
    return dataclasses.replace(ctx, settings=settings)


def _revision_kept(
    state: DesignState, seconds: float, hard: Sequence[tuple[str, str]]
) -> Command[str]:
    """A revision that ran out of time: the earlier design stands, noted for the reviewers,
    and is held to the current hard guardrails like any other design."""
    note = f"{STAGE}: revision passed its {seconds:g} s limit; the earlier design is kept"
    update = {"rerun_areas": None, "start_stage": None, "stage_notes": [note]}
    return _routed(state, update, hard)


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
    revising = previous is not None
    outline = state.get("outline")
    outline_notes: list[str] = []
    if not revising and ctx.settings.design.outline_first:
        try:
            hints = await product_hints(store, state["org_id"], cloud) if synthesis(ctx) else ""
            outline, unfixed = await draft_outline(state, ctx, cloud, profile, hints)
            outline_notes = [f"{STAGE}: outline: {d}" for d in unfixed]
        except MalformedModelOutput:
            outline_notes = [f"{STAGE}: outline: unreadable model output; designed without one"]
    synth = synthesis(ctx)
    agent = (
        SynthesisDesigner(
            ctx,
            cloud,
            areas,
            profile=profile,
            library=library,
            shared=shared,
            pages=await design_pack(ctx, state, outline),
        )
        if synth
        else ctx.design_agent_factory(
            ctx,
            cloud,
            areas,
            profile=profile,
            library=library,
            shared=shared,
            revising=revising,
            outline=outline.markdown() if outline else None,
        )
    )
    skills = {} if synth else agent_skill_files(ctx, cloud, areas)
    seed = {**skills, **(seed_files(previous) if previous else {})}
    ident = run_identity()
    resumed_files = (
        await load_design_files_checkpoint(
            store,
            org_id=state["org_id"],
            thread_id=ident.thread_id,
            run_seq=state.get("run_seq", ident.run_seq),
        )
        if ctx.settings.cache.save_intermediate and previous is None
        else {}
    )
    if resumed_files:
        seed.update(resumed_files)
    reuse = revising and ctx.settings.resilience.revision_tools is not None
    task_text = _task_message(state, areas, revising, reuse)
    if outline:
        task_text += "\n\n" + outline.markdown()
    if resumed_files:
        recovered_decisions = sorted(
            p.removeprefix("/decisions/").removesuffix(".json")
            for p in resumed_files
            if p.startswith("/decisions/")
        )
        if recovered_decisions:
            task_text += (
                "\n\n## Already checkpointed in this run (do NOT re-delegate these): "
                + ", ".join(recovered_decisions)
            )
    task = HumanMessage(task_text)
    known = {r.id for r in state.get("requirements") or []}
    # synthesis writes no view files: the views are drawn from the design's data
    require_diagrams = not synth and not (
        ctx.settings.diagramming.enabled and isinstance(ctx.runner, LangChainAgentRunner)
    )

    drawn = synth and not ctx.settings.diagramming.use_agent
    max_views = ctx.settings.diagramming.max_views

    async def check(found: CollectResult) -> list[str]:
        uncovered = _uncovered(found.records, areas).split(", ") if synth else []
        return (
            found.defects
            + [f"{a}: no decision record and no not_needed record" for a in uncovered if a]
            + mismatch_defects(found.records, outline)
            + (
                drawn_view_defects(_design(cloud, found.records, found), max_views)
                if drawn and found.records
                else []
            )
            + await precheck(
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
        )

    callbacks = tracing_callbacks(ctx.settings)
    invoke_kwargs: dict[str, Any] = {"config": {"callbacks": callbacks}} if callbacks else {}
    resilience = ctx.settings.resilience
    limit = resilience.design_revision_timeout_s if revising else resilience.design_salvage_s
    deadline = _Deadline(limit)
    first = {"messages": [task], "files": {p: create_file_data(t) for p, t in seed.items()}}
    salvaged = False

    def kept() -> Command[str]:
        earlier = previous.records if previous is not None else []
        held = _hard_violations(earlier, library, profile, exceptions)
        return _revision_kept(state, limit or 0.0, held)

    try:
        out = await deadline.run(agent.ainvoke(first, **invoke_kwargs))
    except TimeoutError:
        if limit is None or not deadline.passed():
            raise
        if revising:
            return kept()
        out = {"files": await _salvaged_files(state, ctx, store, seed, limit)}
        salvaged = True
    found = collect(out["files"], cloud=cloud, require_diagrams=require_diagrams)
    defects = await check(found)
    reasks, asked = 0, set[str]()
    while _may_reask(reasks, defects, asked) and not salvaged and not deadline.passed():
        asked |= set(defects)
        name = REASK_FILE if not reasks else REASK_FILE.replace(".json", f"_{reasks + 1}.json")
        write_intermediate(
            ctx.settings, state["project_id"], state.get("run_seq", 0), name, defects
        )
        reask = HumanMessage(REASK + "\n".join(f"- {d}" for d in defects))
        reasks += 1
        try:
            out = await deadline.run(
                agent.ainvoke({"messages": [task, reask], "files": out["files"]}, **invoke_kwargs)
            )
            found = collect(out["files"], cloud=cloud, require_diagrams=require_diagrams)
            defects = await check(found)
        except TimeoutError:
            if not deadline.passed():
                raise
            if revising:
                return kept()
            break
    if defects and revising and not reasks:
        return kept()
    if salvaged:
        missing = _uncovered(found.records, areas)
        defects = [
            f"design stopped at its {limit:g} s limit; kept the finished records"
            + (f"; no decision yet for: {missing}" if missing else ""),
            *defects,
        ]

    merged_records = merge_records(previous, areas, found.records)
    design = _design(
        cloud,
        merged_records,
        found,
        previous=previous if areas is not None else None,
        files=out["files"],
    )
    if ctx.settings.diagramming.enabled and (
        not design.views or (previous is not None and previous.drawio_xml is not None)
    ):
        # a salvaged design has used its time: draw from its data, without the diagram agent
        drawing = _without_diagram_agent(ctx) if salvaged else ctx
        diagram_result = await generate_design_diagrams(drawing, design, state=state)
        design = design.model_copy(
            update={
                "views": diagram_result.views,
                "drawio_xml": diagram_result.drawio_xml,
                "diagram_gaps": list(diagram_result.gaps),
            }
        )
    await save_checkpoint(
        "cloud_design",
        payload_hash(
            {"records": [r.id for r in design.records], "views": [v.id for v in design.views]}
        ),
        design,
        ctx=ctx,
        project_id=state["project_id"],
        org_id=state["org_id"],
        store=store,
    )
    hard = _hard_violations(merged_records, library, profile, exceptions)
    hard_defects = {_hard_defect(*h) for h in hard}
    update: dict[str, Any] = {
        "design": design,
        "outline": outline,
        "rerun_areas": None,
        "start_stage": None,
        "stage_notes": [
            *outline_notes,
            *(f"{STAGE}: {d}" for d in defects if d not in hard_defects),
        ],
    }
    return _routed(state, update, hard)
