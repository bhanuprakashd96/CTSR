"""Deterministic process critics of the review board. Each is `async (state, ctx) ->
list[Objection]` and returns `[]` when it does not apply."""

from __future__ import annotations

import hashlib
import inspect
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any, Literal

from langgraph.config import get_store

from csa.cloud.profiles import library_for_cloud, profile_for, source_map_for
from csa.config import load_thresholds
from csa.context import RunContext
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.grounding.backend import catalog_key, model_matches, service_key
from csa.grounding.checks import evidence_defects, model_surface_defects
from csa.program.model import Interface, Program, SharedDecision
from csa.requirements.registry import RequirementRegistry
from csa.requirements.trace import TraceIndex
from csa.review.fact_check import fact_check_critic
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea, DecisionRecord, Evidence
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramView, is_navigation
from csa.schemas.failure import FailureCategory
from csa.schemas.manifest import Objection
from csa.stages.cost_review import expected_monthly_usd
from csa.standards.conformance import ControlAssessment, validate_assessment
from csa.standards.guardrails import check_hard_guardrails
from csa.standards.model import StandardsPack

OVERVIEW = "overview"
Critic = Callable[[DesignState, RunContext], Awaitable[list[Objection]]]
Severity = Literal["must", "should"]
CATALOG_SKIPPED_NOTE = (
    "catalog check skipped: Azure has no model catalog API; "
    "models are checked against the Foundry pages"
)


def make_objection(
    raised_by: str,
    text: str,
    *,
    record_id: str | None = None,
    target: str | None = None,
    severity: Severity = "should",
    evidence: Sequence[Evidence] = (),
) -> Objection:
    """An objection whose id is stable for the same raiser, subject and text, so the same concern
    raised again in a later round keeps its id."""
    digest = hashlib.sha256(f"{record_id}|{target}|{text}".encode()).hexdigest()[:12]
    return Objection(
        id=f"{raised_by}:{digest}",
        raised_by=raised_by,
        record_id=record_id,
        target=target,
        text=text,
        evidence=list(evidence),
        severity=severity,
    )


def _active(design: CloudDesign) -> list[DecisionRecord]:
    return [r for r in design.records if not r.not_needed]


async def library_of(ctx: RunContext, state: DesignState) -> list[StandardsPack]:
    loaded = ctx.library_for(get_store(), effective_profile(state), state["org_id"])
    packs = list(await loaded if inspect.isawaitable(loaded) else loaded)
    return library_for_cloud(packs, design_cloud(state))


def coverage_defects(design: CloudDesign) -> list[tuple[str, str]]:
    """`(area, defect)` for each coverage area with no decision or `not_needed` record, or with a
    `not_needed` record lacking a reason and a flip condition."""
    by_layer = design.records_by_layer()
    out: list[tuple[str, str]] = []
    for area in CoverageArea:
        records = by_layer.get(area, [])
        if not records:
            out.append((area.value, f"{area.value}: no decision record and no not_needed record"))
        elif all(r.not_needed for r in records) and not any(
            r.why.strip() and r.flips_when.strip() for r in records
        ):
            out.append(
                (area.value, f"{area.value}: not_needed record needs a reason and a flip condition")
            )
    return out


async def coverage_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Every coverage area has a decision or a `not_needed` record with a reason and a flip
    condition."""
    return [
        make_objection("coverage_critic", text, target=area, severity="must")
        for area, text in coverage_defects(state["design"])
    ]


def _missing_kind(record: DecisionRecord, defect: str) -> bool:
    return defect.startswith(f"{record.id}: missing ") and defect.endswith(" evidence")


async def grounding_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Evidence defects (community-only facts, stale community sources, official conflicts,
    unledgered citations); missing evidence kinds are the research-completeness critic's."""
    store, profile = get_store(), effective_profile(state)
    out: list[Objection] = []
    for r in state["design"].records:
        defects = await evidence_defects(
            r, source_map_for(ctx, design_cloud(state)), profile, ctx.settings,
            store=store, org_id=state["org_id"], project_id=state["project_id"],
            docs_map=ctx.docs_map,
        )  # fmt: skip
        out += [
            make_objection("grounding_critic", d, record_id=r.id, severity="must")
            for d in defects
            if not _missing_kind(r, d)
        ]
    return out


async def research_completeness_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Each record carries the evidence kinds the source map requires, and a models record cites
    the model pages of its surfaces."""
    source_map = source_map_for(ctx, design_cloud(state))
    profile = effective_profile(state)
    out: list[Objection] = []
    for r in state["design"].records:
        present = {e.kind for e in r.evidence}
        missing = sorted(source_map.required_kinds(r, profile) - present)
        defects = [f"{r.id}: missing {k} evidence" for k in missing]
        defects += model_surface_defects(r, source_map, design_cloud(state))
        out += [
            make_objection("research_completeness_critic", d, record_id=r.id, severity="must")
            for d in defects
        ]
    return out


def _catalog_defects(
    records: Iterable[DecisionRecord], services: set[str] | None, cloud: Cloud
) -> list[str]:
    profile = profile_for(cloud)
    catalog = f"{profile.display_name} {profile.price_catalog}"
    known = {catalog_key(s) for s in services} if services is not None else set()
    out: list[str] = []
    for r in records:
        for cid in r.catalog_ids:
            if services is None:
                out.append(f"{r.id}: the {catalog} could not be read to confirm {cid!r}")
            elif catalog_key(cid) not in known:
                out.append(f"{r.id}: catalog id {cid!r} is not in the {catalog}")
    return out


def model_defects(
    records: Iterable[DecisionRecord], catalog: Sequence[Any] | None, cloud: Cloud
) -> list[str]:
    """Lifecycle defects of every chosen model; catalog membership only for the cloud's own. A
    cloud without a model catalog API has nothing to check against."""
    if not profile_for(cloud).has_model_catalog_api:
        return []
    out: list[str] = []
    for r in records:
        if catalog is None:
            out.append(f"{r.id}: model lifecycle could not be read from the catalog")
            continue
        chosen = r.chosen.lower()
        hits = [m for m in catalog if model_matches(m.model_id, chosen)]
        out += [
            f"{r.id}: model {m.model_id} is {m.launch_stage or m.version_state}"
            for m in hits
            if m.is_retired_or_deprecated
        ]
        if not hits and r.provider == cloud:
            out.append(
                f"{r.id}: model {r.chosen!r} is not in the {profile_for(cloud).model_catalog}"
            )
    return out


async def catalog_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Every `catalog_ids` entry exists in the cloud's live price list, and every chosen model is
    in its model catalog and neither retired nor deprecated. Without catalog tools it does not
    apply."""
    cloud = design_cloud(state)
    tools = ctx.tools.get(cloud) if ctx.tools else None
    if tools is None or not hasattr(tools, "catalog_models"):
        return []
    records = _active(state["design"])
    billed = [r for r in records if r.catalog_ids]
    models = [r for r in records if r.layer == CoverageArea.models]
    ids = list(dict.fromkeys(cid for r in billed for cid in r.catalog_ids))
    defects = _catalog_defects(billed, await tools.service_names(ids) if billed else set(), cloud)
    has_catalog = profile_for(cloud).has_model_catalog_api
    defects += model_defects(
        models, await tools.catalog_models() if models and has_catalog else [], cloud
    )
    return [make_objection("catalog_critic", d, record_id=d.split(":", 1)[0]) for d in defects]


async def catalog_notes(state: DesignState, ctx: RunContext) -> list[str]:
    """A stage note when the design has models but its cloud has no model catalog to check them."""
    cloud = design_cloud(state)
    has_models = any(r.layer == CoverageArea.models for r in _active(state["design"]))
    if profile_for(cloud).has_model_catalog_api or not has_models:
        return []
    return [CATALOG_SKIPPED_NOTE]


async def profile_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """The profile's bans and the library's checked `must` controls, as `must` objections whose
    text starts with the rule an `ExceptionApproval` names; approved rules are not raised."""
    library, profile = await library_of(ctx, state), effective_profile(state)
    exceptions = state.get("exceptions") or []
    return [
        make_objection("profile_critic", v, record_id=r.id, severity="must")
        for r in state["design"].records
        for v in check_hard_guardrails(r, library, profile, exceptions)
    ]


def _reachable(views: Sequence[DiagramView], start: str) -> set[str]:
    by_id = {v.id: v for v in views}
    seen, todo = {start}, [start]
    while todo:
        for n in by_id[todo.pop()].nodes:
            if n.expands_to in by_id and n.expands_to not in seen:
                seen.add(n.expands_to)
                todo.append(n.expands_to)
    return seen


# A box with no stated connection is a gap to report, not a structural error.
ORPHAN = "orphan node (no connection)"


def _view_defects(view: DiagramView, view_ids: set[str], record_ids: set[str]) -> list[str]:
    nodes = {n.id for n in view.nodes}
    counts = Counter(n.id for n in view.nodes)
    out = [
        f"{view.id}/{nid}: node id used {c} times in one view" for nid, c in counts.items() if c > 1
    ]
    out += [
        f"{view.id}/{n.id}: node maps to no decision record"
        for n in view.nodes
        if not n.external and not set(n.record_ids) & record_ids
    ]
    out += [
        f"{view.id}/{n.id}: expands_to names unknown view {n.expands_to!r}"
        for n in view.nodes
        if n.expands_to and n.expands_to not in view_ids
    ]
    out += [
        f"{view.id}/{e.src}->{e.dst}: edge names unknown node"
        for e in view.edges
        if e.src not in nodes or e.dst not in nodes
    ]
    linked = {x for e in view.edges for x in (e.src, e.dst)}
    if len(view.nodes) > 1:
        out += [
            f"{view.id}/{n.id}: {ORPHAN}"
            for n in view.nodes
            if n.id not in linked and not is_navigation(n)
        ]
    return out


def _identity_defects(views: Sequence[DiagramView]) -> list[str]:
    """Views must have distinct ids, and a node id must mean the same records in every view."""
    out = [
        f"{vid}: view id used {c} times" for vid, c in Counter(v.id for v in views).items() if c > 1
    ]
    meaning: dict[str, frozenset[str]] = {}
    for v in views:
        for n in v.nodes:
            if n.external:
                continue
            records = frozenset(n.record_ids)
            if meaning.setdefault(n.id, records) != records:
                out.append(f"{v.id}/{n.id}: node id names different records in another view")
    return out


def diagram_defects(design: CloudDesign) -> list[str]:
    """One overview plus detail views; every live record in a view; every node maps to a record
    (external actors excepted); `expands_to` valid; every view reachable; no orphan nodes."""
    views = design.views
    overviews = [v for v in views if v.kind == OVERVIEW]
    out: list[str] = []
    if len(overviews) != 1:
        out.append(f"diagram: exactly one overview view is required (found {len(overviews)})")
    drawn = {rid for v in views for n in v.nodes for rid in n.record_ids}
    out += [
        f"{r.id}: record appears in no diagram view" for r in _active(design) if r.id not in drawn
    ]
    view_ids, record_ids = {v.id for v in views}, {r.id for r in design.records}
    out += _identity_defects(views)
    for v in views:
        out += _view_defects(v, view_ids, record_ids)
    if len(overviews) == 1:
        reachable = _reachable(views, overviews[0].id)
        out += [f"{v.id}: view is not reachable from the overview" for v in views
                if v.id not in reachable]  # fmt: skip
    return out


async def diagram_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """The diagram defects of the design (see `diagram_defects`) as objections."""
    return [
        make_objection(
            "diagram_critic",
            d,
            target=d.split(":", 1)[0],
            severity="should" if d.endswith(ORPHAN) else "must",
        )
        for d in diagram_defects(state["design"])
    ]


CONNECTION_GAP = "connection has no failure mode"


def _connection_names(src: str, dst: str, records: dict[str, list[str]]) -> set[str]:
    """Names an FMEA may give a connection: its node ids, or any pair of the records at its
    ends (so one entry covers the connection in every view that draws it)."""
    ends = [records.get(src) or [src], records.get(dst) or [dst]]
    return {f"{src}->{dst}", *(f"{a}->{b}" for a in ends[0] for b in ends[1])}


def fmea_uncovered(design: CloudDesign) -> list[tuple[str, str, str]]:
    """Each drawn component and connection no failure mode targets, as (where it is drawn,
    target kind, a target an FMEA entry can name to cover it in every view)."""
    component_targets = {f.target for f in design.failure_modes if f.target_kind == "component"}
    connection_targets = {f.target for f in design.failure_modes if f.target_kind == "connection"}
    out: list[tuple[str, str, str]] = []
    components = {
        n.id: n for v in design.views for n in v.nodes if not (n.external or is_navigation(n))
    }
    for n in components.values():
        if not {n.id, n.label, *n.record_ids} & component_targets:
            out.append((n.id, "component", (n.record_ids or [n.id])[0]))
    records = {n.id: n.record_ids for v in design.views for n in v.nodes}
    reported: set[frozenset[str]] = set()
    for v in design.views:
        for e in v.edges:
            names = _connection_names(e.src, e.dst, records)
            if {e.label, *names} & connection_targets or frozenset(names) in reported:
                continue
            reported.add(frozenset(names))
            ends = [(records.get(end) or [end])[0] for end in (e.src, e.dst)]
            out.append((f"{e.src}->{e.dst}", "connection", "->".join(ends)))
    return out


def _fmea_gaps(design: CloudDesign) -> list[str]:
    out = [
        f"{where}: {CONNECTION_GAP if kind == 'connection' else 'component has no failure mode'}"
        for where, kind, _ in fmea_uncovered(design)
    ]
    return out + [f"fmea: {gap}" for gap in fmea_category_gaps(design)]


def fmea_category_gaps(design: CloudDesign) -> list[str]:
    """Each failure category the FMEA neither covers nor marks not applicable."""
    covered = {f.category for f in design.failure_modes} | {
        n.category for n in design.not_applicable
    }
    return [
        f"category {c.value} is neither covered nor marked not applicable"
        for c in FailureCategory
        if c not in covered
    ]


def fmea_defects(design: CloudDesign) -> list[str]:
    """The FMEA covers every node and connection and every failure category (or marks it not
    applicable), and each entry names detection, mitigation, recovery and test."""
    out = _fmea_gaps(design)
    for f in design.failure_modes:
        out += [
            f"{f.id}: failure mode needs {name}"
            for name in ("detection", "mitigation", "recovery", "test")
            if not getattr(f, name).strip()
        ]
    return out


async def failure_mode_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """The FMEA defects of the design (see `fmea_defects`) as objections."""
    return [
        make_objection(
            "failure_mode_critic",
            d,
            target=d.split(":", 1)[0],
            severity="must",
        )
        for d in fmea_defects(state["design"])
    ]


async def traceability_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Every record, component and failure mode links to a live requirement. Requirement status
    is the registry's, so an element left serving only withdrawn requirements is flagged for
    removal with the withdrawal that orphaned it."""
    design = state["design"]
    records = {r.id for r in design.records}
    known = {r.id: r for r in state.get("requirements") or []}
    registry = RequirementRegistry(state["org_id"])
    known |= {r.id: r for r in await registry.list(get_store(), project_id=state["project_id"])}
    index = TraceIndex(design, known.values())
    out = []
    for o in index.orphans():
        withdrawn = [rid for rid in _served(index, o) if rid in known and not known[rid].is_live]
        text = f"{o}: serves no live requirement"
        if withdrawn:
            text += f" (withdrawn: {', '.join(withdrawn)}); flagged for removal"
        out.append(
            make_objection(
                "traceability_critic",
                text,
                record_id=o if o in records else None,
                target=None if o in records else o,
                severity="must",
            )
        )
    return out


def _served(index: TraceIndex, element_id: str) -> list[str]:
    try:
        return index.why(element_id)
    except KeyError:
        return []


def conformance_defects(
    design: CloudDesign,
    library: Sequence[StandardsPack],
    assessments: Sequence[ControlAssessment],
    exceptions: Sequence[Any] = (),
) -> list[tuple[str, str, Severity]]:
    """`(control id, text, severity)` for every control of every pack owned by an active
    stakeholder that is unassessed or incompletely assessed, and for every `must` control assessed
    as a gap without an approved exception (its rule is the control id). Packs whose owners are
    all out of scope have no assessor, so they are not required."""
    from csa.review.stakeholders import active_stakeholders  # stakeholders imports this module

    active, _ = active_stakeholders(design, None)
    approved = {e.rule for e in exceptions}
    assessed = {(a.pack_id, a.control_id): a for a in assessments}
    out: list[tuple[str, str, Severity]] = []
    for pack in (p for p in library if any(s.owns(p) for s in active)):
        for c in pack.controls:
            a = assessed.get((pack.id, c.id))
            if a is None:
                out.append((c.id, f"{pack.id}/{c.id}: control not assessed", "should"))
                continue
            out += [(c.id, d, "should") for d in validate_assessment(a)]
            if a.status == "gap" and c.severity == "must" and c.id not in approved:
                text = f"{c.id}: must control assessed as a gap ({pack.name} {pack.version})"
                out.append((c.id, text, "must"))
    return out


async def standards_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Every standards control in scope is assessed and the assessment is complete; a `must`
    control assessed as a gap is a `must` objection that an `ExceptionApproval` clears."""
    defects = conformance_defects(
        state["design"],
        await library_of(ctx, state),
        state.get("assessments") or [],
        state.get("exceptions") or [],
    )
    return [
        make_objection("standards_critic", text, target=control_id, severity=severity)
        for control_id, text, severity in defects
    ]


def _over(limit: Any, value: float) -> bool:
    return limit is not None and value > float(limit)


def design_services(design: CloudDesign) -> set[str]:
    """The services the design runs: each billed catalog service, and the vendor of each
    third-party or open-source choice. A record that only configures them (environments,
    tagging, policy) adds none."""
    active = _active(design)
    billed = {service_key(cid) for r in active for cid in r.catalog_ids}
    external = {
        service_key(r.vendor or r.chosen)
        for r in active
        if not r.catalog_ids and r.provider in ("third_party", "oss")
    }
    return billed | external


def right_sizing_defects(
    design: CloudDesign,
    complexity: str | None,
    limits: dict[str, Any] | None,
    expected_monthly: float | None,
) -> list[str]:
    """Service count and expected monthly cost against the limits of the design's complexity
    class; none when no limits apply."""
    if not limits:
        return []
    out: list[str] = []
    services = len(design_services(design))
    if _over(limits.get("max_services"), services):
        out.append(
            f"design: {services} services exceed {limits['max_services']} for a {complexity} design"
        )
    if expected_monthly is not None and _over(limits.get("max_monthly_usd"), expected_monthly):
        out.append(
            f"cost: expected ${expected_monthly:,.2f}/month exceeds "
            f"${float(limits['max_monthly_usd']):,.2f} for a {complexity} design"
        )
    return out


async def right_sizing_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Service count and expected monthly cost against `thresholds.right_sizing` for the design's
    complexity class; does not apply before feasibility has set one."""
    complexity = state.get("complexity")
    limits = load_thresholds(ctx.settings).get("right_sizing", {}).get(complexity or "")
    cost = state.get("cost")
    expected = None if cost is None else expected_monthly_usd(cost)
    out = right_sizing_defects(state["design"], complexity, limits, expected)
    return [make_objection("right_sizing_critic", d, target=d.split(":", 1)[0]) for d in out]


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def _shared_defects(design: CloudDesign, shared: SharedDecision) -> list[tuple[str, str, Severity]]:
    """(record id, text, severity) for each record that contradicts `shared`."""
    mine = [r for r in _active(design) if shared.record.layer and r.layer == shared.record.layer]
    if any(_same(r.chosen, shared.record.chosen) for r in mine):
        return []
    out: list[tuple[str, str, Severity]] = []
    for r in mine:
        head = (
            f"{shared.control_id}: {r.id} chooses {r.chosen!r} but the program shared decision is "
            f"{shared.record.chosen!r}"
        )
        deviated = any(d.control_id == shared.control_id for d in r.controls_deviated)
        tail = (
            "the recorded deviation needs enterprise architect sign-off"
            if deviated
            else f"align with it or record a deviation (controls_deviated `{shared.control_id}`) "
            "for enterprise architect sign-off"
        )
        out.append((r.id, f"{head}; {tail}", "should" if deviated else "must"))
    return out


def _has_edge(design: CloudDesign, link: Interface, other: str, title: str) -> bool:
    wanted = {other.casefold(), title.casefold()}
    for view in design.views:
        names = {n.id: {n.id.casefold(), n.label.casefold()} for n in view.nodes}
        for e in view.edges:
            ends = names.get(e.src, set()) | names.get(e.dst, set())
            if link.id in e.label or any(w in end for w in wanted for end in ends):
                return True
    return False


def _interface_defects(design: CloudDesign, program: Program, project_id: str) -> list[str]:
    out: list[str] = []
    for link in program.interfaces:
        ends = (link.provider_project_id, link.consumer_project_id)
        if project_id not in ends:
            continue
        other = ends[1] if ends[0] == project_id else ends[0]
        found = program.project(other)
        title = found.title if found else other
        if not _has_edge(design, link, other, title):
            out.append(
                f"interface {link.id}: no diagram edge to or from project {title} "
                f"({link.description})"
            )
    return out


async def program_consistency_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """For a program member: every contradicted shared decision carries a deviation record
    (which needs enterprise architect sign-off), and every interface the project provides or
    consumes is drawn as a diagram edge. Does not apply to a standalone project."""
    program_id = state.get("program_id")
    if ctx.programs is None or not program_id:
        return []
    program: Program | None = await ctx.programs.get(get_store(), program_id)
    if program is None:
        return []
    design, project_id = state["design"], state["project_id"]
    approved = {e.rule for e in state.get("exceptions") or []}
    out = [
        make_objection("program_consistency_critic", text, record_id=rid, severity=sev)
        for shared in program.shared_decisions
        if shared.owner_project_id != project_id and shared.control_id not in approved
        for rid, text, sev in _shared_defects(design, shared)
    ]
    out += [
        make_objection("program_consistency_critic", d, target=d.split(":", 1)[0])
        for d in _interface_defects(design, program, project_id)
    ]
    return out


REQUIRED_VIEWS = ("context", "overview", "sequence", "deployment", "security")
_API_AREAS = frozenset(
    {
        CoverageArea.api_gateway,
        CoverageArea.api_integration,
        CoverageArea.compute_model,
        CoverageArea.output_delivery,
    }
)
_EVENT_AREAS = frozenset({CoverageArea.messaging_eventing, CoverageArea.workflow_orchestration})
_DATA_AREAS = frozenset(
    {
        CoverageArea.operational_db,
        CoverageArea.analytical_db,
        CoverageArea.vector_db,
        CoverageArea.caching,
        CoverageArea.storage,
        CoverageArea.backup_retention,
    }
)
_IAM_AREAS = frozenset(
    {
        CoverageArea.authentication,
        CoverageArea.authorization,
        CoverageArea.access_control,
        CoverageArea.encryption,
    }
)
_SLO_AREAS = frozenset(
    {
        CoverageArea.availability_slo,
        CoverageArea.monitoring,
        CoverageArea.observability,
        CoverageArea.alerting,
    }
)


def implementation_defects(design: CloudDesign, requirements: Sequence[Any] = ()) -> list[str]:
    """Missing enterprise implementation deliverables: required C4/sequence/deployment/security
    views, API/event/data/IAM/SLO specs for active layers, and requirement-linked test cases."""
    out: list[str] = []
    kinds = {v.kind for v in design.views}
    for req_kind in REQUIRED_VIEWS:
        if req_kind not in kinds:
            out.append(f"diagram: missing required {req_kind} view")
    active_layers = {r.layer for r in _active(design) if r.layer is not None}
    if active_layers & _API_AREAS and not design.api_endpoints:
        out.append("contracts: missing API endpoint specifications (/contracts/apis.json)")
    if active_layers & _EVENT_AREAS and not design.event_contracts:
        out.append("contracts: missing event/queue contracts (/contracts/events.json)")
    if active_layers & _DATA_AREAS and not design.data_stores:
        out.append("contracts: missing data store specifications (/contracts/data_models.json)")
    if active_layers & _IAM_AREAS and not design.iam_bindings:
        out.append("contracts: missing IAM permission matrix (/contracts/iam_matrix.json)")
    if active_layers & _SLO_AREAS and not design.slo_targets:
        out.append("operations: missing SLI/SLO and alert targets (/operations/slos.json)")
    live = [r for r in requirements if hasattr(r, "id") and r.is_live]
    if live:
        if not design.verification_cases:
            out.append(
                "quality: missing requirement verification test plan (/quality/test_plan.json)"
            )
        else:
            index = TraceIndex.build(design, live)
            for req in live:
                if not index.touches(req.id)["tests"]:
                    out.append(f"{req.id}: live requirement has no linked verification test")
    return out


async def implementation_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Requires C4/sequence/deployment/security views, API/event/data/IAM/SLO contracts, and
    requirement-linked verification tests."""
    out = implementation_defects(state["design"], state.get("requirements") or [])
    return [
        make_objection("implementation_critic", d, target=d.split(":", 1)[0], severity="must")
        for d in out
    ]


def consistency_defects(state: DesignState) -> list[str]:
    """Cross-document contradictions: unresolved budget/price/launch-stage conflicts or
    unacknowledged critical gaps."""
    out: list[str] = []
    cost = state.get("cost")
    accepted_budget = any(r.source == "budget" for r in state.get("accepted_risks") or [])
    if cost is not None:
        if cost.within_budget is False and not accepted_budget:
            out.append(
                "cost: expected monthly cost exceeds budget without an accepted overrun or "
                "scope/budget resolution"
            )
        elif cost.within_budget is None:
            out.append(
                "cost: budget compliance is UNVERIFIED because one or more services lack "
                "verified pricing"
            )
    design = state.get("design")
    if design is not None:
        for r in _active(design):
            if r.launch_stage == "ga" and any(
                e.kind == "launch_stage"
                and (e.source_url == "UNVERIFIED" or e.verification != "verified")
                for e in r.evidence
            ):
                out.append(
                    f"{r.id}: claims launch_stage='ga' while launch_stage evidence is unverified"
                )
    brief = state.get("brief")
    if brief is not None and brief.missing_critical:
        out.append(
            "brief: critical missing facts remain unresolved: " + "; ".join(brief.missing_critical)
        )
    return out


async def consistency_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Detects cross-stage contradictions across budget, pricing verification, launch stage, and
    unresolved critical facts."""
    return [
        make_objection("consistency_critic", d, target=d.split(":", 1)[0], severity="must")
        for d in consistency_defects(state)
    ]


CRITICS: tuple[Critic, ...] = (
    coverage_critic,
    grounding_critic,
    catalog_critic,
    research_completeness_critic,
    profile_critic,
    diagram_critic,
    failure_mode_critic,
    traceability_critic,
    standards_critic,
    right_sizing_critic,
    program_consistency_critic,
    implementation_critic,
    consistency_critic,
    fact_check_critic,
)
