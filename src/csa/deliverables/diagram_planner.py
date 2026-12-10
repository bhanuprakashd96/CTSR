"""System design diagram planner: decides which architecture views are needed, how each
canvas should be organized (trust zones, layout direction, flows, expand links), and ensures
100% live decision record coverage before Draw.io diagram generation."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from csa.context import RunContext
from csa.graph.state import DesignState
from csa.runtime.stage_cache import cached_run, payload_hash
from csa.schemas.base import Frozen
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign
from csa.skills.registry import load_skill_tool, skills_prompt_section

log = logging.getLogger(__name__)

PLANNER_ROLE = "diagram_planner"
OVERVIEW_ID = "overview"
CONTEXT_ID = "context"
DEPLOYMENT_ID = "deployment"
SECURITY_ID = "security"
SEQUENCE_ID = "sequence"
FLOW_ID = "flow"

_GROUP_ZONE_TITLES: dict[str, tuple[str, str]] = {
    "edge": ("Edge & Delivery", "CDN, WAF, DNS, DDoS protection & ingress routing"),
    "identity_access": ("Identity & Trust", "OAuth/OIDC, Workload Identity & RBAC"),
    "security_compliance": ("Security & KMS", "KMS/CMEK, secrets, DLP & audit controls"),
    "foundation": ("Network & Foundation", "Resource hierarchy, VPC, PSC & private networking"),
    "compute_infra": (
        "Application Compute",
        "Stateless services, containers, serverless & scaling",
    ),
    "ai_platform": ("AI & Model Serving", "LLM endpoints, embeddings, prompt & safety guardrails"),
    "ai_governance": ("AI Governance", "Model registry, oversight, fairness & AI monitoring"),
    "data": ("Data & Persistence", "Operational DB, cache, object store, vector & analytical DB"),
    "integration": ("Messaging & Integration", "Queues, event buses, webhooks & workflows"),
    "delivery": ("CI/CD & Platform", "Pipelines, containers, IaC & release promotion"),
    "operations": ("Observability & Ops", "Metrics, logs, tracing, SLOs & alerting"),
    "resilience": ("Resilience & DR", "Multi-AZ/region failover, backups & rate limits"),
    "non_functional_targets": ("Platform SLOs", "Capacity, throughput & availability envelopes"),
    "quality": ("Quality & Evals", "Automated verification, security & AI evaluation"),
    "output": ("Output & Channels", "Client formatting, streaming & deliverable export"),
}

_GROUP_OF_AREA: dict[CoverageArea, str] = {
    area: group for group, members in COVERAGE_GROUPS.items() for area in members
}


class DiagramZone(Frozen):
    """A visual container / trust boundary / tier within a planned diagram."""

    name: str
    description: str = ""
    record_ids: list[str] = []


class PlannedDiagram(Frozen):
    """Specification for a single diagram view chosen by the diagram planner."""

    id: str
    title: str
    kind: Literal["context", "overview", "deployment", "security", "sequence", "flow"]
    c4_level: Literal["L1", "L2", "L3"] | None = None
    purpose: str
    layout_direction: Literal["LR", "TB"] = "LR"
    zones: list[DiagramZone] = []
    record_ids: list[str] = []
    key_flows: list[str] = []
    expands_to: list[str] = []


class DiagramPlan(Frozen):
    """Architecture-level plan of all views to draw for a solution design."""

    rationale: str
    diagrams: list[PlannedDiagram] = Field(min_length=1)


def active_records(design: CloudDesign) -> list[DecisionRecord]:
    return [r for r in design.records if not r.not_needed]


# Areas whose decisions set a target, policy or practice rather than choose a running part.
PRACTICE_AREAS = frozenset(
    {
        *COVERAGE_GROUPS["foundation"],
        *COVERAGE_GROUPS["non_functional_targets"],
        *COVERAGE_GROUPS["ai_governance"],
        *COVERAGE_GROUPS["quality"],
        CoverageArea.regions_residency,
        CoverageArea.authorization,
        CoverageArea.compliance_mapping,
        CoverageArea.versioning,
        CoverageArea.release_strategy,
        CoverageArea.rollback,
        CoverageArea.runbooks,
        CoverageArea.incident_management,
        CoverageArea.disaster_recovery,
        CoverageArea.backup_retention,
        CoverageArea.prompt_model_versioning,
        CoverageArea.ai_evaluation,
        CoverageArea.timeouts_retries,
        CoverageArea.circuit_breaking,
        CoverageArea.idempotency_dedup,
        CoverageArea.graceful_degradation,
        CoverageArea.quotas_limits,
        CoverageArea.data_consistency,
    }
)


def component_records(design: CloudDesign) -> list[DecisionRecord]:
    """The active records that choose a running part of the system: the boxes of a structural
    view. Practice records (targets, policies, procedures) apply to the platform as a whole."""
    return [r for r in active_records(design) if r.layer not in PRACTICE_AREAS]


def planning_context_json(design: CloudDesign, state: DesignState | None = None) -> str:
    """Build a compact architectural summary for planning/diagramming — keeps tokens low by
    omitting long justifications, rejected alternatives, and raw evidence blobs."""
    live = active_records(design)
    brief = state.get("brief") if state else None
    payload: dict[str, Any] = {
        "cloud": design.cloud,
        "goal": (brief.goal if brief else None)
        or (state.get("requirement") if state else None)
        or "",
        "usage_volumes": brief.usage_volumes if brief else {},
        "records": [
            {
                "id": r.id,
                "layer": r.layer.value if r.layer else r.stage,
                "chosen": r.chosen,
                "provider": r.provider,
                "how": r.how[:220],
            }
            for r in live
        ],
        "api_endpoints": [
            {"id": a.id, "method": a.method, "path": a.path, "auth": a.auth}
            for a in design.api_endpoints
        ],
        "event_contracts": [
            {
                "id": e.id,
                "channel": e.channel,
                "producer": e.producer,
                "consumer": e.consumer,
            }
            for e in design.event_contracts
        ],
        "state_transitions": [
            {"entity": s.entity, "from": s.from_state, "trigger": s.trigger, "to": s.to_state}
            for s in design.state_transitions[:12]
        ],
        "data_stores": [
            {"id": d.id, "store": d.store, "encryption": d.encryption} for d in design.data_stores
        ],
        "iam_bindings": [
            {
                "principal": i.principal,
                "resource": i.resource,
                "trust_boundary": i.trust_boundary,
            }
            for i in design.iam_bindings[:15]
        ],
        "threats": [
            {"id": t.id, "stride": t.stride, "target": t.target} for t in design.threats[:12]
        ],
        "connection_fmeas": [
            f.target for f in design.failure_modes if f.target_kind == "connection"
        ],
    }
    return json.dumps(payload, separators=(",", ":"))


def _zones_from_records(
    records: Sequence[DecisionRecord], groups: Sequence[str]
) -> list[DiagramZone]:
    zones: list[DiagramZone] = []
    for g in groups:
        title, desc = _GROUP_ZONE_TITLES.get(g, (g.replace("_", " ").title(), ""))
        rids = [r.id for r in records if r.layer and _GROUP_OF_AREA.get(r.layer) == g]
        if rids:
            zones.append(DiagramZone(name=title, description=desc, record_ids=rids))
    return zones


def fallback_diagram_plan(
    design: CloudDesign,
    *,
    max_views: int = 6,
) -> DiagramPlan:
    """Deterministic best-practice C4 diagram plan tailored to what exists in `CloudDesign`."""
    live = active_records(design)
    live_ids = [r.id for r in live]
    by_group: dict[str, list[DecisionRecord]] = {}
    unassigned: list[str] = []
    for r in live:
        grp = _GROUP_OF_AREA.get(r.layer) if r.layer else None
        if grp:
            by_group.setdefault(grp, []).append(r)
        else:
            unassigned.append(r.id)

    sec_ids = [
        r.id for g in ("identity_access", "security_compliance") for r in by_group.get(g, [])
    ]
    net_ids = [
        r.id
        for g in ("edge", "foundation", "compute_infra", "resilience")
        for r in by_group.get(g, [])
    ]
    data_ids = [
        r.id
        for g in ("integration", "data", "ai_platform", "operations")
        for r in by_group.get(g, [])
    ]

    diagrams: list[PlannedDiagram] = []
    detail_ids: list[str] = []

    diagrams.append(
        PlannedDiagram(
            id=CONTEXT_ID,
            title=f"{design.cloud.upper()} Solution — System Context (C4 L1)",
            kind="context",
            c4_level="L1",
            purpose=(
                "Show external actors, upstream IdPs/systems, target platform boundary, "
                "and downstream SaaS/APIs."
            ),
            layout_direction="LR",
            zones=[
                DiagramZone(name="External Users & Clients"),
                DiagramZone(name="Target Cloud Platform", record_ids=live_ids[:6]),
                DiagramZone(name="External Dependencies & APIs"),
            ],
            record_ids=live_ids,
            key_flows=[
                "Users / Clients -> Edge Gateway via HTTPS/TLS",
                "Platform <-> Identity Provider via OIDC/SAML",
                "Platform -> Managed Cloud AI & External APIs via Private/TLS",
            ],
        )
    )
    detail_ids.append(CONTEXT_ID)

    if net_ids or len(live) >= 2:
        diagrams.append(
            PlannedDiagram(
                id=DEPLOYMENT_ID,
                title=f"{design.cloud.upper()} Network, VPC & Deployment Topology",
                kind="deployment",
                c4_level="L2",
                purpose=(
                    "Show ingress, private VPC subnets, private service connectivity, "
                    "zones/regions, and DR failover."
                ),
                layout_direction="LR",
                zones=_zones_from_records(
                    live, ("edge", "foundation", "compute_infra", "resilience", "operations")
                ),
                record_ids=net_ids or live_ids,
                key_flows=[
                    "Public Ingress -> WAF/LB -> Private VPC Ingress",
                    "Compute -> Private Service Connect -> Data Tier",
                    "Primary Region -> Standby Region / Backup Replication",
                ],
            )
        )
        detail_ids.append(DEPLOYMENT_ID)

    if sec_ids or design.iam_bindings or design.threats:
        diagrams.append(
            PlannedDiagram(
                id=SECURITY_ID,
                title=f"{design.cloud.upper()} Security, Identity & Trust Boundaries",
                kind="security",
                c4_level="L2",
                purpose=(
                    "Show zero-trust identity boundaries, KMS/CMEK encryption, "
                    "secret storage, and threat mitigations."
                ),
                layout_direction="LR",
                zones=_zones_from_records(
                    live, ("edge", "identity_access", "security_compliance", "data")
                ),
                record_ids=sec_ids or live_ids[:4],
                key_flows=[
                    "Client Token -> IdP / OAuth Verification",
                    "Workload Identity -> KMS Key Wrap/Unwrap & Secret Access",
                    "Runtime -> Audit Logs & DLP Inspection",
                ],
            )
        )
        detail_ids.append(SECURITY_ID)

    if len(diagrams) + 1 < max_views and (design.api_endpoints or design.event_contracts or live):
        diagrams.append(
            PlannedDiagram(
                id=SEQUENCE_ID,
                title="Critical End-to-End Request & Processing Sequence",
                kind="sequence",
                c4_level=None,
                purpose=(
                    "Show ordered request execution across edge auth, compute/AI orchestration, "
                    "persistence, and async events."
                ),
                layout_direction="TB",
                zones=[
                    DiagramZone(name="Request Path"),
                    DiagramZone(name="Async Background Path"),
                ],
                record_ids=live_ids[:8],
                key_flows=[
                    "1. Client submits authenticated HTTPS request",
                    "2. Edge validates token, rate limits & routes to compute",
                    "3. Service queries operational/vector store & invokes model/worker",
                    "4. Response returned + async audit/event published",
                ],
            )
        )
        detail_ids.append(SEQUENCE_ID)

    if len(diagrams) + 1 < max_views and (
        design.event_contracts or design.data_stores or len(data_ids) >= 2
    ):
        diagrams.append(
            PlannedDiagram(
                id=FLOW_ID,
                title="Data, AI & Event Pipeline Flow",
                kind="flow",
                c4_level="L2",
                purpose=(
                    "Show ingestion, async queueing, state transitions, "
                    "operational/vector stores, and telemetry."
                ),
                layout_direction="LR",
                zones=_zones_from_records(
                    live, ("integration", "ai_platform", "data", "operations", "output")
                ),
                record_ids=data_ids or live_ids,
                key_flows=[
                    "Producer -> Event Bus / Queue (async)",
                    "Worker -> Vector/Analytical Store + Dead-Letter Queue",
                    "All Services -> Telemetry / Trace Pipeline",
                ],
            )
        )
        detail_ids.append(FLOW_ID)

    overview = PlannedDiagram(
        id=OVERVIEW_ID,
        title=f"{design.cloud.upper()} Solution Architecture Overview (C4 L2)",
        kind="overview",
        c4_level="L2",
        purpose=(
            "Complete solution blueprint grouping all active capabilities into clear "
            "architectural tiers with drill-down links."
        ),
        layout_direction="LR",
        zones=[
            DiagramZone(name="External Users & Integrations"),
            *_zones_from_records(live, tuple(COVERAGE_GROUPS.keys())),
            *([DiagramZone(name="Core Decisions", record_ids=unassigned)] if unassigned else []),
        ],
        record_ids=live_ids,
        key_flows=[
            "External Client -> Edge Ingress -> Application Compute",
            "Compute -> AI / Integration -> Persistent Data Stores",
            "CI/CD & Observability -> Runtime Workloads",
        ],
        expands_to=detail_ids,
    )

    capped_details = diagrams[: max(0, max_views - 1)]
    kept_detail_ids = [d.id for d in capped_details]
    overview = overview.model_copy(update={"expands_to": kept_detail_ids})
    return DiagramPlan(
        rationale=(
            f"Planned 1 C4 L2 overview plus {len(capped_details)} focused detail views "
            f"covering {len(live_ids)} active decision records on {design.cloud.upper()}."
        ),
        diagrams=[overview, *capped_details],
    )


def repair_diagram_plan(
    plan: DiagramPlan, design: CloudDesign, *, max_views: int = 6
) -> DiagramPlan:
    """Normalize a planner output so there is always 1 overview linked to all detail views and
    every active decision record belongs to at least one diagram."""
    live_ids = [r.id for r in active_records(design)]
    live_set = set(live_ids)
    by_id: dict[str, PlannedDiagram] = {}
    for d in plan.diagrams:
        cleaned_ids = [rid for rid in d.record_ids if rid in live_set]
        if d.id not in by_id:
            by_id[d.id] = d.model_copy(update={"record_ids": cleaned_ids})

    overview = next((d for d in by_id.values() if d.kind == OVERVIEW_ID), None)
    if overview is None:
        base = fallback_diagram_plan(design, max_views=max_views)
        overview = base.diagrams[0]
        by_id[overview.id] = overview

    others = [d for d in by_id.values() if d.id != overview.id][: max(0, max_views - 1)]
    other_ids = [d.id for d in others]

    covered = {rid for d in [overview, *others] for rid in d.record_ids}
    missing = [rid for rid in live_ids if rid not in covered]
    if missing:
        overview = overview.model_copy(
            update={"record_ids": list(dict.fromkeys([*overview.record_ids, *missing]))}
        )
    expands = [tid for tid in dict.fromkeys([*overview.expands_to, *other_ids]) if tid in other_ids]
    overview = overview.model_copy(update={"kind": OVERVIEW_ID, "expands_to": expands})
    return DiagramPlan(rationale=plan.rationale, diagrams=[overview, *others])


def _planner_tools(ctx: RunContext, cloud: Any) -> list[Any]:
    if ctx.skills is None:
        return []
    try:
        paths = list(dict.fromkeys(ctx.skills.skills_for(PLANNER_ROLE)))
    except (AttributeError, KeyError):
        return []
    return [load_skill_tool(paths)] if paths else []


def _planner_system(ctx: RunContext) -> str:
    prompt_text = ctx.prompts.get(PLANNER_ROLE).text if ctx.prompts else ""
    skill_text = ""
    if ctx.skills is not None:
        try:
            skill_text = skills_prompt_section(ctx.skills.skills_for(PLANNER_ROLE))
        except (AttributeError, KeyError):
            skill_text = ""
    return "\n\n".join(part for part in (prompt_text, skill_text) if part)


async def plan_diagrams(
    ctx: RunContext,
    design: CloudDesign,
    *,
    state: DesignState | None = None,
) -> DiagramPlan:
    """Plan the optimal diagram views before rendering; falls back cleanly to a deterministic
    architectural plan when no model runner is configured or if planning returns no output."""
    max_views = ctx.settings.diagramming.max_views
    if ctx.runner is None or ctx.prompts is None or not ctx.settings.diagramming.use_agent:
        return fallback_diagram_plan(design, max_views=max_views)

    context_json = planning_context_json(design, state)
    system = _planner_system(ctx)
    tools = _planner_tools(ctx, design.cloud)
    user = (
        f"Plan up to {max_views} focused architecture diagrams for this {design.cloud.upper()} "
        f"design.\n\n## Design summary\n{context_json}"
    )
    project_id = (state or {}).get("project_id", "unscoped")
    org_id = (state or {}).get("org_id", ctx.settings.org_id)
    try:
        raw = await cached_run(
            ctx,
            PLANNER_ROLE,
            unit_key="diagram_plan",
            project_id=project_id,
            org_id=org_id,
            system=system,
            user=user,
            schema=DiagramPlan,
            tier=ctx.settings.diagramming.tier,
            extra_fingerprint=payload_hash({"max_views": max_views, "design": context_json}),
            run_fn=lambda: ctx.runner.run(
                PLANNER_ROLE,
                system=system,
                user=user,
                schema=DiagramPlan,
                tools=tools,
                tier=ctx.settings.diagramming.tier,
            ),
        )
    except Exception as exc:
        log.warning("diagram planner failed (%s); using deterministic plan", exc)
        return fallback_diagram_plan(design, max_views=max_views)
    return repair_diagram_plan(raw, design, max_views=max_views)
