"""Dedicated solution-architecture diagrammer: translates a `DiagramPlan` and settled
`CloudDesign` into rich `DiagramView`s and Draw.io `<mxfile>` XML via `@drawio/mcp`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from pydantic import Field

from csa.context import RunContext
from csa.deliverables.diagram_planner import (
    DiagramPlan,
    PlannedDiagram,
    active_records,
    plan_diagrams,
    planning_context_json,
)
from csa.deliverables.drawio import to_drawio
from csa.graph.state import DesignState
from csa.grounding.mcp_tools import load_drawio_mcp_tools
from csa.runtime.stage_cache import cached_run, intermediate_dir, payload_hash, write_intermediate
from csa.schemas.base import Frozen
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from csa.schemas.failure import FailureCategory, FailureMode
from csa.skills.registry import load_skill_tool, skills_prompt_section

log = logging.getLogger(__name__)

DIAGRAMMER_ROLE = "diagrammer"
MAX_LABEL_LEN = 38
_GROUP_OF_AREA: dict[CoverageArea, str] = {
    area: group for group, members in COVERAGE_GROUPS.items() for area in members
}

# Canonical architectural tier ordering (left -> right in overview/architecture views)
_GROUP_TIER: dict[str, tuple[int, str]] = {
    "edge": (1, "Edge & Delivery"),
    "identity_access": (2, "Identity & Access"),
    "security_compliance": (2, "Security & KMS"),
    "foundation": (1, "Network & VPC"),
    "compute_infra": (3, "Application Compute"),
    "ai_platform": (4, "AI & Model Serving"),
    "integration": (4, "Messaging & Events"),
    "data": (5, "Data & Storage"),
    "output": (5, "Output & Channels"),
    "delivery": (6, "CI/CD & Platform"),
    "operations": (6, "Observability & Ops"),
    "resilience": (6, "Resilience & DR"),
    "quality": (6, "Quality & Evals"),
    "non_functional_targets": (6, "SLOs & Capacity"),
}


_TIER_EDGE: dict[int, tuple[str, str]] = {
    1: ("routes traffic", "https"),
    2: ("auth & kms", "iam/tls"),
    3: ("invokes", "grpc"),
    4: ("async event", "pubsub"),
    5: ("telemetry & logs", "otlp"),
}


class DiagrammerOutput(Frozen):
    """Structured output returned by the diagrammer agent."""

    views: list[DiagramView] = Field(min_length=1)
    drawio_xml: str | None = None


@dataclass(frozen=True)
class DiagramGenerationResult:
    plan: DiagramPlan
    views: list[DiagramView]
    drawio_xml: str
    used_mcp: bool


def _short_label(record: DecisionRecord) -> str:
    """Concise, readable 2-4 word box label avoiding long paragraphs inside diagram boxes."""
    chosen = " ".join(record.chosen.split())
    for sep in (" (", " - ", " — ", " with ", " using ", ": "):
        if sep in chosen and len(chosen.split(sep, 1)[0]) >= 4:
            chosen = chosen.split(sep, 1)[0]
    if len(chosen) > MAX_LABEL_LEN:
        chosen = chosen[: MAX_LABEL_LEN - 1].rstrip() + "…"
    area = record.layer.value.replace("_", " ").title() if record.layer else record.stage
    return f"{chosen}\n[{record.id}: {area}]"


def _group_label(record: DecisionRecord) -> str:
    if record.layer and (grp := _GROUP_OF_AREA.get(record.layer)):
        return _GROUP_TIER.get(grp, (3, grp.replace("_", " ").title()))[1]
    return "Core Platform"


def _tier_index(record: DecisionRecord) -> int:
    if record.layer and (grp := _GROUP_OF_AREA.get(record.layer)):
        return _GROUP_TIER.get(grp, (3, ""))[0]
    return 3


def _build_view_from_plan(
    planned: PlannedDiagram,
    records_by_id: dict[str, DecisionRecord],
    design: CloudDesign,
    detail_ids: list[str],
) -> DiagramView:
    """Deterministically build a crisp, connected DiagramView from a PlannedDiagram."""
    live = [r for r in active_records(design)]
    selected = [records_by_id[rid] for rid in planned.record_ids if rid in records_by_id]
    if not selected:
        selected = live[:8]

    if planned.kind == "context":
        nodes = [
            DiagramNode(
                id="ext_users",
                label="End Users & Admins",
                record_ids=[],
                external=True,
                group="External Actors",
            ),
            DiagramNode(
                id="ext_idp",
                label="Enterprise Identity Provider\n(OIDC / SAML)",
                record_ids=[],
                external=True,
                group="External Actors",
            ),
            DiagramNode(
                id="platform_core",
                label=f"{design.cloud.upper()} Solution Platform",
                record_ids=[r.id for r in selected],
                group="Target Platform Boundary",
            ),
            DiagramNode(
                id="ext_apis",
                label="Upstream SaaS & Cloud APIs",
                record_ids=[],
                external=True,
                group="External Dependencies",
            ),
        ]
        edges = [
            DiagramEdge(
                src="ext_users", dst="platform_core", label="HTTPS requests", protocol="https"
            ),
            DiagramEdge(src="platform_core", dst="ext_idp", label="Token verify", protocol="oidc"),
            DiagramEdge(
                src="platform_core", dst="ext_apis", label="TLS API calls", protocol="https"
            ),
        ]
        return DiagramView(
            id=planned.id,
            title=planned.title,
            kind="context",
            c4_level="L1",
            purpose=planned.purpose,
            direction=planned.layout_direction,
            nodes=nodes,
            edges=edges,
        )

    if planned.kind == "sequence":
        ordered = sorted(selected, key=_tier_index)[:6]
        seq_nodes: list[DiagramNode] = [
            DiagramNode(
                id="client",
                label="Client / User",
                record_ids=[],
                external=True,
                group="Actor",
            )
        ]
        for r in ordered:
            seq_nodes.append(
                DiagramNode(
                    id=f"seq_{r.id.lower().replace('-', '_')}",
                    label=_short_label(r),
                    record_ids=[r.id],
                    group=_group_label(r),
                )
            )
        seq_edges: list[DiagramEdge] = []
        for idx in range(len(seq_nodes) - 1):
            proto = "async" if "event" in seq_nodes[idx + 1].label.lower() else "https"
            seq_edges.append(
                DiagramEdge(
                    src=seq_nodes[idx].id,
                    dst=seq_nodes[idx + 1].id,
                    label=f"{idx + 1}. Process & forward",
                    protocol=proto,
                )
            )
        if len(seq_nodes) > 2:
            seq_edges.append(
                DiagramEdge(
                    src=seq_nodes[1].id,
                    dst="client",
                    label=f"{len(seq_edges) + 1}. Return response",
                    protocol="https",
                )
            )
        return DiagramView(
            id=planned.id,
            title=planned.title,
            kind="sequence",
            c4_level=None,
            purpose=planned.purpose,
            direction="TB",
            nodes=seq_nodes,
            edges=seq_edges,
        )

    # Tiered architecture views (overview, deployment, security, flow): cluster by zone/group,
    # wire progressive tier edges, and preserve expands_to links on overview!
    ordered = sorted(selected, key=lambda r: (_tier_index(r), r.id))
    nodes = []
    if planned.kind == "overview":
        nodes.append(
            DiagramNode(
                id="users",
                label="Users & Client Apps",
                record_ids=[],
                external=True,
                group="External Actors",
            )
        )

    detail_assign: dict[int, str] = {}
    if planned.kind == "overview" and detail_ids:
        for idx, did in enumerate(detail_ids):
            detail_assign[min(idx, max(0, len(ordered) - 1))] = did

    tiers_present: dict[int, list[str]] = {}
    for idx, r in enumerate(ordered):
        nid = f"{planned.id}_{r.id.lower().replace('-', '_')}"
        expands = detail_assign.get(idx)
        nodes.append(
            DiagramNode(
                id=nid,
                label=_short_label(r),
                record_ids=[r.id],
                expands_to=expands,
                group=_group_label(r),
            )
        )
        tiers_present.setdefault(_tier_index(r), []).append(nid)

    # Ensure ALL detail_ids are attached if there were fewer records than detail views
    if planned.kind == "overview" and detail_ids:
        attached = {n.expands_to for n in nodes if n.expands_to}
        missing_details = [d for d in detail_ids if d not in attached]
        for mid in missing_details:
            target_id = f"portal_{mid}"
            nodes.append(
                DiagramNode(
                    id=target_id,
                    label=f"Drill-down: {mid.title()}",
                    record_ids=[ordered[0].id] if ordered else [],
                    expands_to=mid,
                    group="Architecture Views",
                )
            )
            tiers_present.setdefault(1, []).append(target_id)

    edges = []
    sorted_tiers = sorted(tiers_present)
    if planned.kind == "overview" and sorted_tiers:
        for first_id in tiers_present[sorted_tiers[0]][:2]:
            edges.append(
                DiagramEdge(src="users", dst=first_id, label="HTTPS / TLS", protocol="https")
            )
    for idx in range(len(sorted_tiers) - 1):
        tier_num = sorted_tiers[idx]
        srcs = tiers_present[tier_num]
        dsts = tiers_present[sorted_tiers[idx + 1]]
        lbl, proto = _TIER_EDGE.get(tier_num, ("connects", "tls"))
        for j, s_id in enumerate(srcs):
            d_id = dsts[j % len(dsts)]
            edges.append(DiagramEdge(src=s_id, dst=d_id, label=lbl, protocol=proto))
    # Connect any extra portal nodes if unlinked
    linked = {x for e in edges for x in (e.src, e.dst)}
    if len(nodes) > 1 and ordered:
        hub = nodes[1].id if planned.kind == "overview" else nodes[0].id
        for n in nodes:
            if n.id not in linked and n.id != hub:
                edges.append(DiagramEdge(src=n.id, dst=hub, label="supports", protocol="internal"))

    return DiagramView(
        id=planned.id,
        title=planned.title,
        kind=planned.kind,
        c4_level=planned.c4_level or "L2",
        purpose=planned.purpose,
        direction=planned.layout_direction,
        nodes=nodes,
        edges=edges,
    )


def fallback_views_from_plan(plan: DiagramPlan, design: CloudDesign) -> list[DiagramView]:
    """Generate clean, non-orphan, 100%-mapped DiagramViews from a DiagramPlan."""
    records_by_id = {r.id: r for r in active_records(design)}
    detail_ids = [d.id for d in plan.diagrams if d.kind != "overview"]
    views = [_build_view_from_plan(d, records_by_id, design, detail_ids) for d in plan.diagrams]
    return repair_views(views, design)


def _reachable_views(views: list[DiagramView], start_id: str) -> set[str]:
    by_id = {v.id: v for v in views}
    seen = {start_id}
    todo = [start_id]
    while todo:
        cur = by_id[todo.pop()]
        for n in cur.nodes:
            if n.expands_to in by_id and n.expands_to not in seen:
                seen.add(n.expands_to)
                todo.append(n.expands_to)
    return seen


def repair_views(views: list[DiagramView], design: CloudDesign) -> list[DiagramView]:
    """Ensure C4 structural invariants hold across any agent-authored views:
    exactly 1 overview, zero unknown node/record/view references, zero orphan nodes,
    100% live record coverage, and every detail view reachable from overview."""
    if not views:
        return []
    live = active_records(design)
    live_ids = [r.id for r in live]
    live_set = set(live_ids)
    records_by_id = {r.id: r for r in live}
    view_ids = {v.id for v in views}

    overviews = [v for v in views if v.kind == "overview"]
    overview = overviews[0] if overviews else views[0].model_copy(update={"kind": "overview"})
    repaired: list[DiagramView] = []

    for v in views:
        is_main_overview = v.id == overview.id
        kind = "overview" if is_main_overview else ("flow" if v.kind == "overview" else v.kind)
        valid_nodes: list[DiagramNode] = []
        node_ids: set[str] = set()
        for n in v.nodes:
            rids = [rid for rid in n.record_ids if rid in live_set]
            if not n.external and not rids:
                if live_ids:
                    rids = [live_ids[0]]
                else:
                    continue
            expands = n.expands_to if n.expands_to in view_ids and n.expands_to != v.id else None
            valid_nodes.append(n.model_copy(update={"record_ids": rids, "expands_to": expands}))
            node_ids.add(n.id)
        valid_edges = [
            e for e in v.edges if e.src in node_ids and e.dst in node_ids and e.src != e.dst
        ]
        # Connect any orphan nodes when len(valid_nodes) > 1
        if len(valid_nodes) > 1:
            linked = {x for e in valid_edges for x in (e.src, e.dst)}
            hub = next((n.id for n in valid_nodes if not n.external), valid_nodes[0].id)
            for n in valid_nodes:
                if n.id not in linked and n.id != hub:
                    valid_edges.append(
                        DiagramEdge(src=n.id, dst=hub, label="connects", protocol="internal")
                    )
        repaired.append(
            v.model_copy(update={"kind": kind, "nodes": valid_nodes, "edges": valid_edges})
        )

    # Ensure every active record appears in at least one view
    drawn = {rid for v in repaired for n in v.nodes for rid in n.record_ids}
    missing_records = [rid for rid in live_ids if rid not in drawn]
    ov_idx = next(i for i, v in enumerate(repaired) if v.kind == "overview")
    ov = repaired[ov_idx]
    ov_nodes = list(ov.nodes)
    ov_edges = list(ov.edges)
    hub_id = next((n.id for n in ov_nodes if not n.external), ov_nodes[0].id if ov_nodes else None)

    for rid in missing_records:
        rec = records_by_id[rid]
        nid = f"rec_{rid.lower().replace('-', '_')}"
        if any(n.id == nid for n in ov_nodes):
            nid = f"ov_{nid}"
        ov_nodes.append(
            DiagramNode(
                id=nid,
                label=_short_label(rec),
                record_ids=[rid],
                group=_group_label(rec),
            )
        )
        if hub_id and hub_id != nid:
            ov_edges.append(DiagramEdge(src=hub_id, dst=nid, label="uses", protocol="grpc"))

    # Ensure every detail view is reachable from overview
    temp_views = [
        *repaired[:ov_idx],
        ov.model_copy(update={"nodes": ov_nodes, "edges": ov_edges}),
        *repaired[ov_idx + 1 :],
    ]
    reachable = _reachable_views(temp_views, ov.id)
    unreachable = [v.id for v in temp_views if v.id not in reachable]
    if unreachable:
        free_nodes = [
            idx for idx, n in enumerate(ov_nodes) if not n.external and n.expands_to is None
        ]
        for uid in unreachable:
            if free_nodes:
                idx = free_nodes.pop(0)
                ov_nodes[idx] = ov_nodes[idx].model_copy(update={"expands_to": uid})
            else:
                portal = f"link_{uid}"
                ov_nodes.append(
                    DiagramNode(
                        id=portal,
                        label=f"View: {uid}",
                        record_ids=[live_ids[0]] if live_ids else [],
                        external=not bool(live_ids),
                        expands_to=uid,
                        group="Detail Views",
                    )
                )
                if hub_id:
                    ov_edges.append(
                        DiagramEdge(src=hub_id, dst=portal, label="expands", protocol="nav")
                    )

    repaired[ov_idx] = ov.model_copy(update={"nodes": ov_nodes, "edges": ov_edges})
    return repaired


def is_valid_drawio_xml(xml_text: str | None) -> bool:
    """Validate that XML parses cleanly as a Draw.io `<mxfile>` with at least one `<diagram>`."""
    if not xml_text or "<mxfile" not in xml_text:
        return False
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return False
    return root.tag == "mxfile" and bool(root.findall("diagram"))


def bridge_connection_fmeas(design: CloudDesign, views: list[DiagramView]) -> list[FailureMode]:
    """When `design.failure_modes` was already populated by cloud_design, add grounded connection
    failure entries for any diagram edges not yet covered by `target_kind='connection'` FMEAs."""
    conn_targets = {f.target for f in design.failure_modes if f.target_kind == "connection"}
    existing_ids = {f.id for f in design.failure_modes}
    comp_by_target: dict[str, FailureMode] = {
        f.target: f for f in design.failure_modes if f.target_kind == "component"
    }
    extra: list[FailureMode] = []
    seq = 1
    seen_edges: set[tuple[str, str]] = set()
    for v in views:
        node_records = {n.id: n.record_ids for n in v.nodes}
        for e in v.edges:
            pair = (e.src, e.dst)
            if pair in seen_edges:
                continue
            seen_edges.add(pair)
            target = f"{e.src}->{e.dst}"
            if target in conn_targets or e.label in conn_targets:
                continue
            rids = list(dict.fromkeys([*node_records.get(e.src, []), *node_records.get(e.dst, [])]))
            base_fm = next((comp_by_target[rid] for rid in rids if rid in comp_by_target), None)
            fid = f"FMEA-CONN-{seq:03d}"
            while fid in existing_ids:
                seq += 1
                fid = f"FMEA-CONN-{seq:03d}"
            existing_ids.add(fid)
            seq += 1
            extra.append(
                FailureMode(
                    id=fid,
                    requirement_ids=base_fm.requirement_ids if base_fm else [],
                    target=target,
                    target_kind="connection",
                    category=(
                        base_fm.category if base_fm else FailureCategory.dependency_slowness
                    ),
                    trigger=f"Transient timeout or failed delivery across {target} ({e.label})",
                    likelihood=base_fm.likelihood if base_fm else "medium",
                    blast_radius=(
                        base_fm.blast_radius
                        if base_fm
                        else "Latency spike or failed downstream call on this link"
                    ),
                    detection=(
                        base_fm.detection if base_fm else "Structured error & latency SLO alert"
                    ),
                    mitigation=(
                        base_fm.mitigation
                        if base_fm
                        else "Timeouts, retries with backoff, and circuit breaker"
                    ),
                    recovery=(
                        base_fm.recovery
                        if base_fm
                        else "Automatic retry / DLQ replay once downstream recovers"
                    ),
                    test=(
                        base_fm.test
                        if base_fm
                        else "Inject network timeout / 503 fault between source and target"
                    ),
                    evidence=list(base_fm.evidence) if base_fm else [],
                )
            )
            conn_targets.add(target)
    return [*design.failure_modes, *extra]


async def _resolve_drawio_tools(ctx: RunContext) -> list[Any]:
    tools: list[Any] = list(ctx.drawio_mcp_tools)
    if not tools and ctx.settings.diagramming.use_mcp:
        tools = await load_drawio_mcp_tools(
            ctx.settings.diagramming.mcp_command,
            ctx.settings.diagramming.mcp_args,
        )
    if ctx.skills is not None:
        try:
            paths = list(dict.fromkeys(ctx.skills.skills_for(DIAGRAMMER_ROLE)))
            if paths:
                tools.append(load_skill_tool(paths))
        except (AttributeError, KeyError):
            pass
    return tools


def _diagrammer_system(ctx: RunContext) -> str:
    prompt_text = ctx.prompts.get(DIAGRAMMER_ROLE).text if ctx.prompts else ""
    skill_text = ""
    if ctx.skills is not None:
        try:
            skill_text = skills_prompt_section(ctx.skills.skills_for(DIAGRAMMER_ROLE))
        except (AttributeError, KeyError):
            skill_text = ""
    return "\n\n".join(part for part in (prompt_text, skill_text) if part)


async def generate_design_diagrams(
    ctx: RunContext,
    design: CloudDesign,
    *,
    state: DesignState | None = None,
) -> DiagramGenerationResult:
    """Two-step diagram pipeline:
    1. Plan required views & presentation zones (`plan_diagrams`).
    2. Invoke `diagrammer` agent with `@drawio/mcp` tools (if available) to generate views +
       rich `<mxfile>` XML, repairing invariants and falling back cleanly when offline."""
    plan = await plan_diagrams(ctx, design, state=state)
    project_id = (state or {}).get("project_id", "unscoped")
    org_id = (state or {}).get("org_id", ctx.settings.org_id)
    run_seq = (state or {}).get("run_seq", 0)
    write_intermediate(ctx.settings, project_id, run_seq, "05_diagram_plan.json", plan)

    if ctx.runner is None or ctx.prompts is None:
        views = fallback_views_from_plan(plan, design)
        xml = to_drawio(views, plan=plan)
        return DiagramGenerationResult(plan=plan, views=views, drawio_xml=xml, used_mcp=False)

    tools = await _resolve_drawio_tools(ctx)
    has_mcp = any(t.name in {"create_drawio_file", "search_shapes"} for t in tools)
    target_path = intermediate_dir(ctx.settings, project_id, run_seq) / "agent_diagrams.drawio"
    context_json = planning_context_json(design, state)
    plan_json = plan.model_dump_json()
    mcp_note = (
        f"\n@drawio/mcp tools are loaded. You may inspect shapes with `search_shapes` and "
        f"optionally write the multi-page Draw.io file to `{target_path}` via "
        "`create_drawio_file` (`postLayout='auto'`)."
        if has_mcp
        else ""
    )
    user = (
        f"Generate all {len(plan.diagrams)} planned diagrams matching this DiagramPlan and design."
        f"{mcp_note}\n\n## DiagramPlan\n{plan_json}\n\n## Design summary\n{context_json}"
    )
    system = _diagrammer_system(ctx)

    try:
        out = await cached_run(
            ctx,
            DIAGRAMMER_ROLE,
            unit_key="diagrams",
            project_id=project_id,
            org_id=org_id,
            system=system,
            user=user,
            schema=DiagrammerOutput,
            tier=ctx.settings.diagramming.tier,
            extra_fingerprint=payload_hash({"plan": plan_json, "mcp": has_mcp}),
            run_fn=lambda: ctx.runner.run(
                DIAGRAMMER_ROLE,
                system=system,
                user=user,
                schema=DiagrammerOutput,
                tools=tools,
                tier=ctx.settings.diagramming.tier,
            ),
        )
        views = repair_views(out.views, design)
        drawio_xml = out.drawio_xml
        if not is_valid_drawio_xml(drawio_xml) and Path(target_path).is_file():
            disk_xml = Path(target_path).read_text(encoding="utf-8")
            if is_valid_drawio_xml(disk_xml):
                drawio_xml = disk_xml
        if not is_valid_drawio_xml(drawio_xml):
            drawio_xml = to_drawio(views, plan=plan)
            used_mcp = False
        else:
            used_mcp = has_mcp
        assert drawio_xml is not None
        return DiagramGenerationResult(
            plan=plan, views=views, drawio_xml=drawio_xml, used_mcp=used_mcp
        )
    except Exception as exc:
        log.warning("diagrammer agent failed (%s); falling back to plan-driven views", exc)
        views = fallback_views_from_plan(plan, design)
        return DiagramGenerationResult(
            plan=plan,
            views=views,
            drawio_xml=to_drawio(views, plan=plan),
            used_mcp=False,
        )
