"""Deterministic diagram views built only from what the design states: decision records are the
boxes; API endpoints and event contracts are the connections. A relationship the design does not
state is reported as a gap and never drawn."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass

from csa.deliverables.diagram_planner import (
    DiagramPlan,
    PlannedDiagram,
    active_records,
    component_records,
)
from csa.deliverables.layout import MAX_LABEL_CHARS
from csa.grounding.backend import service_key
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import NAVIGATION_GROUP, DiagramEdge, DiagramNode, DiagramView
from csa.schemas.implementation import ApiEndpoint, EventContract

CLIENT_ID = "client"
CLIENT_LABEL = "Client / User"
EXTERNAL_GROUP = "External Actors"
PLATFORM_GROUP = "Target Platform Boundary"
ASYNC = "async"
MIN_MATCH_LEN = 4
CONTEXT_ENDPOINTS_SHOWN = 3

_GROUP_OF_AREA: dict[CoverageArea, str] = {
    area: group for group, members in COVERAGE_GROUPS.items() for area in members
}
# Presentation order of the functional groups (left to right); grouping is not a trust boundary.
_GROUP_TIER: dict[str, tuple[int, str]] = {
    "edge": (1, "Edge & Delivery"),
    "foundation": (1, "Network & VPC"),
    "identity_access": (2, "Identity & Access"),
    "security_compliance": (2, "Security & KMS"),
    "compute_infra": (3, "Application Compute"),
    "ai_platform": (4, "AI & Model Serving"),
    "ai_governance": (6, "AI Governance"),
    "integration": (4, "Messaging & Events"),
    "data": (5, "Data & Storage"),
    "output": (5, "Output & Channels"),
    "delivery": (6, "CI/CD & Platform"),
    "operations": (6, "Observability & Ops"),
    "resilience": (6, "Resilience & DR"),
    "quality": (6, "Quality & Evals"),
    "non_functional_targets": (6, "SLOs & Capacity"),
}
_SERVICE_SEPARATORS = (" (", " - ", " — ", " with ", " using ", ": ")
_PROTOCOL_OF_METHOD = {"GRPC": "grpc", "WS": "wss"}


@dataclass(frozen=True)
class Hop:
    """One stated interaction step. Ends are record ids, `CLIENT_ID`, or `ext:<name>`."""

    src: str
    dst: str
    label: str
    protocol: str
    source_id: str


@dataclass(frozen=True)
class Interactions:
    hops: tuple[Hop, ...]
    externals: dict[str, str]  # ext key -> participant name
    gaps: tuple[str, ...]


def service_name(record: DecisionRecord) -> str:
    """The service part of a record's choice, without qualifiers."""
    chosen = " ".join(record.chosen.split())
    for sep in _SERVICE_SEPARATORS:
        head = chosen.split(sep, 1)[0]
        if sep in chosen and len(head) >= MIN_MATCH_LEN:
            chosen = head
    return chosen


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(limit - 1, 0)].rstrip() + "…"


def record_label(record: DecisionRecord) -> str:
    area = record.layer.value.replace("_", " ").title() if record.layer else record.stage
    tag = f"[{record.id}: {area}]"
    return f"{_clip(service_name(record), MAX_LABEL_CHARS - len(tag) - 1)}\n{tag}"


def _service_key(record: DecisionRecord) -> str:
    """Records choosing the same billed service share one box; any other record is its own."""
    return service_key(record.catalog_ids[0]) if record.catalog_ids else f"record:{record.id}"


def _box_label(members: Sequence[DecisionRecord]) -> str:
    if len(members) == 1:
        return record_label(members[0])
    return _clip(members[0].catalog_ids[0].strip(), MAX_LABEL_CHARS)


def group_label(record: DecisionRecord) -> str:
    if record.layer and (grp := _GROUP_OF_AREA.get(record.layer)):
        return _GROUP_TIER.get(grp, (3, grp.replace("_", " ").title()))[1]
    return "Core Platform"


def tier_index(record: DecisionRecord) -> int:
    if record.layer and (grp := _GROUP_OF_AREA.get(record.layer)):
        return _GROUP_TIER.get(grp, (3, ""))[0]
    return 3


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def match_record(name: str, records: Sequence[DecisionRecord]) -> str | None:
    """The record a participant name refers to: its id, its exact service name, the most
    specific service the name contains, or the one service containing the name. None when
    nothing matches or the match is ambiguous."""
    wanted = _norm(name)
    if not wanted:
        return None
    for r in records:
        if _norm(r.id) == wanted:
            return r.id
    services = {r.id: _norm(service_name(r)) for r in records}
    exact = [rid for rid, svc in services.items() if svc == wanted]
    if exact:
        return exact[0] if len(exact) == 1 else None
    # A name containing several services means the most specific (longest) one.
    named = [
        (len(svc), rid)
        for rid, svc in services.items()
        if len(svc) >= MIN_MATCH_LEN and svc in wanted
    ]
    if named:
        best = max(size for size, _ in named)
        top = [rid for size, rid in named if size == best]
        return top[0] if len(top) == 1 else None
    within = [
        rid for rid, svc in services.items() if len(wanted) >= MIN_MATCH_LEN and wanted in svc
    ]
    return within[0] if len(within) == 1 else None


def _api_hops(
    e: ApiEndpoint, live: set[str], layers: dict[str, CoverageArea | None]
) -> tuple[list[Hop], list[str]]:
    """The client's request to the endpoint's entry point, on to its handler and from there to
    each backing service the endpoint names, then the response back to the client."""
    drawn = set(layers)
    gaps = [f"{e.id}: names unknown record {rid}" for rid in e.record_ids if rid not in live]
    path = [rid for rid in e.record_ids if rid in drawn]
    if not path:
        return [], [*gaps, f"{e.id}: {e.method} {e.path} names no serving record"]
    protocol = _PROTOCOL_OF_METHOD.get(e.method, "https")
    label = f"{e.method} {e.path}"
    entry, handler = path[0], _handler(path, layers)
    hops = [Hop(CLIENT_ID, entry, label, protocol, e.id)]
    if handler != entry:
        hops.append(Hop(entry, handler, label, protocol, e.id))
    hops += [Hop(handler, rid, label, protocol, e.id) for rid in path[1:] if rid != handler]
    hops.append(Hop(entry, CLIENT_ID, f"returns {e.response_schema}", protocol, e.id))
    return hops, gaps


def _handler(path: Sequence[str], layers: dict[str, CoverageArea | None]) -> str:
    """The record that handles an endpoint: its first compute record, else the one after the
    entry point. The rest of the path are the services it calls."""
    computed = next((rid for rid in path if layers.get(rid) == CoverageArea.compute_model), None)
    return computed or (path[1] if len(path) > 1 else path[0])


def _event_hops(
    ev: EventContract,
    records: Sequence[DecisionRecord],
    externals: dict[str, str],
    practices: Sequence[DecisionRecord] = (),
) -> tuple[list[Hop], list[str]]:
    """The publish and deliver steps of an event between components. An event a practice record
    takes part in (an alert that triggers a rollback) is a procedure, not a drawn connection."""
    live = {r.id for r in records}
    known = live | {r.id for r in practices}
    gaps = [f"{ev.id}: names unknown record {rid}" for rid in ev.record_ids if rid not in known]
    if any(match_record(name, practices) for name in (ev.producer, ev.consumer)):
        return [], gaps
    ends: list[str] = []
    for role, name in (("producer", ev.producer), ("consumer", ev.consumer)):
        rid = match_record(name, records)
        if rid is None:
            key = f"ext:{_norm(name) or role}"
            externals[key] = name
            gaps.append(f"{ev.id}: {role} {name!r} matches no decision record")
            ends.append(key)
        else:
            ends.append(rid)
    producer, consumer = ends
    topic = ev.channel.rstrip("/").rsplit("/", 1)[-1] or ev.channel
    channel = next((rid for rid in ev.record_ids if rid in live and rid not in ends), None)
    if channel is None:
        return [Hop(producer, consumer, f"event {topic}", ASYNC, ev.id)], gaps
    return [
        Hop(producer, channel, f"publish {topic}", ASYNC, ev.id),
        Hop(channel, consumer, f"deliver {topic}", ASYNC, ev.id),
    ], gaps


def interactions(design: CloudDesign) -> Interactions:
    """Every interaction step the design states, in order: API request paths, events, then
    stated links between components."""
    records = component_records(design)
    practices = [r for r in active_records(design) if r not in records]
    live = {r.id for r in active_records(design)}
    hops: list[Hop] = []
    gaps: list[str] = []
    externals: dict[str, str] = {}
    for e in design.api_endpoints:
        h, g = _api_hops(e, live, {r.id: r.layer for r in records})
        hops += h
        gaps += g
    for ev in design.event_contracts:
        h, g = _event_hops(ev, records, externals, practices)
        hops += h
        gaps += g
    drawn = {r.id for r in records}
    for link in design.links:
        source = f"link:{link.src}->{link.dst}"
        if {link.src, link.dst} <= drawn:
            hops.append(Hop(link.src, link.dst, link.purpose, link.protocol, source))
        else:
            gaps.append(f"{source}: names a record that is not a drawn component")
    return Interactions(tuple(hops), externals, tuple(gaps))


def _record_node_id(view_id: str, rid: str) -> str:
    return f"{view_id}_{rid.lower().replace('-', '_')}"


def _free_id(base: str, taken: set[str]) -> str:
    """`base`, or `base_N` with the smallest N from 2 that is not taken."""
    if base not in taken:
        return base
    return next(f"{base}_{n}" for n in itertools.count(2) if f"{base}_{n}" not in taken)


def _external_node(key: str, name: str, *, grouped: bool = True) -> DiagramNode:
    tag = "(no decision record)"
    return DiagramNode(
        id=key.replace(":", "_"),
        label=f"{_clip(name, MAX_LABEL_CHARS - len(tag) - 1)}\n{tag}",
        record_ids=[],
        external=True,
        group=EXTERNAL_GROUP if grouped else None,
    )


def _client_node(*, grouped: bool = True) -> DiagramNode:
    return DiagramNode(
        id=CLIENT_ID,
        label=CLIENT_LABEL,
        record_ids=[],
        external=True,
        group=EXTERNAL_GROUP if grouped else None,
    )


def _merged(edges: list[DiagramEdge]) -> list[DiagramEdge]:
    """One connector per pair of boxes, in the direction first stated, labelled with the
    first interaction and how many more share it; the sequence view keeps every step."""
    groups: dict[frozenset[str], list[DiagramEdge]] = {}
    for e in _unique(edges):
        groups.setdefault(frozenset((e.src, e.dst)), []).append(e)
    out = []
    for same in groups.values():
        more = len({e.label for e in same}) - 1
        label = same[0].label + (f" (+{more} more)" if more else "")
        out.append(same[0].model_copy(update={"label": label}))
    return out


def _unique(edges: list[DiagramEdge]) -> list[DiagramEdge]:
    seen: set[tuple[str, str, str]] = set()
    out: list[DiagramEdge] = []
    for e in edges:
        key = (e.src, e.dst, e.label)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _context_view(
    planned: PlannedDiagram, design: CloudDesign, selected: list[DecisionRecord], acts: Interactions
) -> DiagramView:
    platform = DiagramNode(
        id="platform",
        label=f"{design.cloud.upper()} solution platform",
        record_ids=[r.id for r in selected],
        group=PLATFORM_GROUP,
    )
    nodes: list[DiagramNode] = [platform]
    edges: list[DiagramEdge] = []
    endpoints = [f"{e.method} {e.path}" for e in design.api_endpoints if e.record_ids]
    if endpoints:
        shown = "; ".join(endpoints[:CONTEXT_ENDPOINTS_SHOWN])
        extra = len(endpoints) - CONTEXT_ENDPOINTS_SHOWN
        label = f"{shown} (+{extra} more)" if extra > 0 else shown
        nodes.insert(0, _client_node())
        edges.append(DiagramEdge(src=CLIENT_ID, dst="platform", label=label, protocol="https"))
    for key, name in acts.externals.items():
        node = _external_node(key, name)
        nodes.append(node)
        for h in acts.hops:
            if h.src == key:
                edges.append(
                    DiagramEdge(src=node.id, dst="platform", label=h.label, protocol=ASYNC)
                )
            elif h.dst == key:
                edges.append(
                    DiagramEdge(src="platform", dst=node.id, label=h.label, protocol=ASYNC)
                )
    return DiagramView(
        id=planned.id,
        title=planned.title,
        kind="context",
        c4_level="L1",
        purpose=planned.purpose,
        direction=planned.layout_direction,
        nodes=nodes,
        edges=_unique(edges),
    )


def _planned_hops(planned: PlannedDiagram, hops: Sequence[Hop]) -> list[Hop]:
    """The hops of every interaction (endpoint or event) that touches a planned record; all
    hops when the plan names no records."""
    if not planned.record_ids:
        return list(hops)
    wanted = set(planned.record_ids)
    touching = {h.source_id for h in hops if h.src in wanted or h.dst in wanted}
    return [h for h in hops if h.source_id in touching]


def _sequence_view(
    planned: PlannedDiagram, by_id: dict[str, DecisionRecord], acts: Interactions
) -> DiagramView:
    """The stated interactions in order, one numbered message each; self-calls are kept."""
    nodes: dict[str, DiagramNode] = {}

    def node_for(end: str) -> str:
        if end == CLIENT_ID:
            node = _client_node(grouped=False)
        elif end in acts.externals:
            node = _external_node(end, acts.externals[end], grouped=False)
        else:
            node = DiagramNode(
                id=_record_node_id(planned.id, end),
                label=record_label(by_id[end]),
                record_ids=[end],
            )
        nodes.setdefault(node.id, node)
        return node.id

    edges = [
        DiagramEdge(
            src=node_for(h.src),
            dst=node_for(h.dst),
            label=f"{step}. {h.label}",
            protocol=h.protocol,
        )
        for step, h in enumerate(_planned_hops(planned, acts.hops), 1)
    ]
    return DiagramView(
        id=planned.id,
        title=planned.title,
        kind="sequence",
        purpose=planned.purpose,
        direction="TB",
        nodes=list(nodes.values()),
        edges=edges,
    )


def _structural_view(
    planned: PlannedDiagram,
    selected: list[DecisionRecord],
    acts: Interactions,
    portals: dict[str, list[str]],
    components: dict[str, DecisionRecord],
) -> DiagramView:
    """Overview, deployment, security and flow views: one box per service (the records that
    choose the same billed service share it), grouped by function; connections only where a
    stated interaction touches this view, drawing the component at its far end when that
    component belongs to another view."""
    boxes: dict[str, list[DecisionRecord]] = {}
    for r in sorted(selected, key=lambda r: (tier_index(r), r.id)):
        boxes.setdefault(_service_key(r), []).append(r)
    ends = {
        r.id: _record_node_id(planned.id, members[0].id)
        for members in boxes.values()
        for r in members
    }
    detail = list(portals) if planned.kind == "overview" else []
    nodes = [
        DiagramNode(
            id=ends[members[0].id],
            label=_box_label(members),
            record_ids=[r.id for r in members],
            expands_to=detail[i] if i < len(detail) else None,
            group=group_label(members[0]),
        )
        for i, members in enumerate(boxes.values())
    ]
    nodes += [
        DiagramNode(
            id=f"view_{did}",
            label=f"View: {did.title()}",
            record_ids=portals[did],
            expands_to=did,
            group=NAVIGATION_GROUP,
        )
        for did in detail[len(boxes) :]
    ]
    edges: list[DiagramEdge] = []
    own = set(ends)
    by_service = {_service_key(members[0]): ends[members[0].id] for members in boxes.values()}
    for h in acts.hops:
        if not {h.src, h.dst} & own:
            continue
        for end in (h.src, h.dst):
            if end in ends:
                continue
            if end in components:
                key = _service_key(components[end])
                if key not in by_service:
                    by_service[key] = _record_node_id(planned.id, end)
                    nodes.append(
                        DiagramNode(
                            id=by_service[key],
                            label=_box_label([components[end]]),
                            record_ids=[end],
                            group=group_label(components[end]),
                        )
                    )
                ends[end] = by_service[key]
            elif end == CLIENT_ID:
                nodes.insert(0, _client_node())
                ends[end] = CLIENT_ID
            elif end in acts.externals:
                node = _external_node(end, acts.externals[end])
                nodes.append(node)
                ends[end] = node.id
        if h.src in ends and h.dst in ends and ends[h.src] != ends[h.dst]:
            edges.append(
                DiagramEdge(src=ends[h.src], dst=ends[h.dst], label=h.label, protocol=h.protocol)
            )
    linked = {x for e in edges for x in (e.src, e.dst)}
    nodes = [n for n in nodes if not n.external or n.id in linked]
    return DiagramView(
        id=planned.id,
        title=planned.title,
        kind=planned.kind,
        c4_level=planned.c4_level or "L2",
        purpose=planned.purpose,
        direction=planned.layout_direction,
        nodes=nodes,
        edges=_merged(edges),
    )


def _view_from_plan(
    planned: PlannedDiagram,
    design: CloudDesign,
    acts: Interactions,
    portals: dict[str, list[str]],
) -> DiagramView | None:
    by_id = {r.id: r for r in component_records(design)}
    selected = [by_id[rid] for rid in planned.record_ids if rid in by_id]
    if planned.kind == "sequence":
        return _sequence_view(planned, by_id, acts) if _planned_hops(planned, acts.hops) else None
    if planned.kind == "context":
        live = active_records(design)
        return _context_view(planned, design, live, acts) if live else None
    if not selected:
        return None
    return _structural_view(planned, selected, acts, portals, by_id)


def fallback_views_from_plan(
    plan: DiagramPlan, design: CloudDesign
) -> tuple[list[DiagramView], list[str]]:
    """Views for every planned diagram the design has content for, and the gaps found: planned
    views with nothing to show, interactions naming unknown parts, unconnected records."""
    acts = interactions(design)
    live = {r.id for r in component_records(design)}
    gaps = list(acts.gaps)
    if not acts.hops:
        gaps.append("design: no API endpoints or event contracts state how components interact")
    drawable = {
        d.id
        for d in plan.diagrams
        if (acts.hops if d.kind == "sequence" else any(rid in live for rid in d.record_ids))
    }
    portals = {
        d.id: [rid for rid in d.record_ids if rid in live]
        for d in plan.diagrams
        if d.kind != "overview" and d.id in drawable
    }
    views: list[DiagramView] = []
    for planned in plan.diagrams:
        view = _view_from_plan(planned, design, acts, portals)
        if view is None:
            gaps.append(f"{planned.id}: the design states nothing this view would show; not drawn")
        else:
            views.append(view)
    repaired, repair_gaps = repair_views(views, design)
    return repaired, [*gaps, *repair_gaps]


def _reachable_views(views: list[DiagramView], start_id: str) -> set[str]:
    by_id = {v.id: v for v in views}
    seen = {start_id}
    todo = [start_id]
    while todo:
        for n in by_id[todo.pop()].nodes:
            if n.expands_to in by_id and n.expands_to not in seen:
                seen.add(n.expands_to)
                todo.append(n.expands_to)
    return seen


def _clean_nodes(
    view: DiagramView, live: set[str], view_ids: set[str]
) -> tuple[list[DiagramNode], list[str]]:
    gaps: list[str] = []
    nodes: list[DiagramNode] = []
    for n in view.nodes:
        gaps += [
            f"{view.id}/{n.id}: unknown record {r} removed" for r in n.record_ids if r not in live
        ]
        rids = [rid for rid in n.record_ids if rid in live]
        if not n.external and not rids:
            gaps.append(f"{view.id}/{n.id}: maps to no decision record")
        expands = n.expands_to if n.expands_to in view_ids and n.expands_to != view.id else None
        if n.expands_to and expands is None:
            gaps.append(f"{view.id}/{n.id}: link to unknown view {n.expands_to!r} removed")
        nodes.append(n.model_copy(update={"record_ids": rids, "expands_to": expands}))
    return nodes, gaps


def _clean_view(
    view: DiagramView, kind: str, live: set[str], view_ids: set[str]
) -> tuple[DiagramView, list[str]]:
    """The view without references to unknown records, nodes or views. Nothing is added."""
    nodes, gaps = _clean_nodes(view, live, view_ids)
    known = {n.id for n in nodes}
    edges: list[DiagramEdge] = []
    for e in view.edges:
        if e.src not in known or e.dst not in known:
            gaps.append(f"{view.id}: edge {e.src}->{e.dst} names an unknown node; removed")
        elif e.src == e.dst and kind != "sequence":
            gaps.append(f"{view.id}: self-connection on {e.src} removed")
        else:
            edges.append(e)
    linked = {x for e in edges for x in (e.src, e.dst)}
    if len(nodes) > 1:
        gaps += [f"{view.id}/{n.id}: no stated connection" for n in nodes if n.id not in linked]
    return view.model_copy(update={"kind": kind, "nodes": nodes, "edges": edges}), gaps


def _link_unreachable(views: list[DiagramView], ov_idx: int) -> list[DiagramNode]:
    """Overview nodes with a link to every view not yet reachable from the overview."""
    ov_nodes = list(views[ov_idx].nodes)
    reachable = _reachable_views(views, views[ov_idx].id)
    for v in views:
        if v.id in reachable:
            continue
        free = next(
            (i for i, n in enumerate(ov_nodes) if not n.external and n.expands_to is None), None
        )
        if free is not None:
            ov_nodes[free] = ov_nodes[free].model_copy(update={"expands_to": v.id})
        else:
            ov_nodes.append(
                DiagramNode(
                    id=f"view_{v.id}",
                    label=f"View: {v.title}",
                    record_ids=sorted({rid for n in v.nodes for rid in n.record_ids}),
                    expands_to=v.id,
                    group=NAVIGATION_GROUP,
                )
            )
    return ov_nodes


def repair_views(
    views: list[DiagramView], design: CloudDesign
) -> tuple[list[DiagramView], list[str]]:
    """Structure without invention: exactly one overview, no references to unknown records,
    nodes or views, every live record on some view, every view reachable from the overview.
    Missing relationships are returned as gaps, never drawn."""
    if not views:
        return [], []
    live = active_records(design)
    live_set = {r.id for r in live}
    view_ids = {v.id for v in views}
    overview_id = next((v.id for v in views if v.kind == "overview"), views[0].id)
    repaired: list[DiagramView] = []
    gaps: list[str] = []
    for v in views:
        kind = "overview" if v.id == overview_id else ("flow" if v.kind == "overview" else v.kind)
        view, view_gaps = _clean_view(v, kind, live_set, view_ids)
        repaired.append(view)
        gaps += view_gaps
    ov_idx = next(i for i, v in enumerate(repaired) if v.id == overview_id)
    drawn = {rid for v in repaired for n in v.nodes for rid in n.record_ids}
    taken = {n.id for n in repaired[ov_idx].nodes}
    missing: list[DiagramNode] = []
    for r in live:
        if r.id in drawn:
            continue
        nid = _free_id(_record_node_id("rec", r.id), taken)
        taken.add(nid)
        missing.append(
            DiagramNode(id=nid, label=record_label(r), record_ids=[r.id], group=group_label(r))
        )
    gaps += [f"{n.record_ids[0]}: in no view; added to the overview unconnected" for n in missing]
    ov = repaired[ov_idx]
    repaired[ov_idx] = ov.model_copy(update={"nodes": [*ov.nodes, *missing]})
    repaired[ov_idx] = repaired[ov_idx].model_copy(
        update={"nodes": _link_unreachable(repaired, ov_idx)}
    )
    return repaired, gaps
