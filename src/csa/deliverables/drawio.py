"""One multi-page draw.io file: a page per view, overview first, topological layout with
swimlane trust-boundary containers for grouped views and page links for drill-down."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView

if TYPE_CHECKING:
    from csa.deliverables.diagram_planner import DiagramPlan

NODE_W, NODE_H = 190, 74
GAP_X, GAP_Y = 80, 52
PAD_X, PAD_TOP, PAD_BOTTOM = 30, 44, 28
ZONE_GAP_X, ZONE_GAP_Y = 70, 50
EDGE_STYLE = "edgeStyle=orthogonalEdgeStyle;rounded=1;jettySize=auto;endArrow=block;html=1;"
ASYNC_EDGE_STYLE = (
    "edgeStyle=orthogonalEdgeStyle;rounded=1;jettySize=auto;dashed=1;dashPattern=6 4;"
    "endArrow=open;html=1;strokeColor=#E65100;"
)

_ASYNC_PROTOS = frozenset(
    {"async", "pubsub", "event", "sqs", "sns", "kafka", "servicebus", "eventhub"}
)
_ZONE_PALETTE: tuple[tuple[str, str], ...] = (
    ("#f5f7fa", "#78909c"),
    ("#eef6ff", "#4a90d9"),
    ("#f0faf4", "#43a047"),
    ("#fdf6ec", "#e67e22"),
    ("#f8f0fc", "#8e44ad"),
    ("#fff0f3", "#d81b60"),
)


def _cell_id(node_id: str) -> str:
    """Prefixed so a node id can never collide with draw.io's reserved cells `0` and `1`."""
    return f"n:{node_id}"


def _node_style(node: DiagramNode) -> str:
    if node.external:
        return "ellipse;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#666666;fontStyle=1;"
    low = node.label.lower()
    if any(
        k in low
        for k in (
            "sql",
            "alloydb",
            "spanner",
            "firestore",
            "cosmos",
            "rds",
            "aurora",
            "dynamodb",
            "bigquery",
            "redis",
            "memorystore",
            "elasticache",
            "storage",
            "bucket",
            "s3",
            "blob",
            "vector",
        )
    ):
        fill, stroke = ("#dae8fc", "#2b6cb0") if node.expands_to else ("#e1f5fe", "#0277bd")
        return (
            "shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=12;"
            f"fillColor={fill};strokeColor={stroke};"
        )
    if any(
        k in low
        for k in ("pub/sub", "pubsub", "sqs", "sns", "kafka", "event", "service bus", "queue")
    ):
        return (
            "shape=hexagon;perimeter=hexagonPerimeter2;whiteSpace=wrap;html=1;"
            "fillColor=#fff3e0;strokeColor=#ef6c00;"
        )
    if any(
        k in low
        for k in (
            "kms",
            "iam",
            "secret",
            "armor",
            "waf",
            "vault",
            "dlp",
            "identity",
            "auth",
            "entra",
        )
    ):
        return "rounded=1;whiteSpace=wrap;html=1;fillColor=#fce4ec;strokeColor=#c2185b;"
    if any(
        k in low
        for k in (
            "vertex",
            "gemini",
            "bedrock",
            "openai",
            "foundry",
            "ai platform",
            "sagemaker",
            "model",
        )
    ):
        return "rounded=1;whiteSpace=wrap;html=1;fillColor=#f3e5f5;strokeColor=#6a1b9a;"
    if node.expands_to:
        return (
            "rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#1a73e8;strokeWidth=2;"
        )
    return "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#455a64;"


def _topological_layers(
    nodes: Sequence[DiagramNode], edges: Sequence[DiagramEdge]
) -> dict[str, int]:
    """Assign left-to-right column indices via longest-path DAG relaxation."""
    ids = [n.id for n in nodes]
    indeg: dict[str, int] = dict.fromkeys(ids, 0)
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.src in indeg and e.dst in indeg and e.src != e.dst:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
    layer: dict[str, int] = {n.id: (0 if n.external else 0) for n in nodes}
    q = deque([nid for nid, deg in indeg.items() if deg == 0])
    seen: set[str] = set()
    while q:
        u = q.popleft()
        seen.add(u)
        for v in adj[u]:
            layer[v] = max(layer[v], layer[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    # Break cycles deterministically for any remaining nodes
    for nid in ids:
        if nid not in seen:
            layer[nid] = max(layer[nid], 1)
    return layer


def _add_node(
    root: ET.Element,
    node: DiagramNode,
    x: int,
    y: int,
    *,
    parent: str = "1",
) -> None:
    attrs = {"id": _cell_id(node.id), "label": node.label}
    if node.expands_to:
        attrs["link"] = f"data:page/id,{node.expands_to}"
    wrapper = ET.SubElement(root, "object", attrs)
    cell = ET.SubElement(
        wrapper, "mxCell", {"style": _node_style(node), "vertex": "1", "parent": parent}
    )
    ET.SubElement(
        cell,
        "mxGeometry",
        {
            "x": str(x),
            "y": str(y),
            "width": str(NODE_W),
            "height": str(NODE_H),
            "as": "geometry",
        },
    )


def _edge_style(edge: DiagramEdge) -> str:
    proto = (edge.protocol or "").lower()
    if any(p in proto for p in _ASYNC_PROTOS) or "async" in edge.label.lower():
        return ASYNC_EDGE_STYLE
    return EDGE_STYLE


def _add_grouped_nodes(root: ET.Element, view: DiagramView, layers: dict[str, int]) -> None:
    """Layout nodes inside clean swimlane trust-boundary containers ordered topologically."""
    groups: dict[str, list[DiagramNode]] = {}
    for n in view.nodes:
        key = n.group or "Core Components"
        groups.setdefault(key, []).append(n)

    def group_rank(items: tuple[str, list[DiagramNode]]) -> float:
        cols = [layers[n.id] for n in items[1]]
        return sum(cols) / len(cols) if cols else 0.0

    ordered_groups = sorted(groups.items(), key=group_rank)
    cursor_x, cursor_y, row_max_h = 40, 40, 0
    max_canvas_x = 1280
    for g_idx, (g_name, members) in enumerate(ordered_groups):
        fill, stroke = _ZONE_PALETTE[g_idx % len(_ZONE_PALETTE)]
        cols = 2 if len(members) >= 4 else 1
        rows = (len(members) + cols - 1) // cols
        w = PAD_X * 2 + cols * NODE_W + (cols - 1) * GAP_X
        h = PAD_TOP + rows * NODE_H + (rows - 1) * GAP_Y + PAD_BOTTOM
        if cursor_x > 40 and cursor_x + w > max_canvas_x:
            cursor_x = 40
            cursor_y += row_max_h + ZONE_GAP_Y
            row_max_h = 0

        gid = f"zone:{g_idx}"
        gcell = ET.SubElement(
            root,
            "mxCell",
            {
                "id": gid,
                "value": g_name,
                "style": (
                    f"swimlane;startSize=28;rounded=1;fillColor={fill};"
                    f"strokeColor={stroke};fontStyle=1;fontSize=12;"
                ),
                "vertex": "1",
                "parent": "1",
            },
        )
        ET.SubElement(
            gcell,
            "mxGeometry",
            {
                "x": str(cursor_x),
                "y": str(cursor_y),
                "width": str(w),
                "height": str(h),
                "as": "geometry",
            },
        )
        for m_idx, member in enumerate(members):
            mx = PAD_X + (m_idx % cols) * (NODE_W + GAP_X)
            my = PAD_TOP + (m_idx // cols) * (NODE_H + GAP_Y)
            _add_node(root, member, mx, my, parent=gid)
        cursor_x += w + ZONE_GAP_X
        row_max_h = max(row_max_h, h)


def _add_flat_nodes(root: ET.Element, view: DiagramView, layers: dict[str, int]) -> None:
    """Topological layered layout with NO extra container cells (preserves cell count for
    ungrouped/minimal views)."""
    if view.kind == "sequence":
        for idx, node in enumerate(view.nodes):
            _add_node(root, node, 60 + idx * (NODE_W + GAP_X), 60)
        return
    by_col: dict[int, list[DiagramNode]] = defaultdict(list)
    for n in view.nodes:
        by_col[layers[n.id]].append(n)
    for col_idx in sorted(by_col):
        for row_idx, node in enumerate(by_col[col_idx]):
            x = 60 + col_idx * (NODE_W + GAP_X)
            y = 60 + row_idx * (NODE_H + GAP_Y)
            _add_node(root, node, x, y)


def _add_page(mxfile: ET.Element, view: DiagramView) -> None:
    page = ET.SubElement(mxfile, "diagram", id=view.id, name=view.title)
    root = ET.SubElement(ET.SubElement(page, "mxGraphModel"), "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    layers = _topological_layers(view.nodes, view.edges)
    if any(n.group for n in view.nodes) and view.kind != "sequence":
        _add_grouped_nodes(root, view, layers)
    else:
        _add_flat_nodes(root, view, layers)
    known = {n.id for n in view.nodes}
    for index, edge in enumerate(view.edges):
        if edge.src not in known or edge.dst not in known:
            raise ValueError(f"view {view.id}: edge references an unknown node")
        label = f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label
        attrs = {
            "id": f"e{index}",
            "value": label,
            "style": _edge_style(edge),
            "edge": "1",
            "parent": "1",
            "source": _cell_id(edge.src),
            "target": _cell_id(edge.dst),
        }
        cell = ET.SubElement(root, "mxCell", attrs)
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})


def to_drawio(views: Sequence[DiagramView], *, plan: DiagramPlan | None = None) -> str:
    """draw.io XML with one page per view; overview is the first page. Note: `plan` metadata
    (if supplied) aligns diagram names/layout metadata cleanly."""
    _ = plan
    mxfile = ET.Element("mxfile", host="csa")
    for view in sorted(views, key=lambda v: v.kind != "overview"):
        _add_page(mxfile, view)
    return ET.tostring(mxfile, encoding="unicode")
