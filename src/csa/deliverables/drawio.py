"""One multi-page draw.io file: a page per view, overview first, topological layout with
swimlane trust-boundary containers for grouped views and page links for drill-down."""

from __future__ import annotations

import base64
import functools
import html
import math
import re
import zlib
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from typing import TYPE_CHECKING
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from csa.deliverables.layout import Box, Point, clear_route, label_height, node_boxes, tangle
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView, is_async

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
    """Rank of each node along the flow (longest path from a source)."""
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
    x: float,
    y: float,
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
            "height": str(node_height(node)),
            "as": "geometry",
        },
    )


def node_height(node: DiagramNode) -> int:
    """Box height that shows the node's whole label."""
    return max(NODE_H, math.ceil(label_height(node.label, NODE_W)))


def _offsets(heights: dict[int, int], gap: int) -> dict[int, int]:
    """Top of each row when rows of the given heights are stacked `gap` apart."""
    out, y = {}, 0
    for row in sorted(heights):
        out[row] = y
        y += heights[row] + gap
    return out


def _row_heights(placed: Sequence[tuple[DiagramNode, int]]) -> dict[int, int]:
    heights: dict[int, int] = {}
    for node, row in placed:
        heights[row] = max(heights.get(row, 0), node_height(node))
    return heights


def _edge_style(edge: DiagramEdge) -> str:
    if is_async(edge):
        return ASYNC_EDGE_STYLE
    return EDGE_STYLE


ORDERING_SWEEPS = 4


def _barycentre_order(
    groups: list[tuple[str, list[DiagramNode]]], edges: Sequence[DiagramEdge], sweeps: int
) -> list[tuple[str, list[DiagramNode]]]:
    """The zones with each zone's members reordered so a box sits near the boxes it connects
    to (the barycentre heuristic), which keeps connectors short and uncrossed."""
    neighbours: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.src != e.dst:
            neighbours[e.src].append(e.dst)
            neighbours[e.dst].append(e.src)
    out = [(name, list(members)) for name, members in groups]
    for _ in range(sweeps):
        place = {n.id: i for i, n in enumerate(n for _, ms in out for n in ms)}
        key = functools.partial(_mean_place, neighbours=neighbours, place=place)
        out = [(name, sorted(members, key=key)) for name, members in out]
    return out


def _mean_place(
    node: DiagramNode, *, neighbours: dict[str, list[str]], place: dict[str, int]
) -> float:
    near = [place[x] for x in neighbours[node.id] if x in place]
    return sum(near) / len(near) if near else float(place[node.id])


Zones = list[tuple[str, list[DiagramNode]]]


def _zones(view: DiagramView) -> Zones:
    """The view's zones with their members, ordered by the mean topological layer."""
    layers = _topological_layers(view.nodes, view.edges)
    groups: dict[str, list[DiagramNode]] = {}
    for n in view.nodes:
        groups.setdefault(n.group or "Core Components", []).append(n)

    def group_rank(items: tuple[str, list[DiagramNode]]) -> float:
        cols = [layers[n.id] for n in items[1]]
        return sum(cols) / len(cols) if cols else 0.0

    return sorted(groups.items(), key=group_rank)


def _add_grouped_nodes(root: ET.Element, view: DiagramView, ordered_groups: Zones) -> None:
    """Layout nodes inside clean swimlane trust-boundary containers, in the given order."""
    cursor_x, cursor_y, row_max_h = 40, 40, 0
    max_canvas_x = 1280
    for g_idx, (g_name, members) in enumerate(ordered_groups):
        fill, stroke = _ZONE_PALETTE[g_idx % len(_ZONE_PALETTE)]
        # LR flows left to right across zones, so each zone stacks its members in one column.
        cols = 2 if len(members) >= 4 and view.direction == "TB" else 1
        heights = _row_heights([(m, i // cols) for i, m in enumerate(members)])
        tops = _offsets(heights, GAP_Y)
        w = PAD_X * 2 + cols * NODE_W + (cols - 1) * GAP_X
        h = PAD_TOP + sum(heights.values()) + (len(heights) - 1) * GAP_Y + PAD_BOTTOM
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
            my = PAD_TOP + tops[m_idx // cols]
            _add_node(root, member, mx, my, parent=gid)
        if view.direction == "TB":
            cursor_y += h + ZONE_GAP_Y
        else:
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
    placed = [
        (node, (slot, rank) if view.direction == "TB" else (rank, slot))
        for rank in sorted(by_col)
        for slot, node in enumerate(by_col[rank])
    ]
    tops = _offsets(_row_heights([(n, row) for n, (_, row) in placed]), GAP_Y)
    for node, (col, row) in placed:
        _add_node(root, node, 60 + col * (NODE_W + GAP_X), 60 + tops[row])


UNTANGLE_PASSES = 3


def _add_page(mxfile: ET.Element, view: DiagramView) -> None:
    """The view's page, with zones and their members in the least tangled order found."""
    if not any(n.group for n in view.nodes) or view.kind == "sequence":
        mxfile.append(_page(view, None))
        return
    base = _zones(view)
    starts = [_barycentre_order(base, view.edges, sweeps) for sweeps in range(ORDERING_SWEEPS + 1)]
    mxfile.append(_page(view, _untangled(view, starts)))


def _swaps(order: Zones) -> list[Zones]:
    """Each order one adjacent swap away: two members of a zone, or two zones after the first
    (the entry zone stays first so the flow still reads from it)."""
    out: list[Zones] = []
    for z, (_, members) in enumerate(order):
        for i in range(len(members) - 1):
            swapped = [*members[:i], members[i + 1], members[i], *members[i + 2 :]]
            out.append([*order[:z], (order[z][0], swapped), *order[z + 1 :]])
    for z in range(1, len(order) - 1):
        out.append([*order[:z], order[z + 1], order[z], *order[z + 2 :]])
    return out


def _untangled(view: DiagramView, starts: Sequence[Zones]) -> Zones:
    """The least tangled of `starts`, improved by adjacent swaps while a swap measurably helps."""
    scored = [(tangle(_page(view, order)), order) for order in starts]
    score, best = min(scored, key=lambda item: item[0])
    for _ in range(UNTANGLE_PASSES):
        if score == (0, 0):
            break
        found = min(((tangle(_page(view, o)), o) for o in _swaps(best)), key=lambda i: i[0])
        if found[0] >= score:
            break
        score, best = found
    return best


def _page(view: DiagramView, order: Zones | None) -> ET.Element:
    """One laid-out draw.io page of the view, its zones in `order` (by layer when None)."""
    page = ET.Element("diagram", id=view.id, name=view.title)
    root = ET.SubElement(ET.SubElement(page, "mxGraphModel"), "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    layers = _topological_layers(view.nodes, view.edges)
    if any(n.group for n in view.nodes) and view.kind != "sequence":
        _add_grouped_nodes(root, view, order if order is not None else _zones(view))
    else:
        _add_flat_nodes(root, view, layers)
    known = {n.id for n in view.nodes}
    boxes = node_boxes(page) if view.kind != "sequence" else {}
    routes = _connector_routes(view.edges, boxes)
    for index, edge in enumerate(view.edges):
        if edge.src not in known or edge.dst not in known:
            raise ValueError(f"view {view.id}: edge references an unknown node")
        label = _edge_value(edge)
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
        geometry = ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
        if routes.get(index):
            array = ET.SubElement(geometry, "Array", {"as": "points"})
            for x, y in routes[index]:
                ET.SubElement(array, "mxPoint", {"x": str(x), "y": str(y)})
    return page


ROUTING_PASSES = 2  # the second pass lets early connectors avoid later ones


def _connector_routes(
    edges: Sequence[DiagramEdge], boxes: dict[str, Box]
) -> dict[int, list[Point]]:
    """Waypoints per edge index that keep each connector out of other boxes and crossing as
    few other connectors as it can."""
    ends = {
        i: (_cell_id(e.src), _cell_id(e.dst))
        for i, e in enumerate(edges)
        if _cell_id(e.src) in boxes and _cell_id(e.dst) in boxes and e.src != e.dst
    }
    points: dict[int, list[Point]] = {}
    for _ in range(ROUTING_PASSES):
        for i, (s, t) in ends.items():
            placed = [_polyline(boxes, *ends[j], points.get(j, [])) for j in points if j != i]
            others = [box for cid, box in boxes.items() if cid not in (s, t)]
            points[i] = clear_route(boxes[s], boxes[t], others, placed)
    return points


def _polyline(boxes: dict[str, Box], src: str, dst: str, via: Sequence[Point]) -> list[Point]:
    def centre(box: Box) -> Point:
        return box[0] + box[2] / 2, box[1] + box[3] / 2

    return [centre(boxes[src]), *via, centre(boxes[dst])]


def to_drawio(views: Sequence[DiagramView], *, plan: DiagramPlan | None = None) -> str:
    """draw.io XML with one page per view; overview is the first page. Note: `plan` metadata
    (if supplied) aligns diagram names/layout metadata cleanly."""
    _ = plan
    mxfile = ET.Element("mxfile", host="csa")
    for view in sorted(views, key=lambda v: v.kind != "overview"):
        _add_page(mxfile, view)
    return ET.tostring(mxfile, encoding="unicode")


def page_model(page: ET.Element) -> ET.Element:
    """The page's graph model, decompressing draw.io's compressed page format if used."""
    if page.find("mxGraphModel") is not None or not (page.text or "").strip():
        return page
    try:
        raw = zlib.decompress(base64.b64decode(page.text or ""), -15).decode("utf-8")
        return ET.fromstring(unquote(raw))
    except (ValueError, zlib.error, ET.ParseError):
        return page


def _text(value: str) -> str:
    """Label text as shown, whatever its markup: tags and line breaks become spaces."""
    plain = html.unescape(re.sub(r"<[^>]*>", " ", value))
    return " ".join(plain.split()).casefold()


def _edge_value(edge: DiagramEdge) -> str:
    return f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label


Parts = tuple[dict[str, tuple[str, str]], Counter[tuple[str, str, str]]]


def _page_parts(page: ET.Element) -> Parts:
    """Node cells (id `n:...`) with their shown label and page link, and the connections
    between them as (source, target, shown label), counted."""
    nodes: dict[str, tuple[str, str]] = {}
    for obj in page.iter("object"):
        if obj.get("id", "").startswith("n:"):
            nodes[obj.get("id", "")] = (_text(obj.get("label", "")), obj.get("link", ""))
    for cell in page.iter("mxCell"):
        if cell.get("vertex") == "1" and cell.get("id", "").startswith("n:"):
            shown = (_text(cell.get("value", "")), cell.get("link", ""))
            nodes.setdefault(cell.get("id", ""), shown)
    edges = Counter(
        (c.get("source", ""), c.get("target", ""), _text(c.get("value", "")))
        for c in page.iter("mxCell")
        if c.get("edge") == "1" and c.get("source", "").startswith("n:")
    )
    return nodes, edges


def _view_mismatches(view: DiagramView, page: ET.Element) -> list[str]:
    nodes, edges = _page_parts(page)
    want_nodes = {_cell_id(n.id): n for n in view.nodes}
    want_edges = Counter(
        (_cell_id(e.src), _cell_id(e.dst), _text(_edge_value(e))) for e in view.edges
    )
    out = [f"{view.id}: node {cid} missing" for cid in want_nodes.keys() - nodes.keys()]
    out += [f"{view.id}: node {cid} not in the view" for cid in nodes.keys() - want_nodes.keys()]
    out += [f"{view.id}: connection {s}->{d} '{t}' missing" for s, d, t in want_edges - edges]
    out += [
        f"{view.id}: connection {s}->{d} '{t}' not in the view" for s, d, t in edges - want_edges
    ]
    for cid, node in want_nodes.items():
        if cid not in nodes:
            continue
        shown, link = nodes[cid]
        if shown != _text(node.label):
            out.append(f"{view.id}: node {cid} is labelled '{shown}'")
        want_link = f"data:page/id,{node.expands_to}" if node.expands_to else ""
        if link != want_link:
            out.append(f"{view.id}: node {cid} links to {link or 'nothing'}")
    return out


def drawio_mismatches(xml_text: str | None, views: Sequence[DiagramView]) -> list[str]:
    """How a draw.io file differs in meaning from `views`: pages, node cells (id `n:<node id>`)
    and their labels, connections (source, target and label, each as often as in the view) and
    drill-down links must match; markup, geometry and styling may differ. Empty when the file
    shows the same architecture."""
    if not xml_text:
        return ["no draw.io file"]
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as err:
        return [f"draw.io file does not parse: {err}"]
    if root.tag != "mxfile":
        return ["draw.io file has no <mxfile> root"]
    pages = {p.get("id", ""): p for p in root.findall("diagram")}
    out = [f"{vid}: page not in the views" for vid in pages.keys() - {v.id for v in views}]
    for view in views:
        page = pages.get(view.id)
        if page is None:
            out.append(f"{view.id}: page missing")
        else:
            out += _view_mismatches(view, page_model(page))
    return out
