"""Readability of a delivered draw.io file, measured on its actual geometry: boxes that overlap,
labels that overflow their box, connectors that run through other boxes, and crossings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from xml.etree import ElementTree as ET

from csa.schemas.diagram import DiagramView

MAX_VIEW_NODES = 20
MAX_LABEL_CHARS = 60
CROSSINGS_PER_EDGE = 0.25
MIN_CROSSINGS_ALLOWED = 2
CHAR_W = 6.6  # average glyph width of draw.io's default 12 px font
LINE_H = 15.0
TEXT_PAD = 10.0

Box = tuple[float, float, float, float]
Point = tuple[float, float]


def label_lines(label: str, width: float) -> int:
    """Lines a label wraps to inside a box `width` wide."""
    per_line = max(1, int((width - TEXT_PAD) / CHAR_W))
    return sum(max(1, math.ceil(len(part) / per_line)) for part in label.splitlines() or [""])


def label_height(label: str, width: float) -> float:
    """Height a box `width` wide needs to show `label` in full."""
    return label_lines(label, width) * LINE_H + TEXT_PAD * 2


def _cells(page: ET.Element) -> dict[str, tuple[ET.Element, str]]:
    """Vertex cells by id, with the label they show (an `<object>` holds its own label)."""
    out: dict[str, tuple[ET.Element, str]] = {}
    for obj in page.iter("object"):
        cell = obj.find("mxCell")
        if cell is not None:
            out[obj.get("id", "")] = (cell, obj.get("label", ""))
    for cell in page.iter("mxCell"):
        if cell.get("vertex") == "1" and cell.get("id"):
            out.setdefault(cell.get("id", ""), (cell, cell.get("value", "")))
    return out


def _boxes(page: ET.Element) -> tuple[dict[str, Box], dict[str, str]]:
    """Absolute boxes of a page's vertices and the label of each diagram node (`n:` cells)."""
    local: dict[str, tuple[Box, str]] = {}
    labels: dict[str, str] = {}
    for cid, (cell, label) in _cells(page).items():
        geo = cell.find("mxGeometry")
        if geo is None:
            continue
        box = tuple(float(geo.get(k, "0")) for k in ("x", "y", "width", "height"))
        local[cid] = (box, cell.get("parent", "1"))  # type: ignore[assignment]
        if cid.startswith("n:"):
            labels[cid] = label

    def absolute(cid: str, depth: int = 0) -> Box:
        (x, y, w, h), parent = local[cid]
        if parent in local and depth < len(local):
            px, py, _, _ = absolute(parent, depth + 1)
            return x + px, y + py, w, h
        return x, y, w, h

    return {cid: absolute(cid) for cid in local}, labels


def node_boxes(page: ET.Element) -> dict[str, Box]:
    """Absolute boxes of a page's diagram nodes (`n:` cells), zones excluded."""
    boxes, labels = _boxes(page)
    return {cid: boxes[cid] for cid in labels}


def _centre(box: Box) -> Point:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def _crosses(a: tuple[Point, Point], b: tuple[Point, Point]) -> bool:
    """Whether two segments properly intersect (touching at a shared end does not count)."""

    def turn(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    (p1, p2), (p3, p4) = a, b
    if {p1, p2} & {p3, p4}:
        return False
    d1, d2 = turn(p3, p4, p1), turn(p3, p4, p2)
    d3, d4 = turn(p1, p2, p3), turn(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _through(seg: tuple[Point, Point], box: Box) -> bool:
    """Whether a segment passes through the inside of a box (Liang-Barsky clipping)."""
    (x0, y0), (x1, y1) = seg
    dx, dy = x1 - x0, y1 - y0
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, x0 - box[0]), (dx, box[0] + box[2] - x0),
                 (-dy, y0 - box[1]), (dy, box[1] + box[3] - y0)):  # fmt: skip
        if p == 0:
            if q <= 0:
                return False
            continue
        t = q / p
        if p < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo >= hi:
            return False
    return True


def _shrunk(box: Box, margin: float = 4.0) -> Box:
    return box[0] + margin, box[1] + margin, box[2] - 2 * margin, box[3] - 2 * margin


Route = tuple[str, str, list[Point]]


def _waypoints(edge: ET.Element, origin: Point) -> list[Point]:
    """An edge's explicit route points, made absolute from its parent's `origin`."""
    points = edge.find("mxGeometry/Array[@as='points']")
    if points is None:
        return []
    return [
        (float(p.get("x", "0")) + origin[0], float(p.get("y", "0")) + origin[1])
        for p in points.iter("mxPoint")
    ]


def _routes(page: ET.Element, boxes: dict[str, Box]) -> list[Route]:
    """Each connector between two boxes as the polyline it is drawn along: from the source
    centre through its waypoints to the target centre."""
    out: list[Route] = []
    for e in page.iter("mxCell"):
        s, t = e.get("source", ""), e.get("target", "")
        if e.get("edge") != "1" or s not in boxes or t not in boxes or s == t:
            continue
        parent = boxes.get(e.get("parent", ""))
        origin = (parent[0], parent[1]) if parent else (0.0, 0.0)
        out.append((s, t, [_centre(boxes[s]), *_waypoints(e, origin), _centre(boxes[t])]))
    return out


def _segments(points: Sequence[Point]) -> list[tuple[Point, Point]]:
    return list(zip(points, points[1:], strict=False))


def _crossings(routes: Sequence[Route]) -> int:
    paths = [_segments(points) for _, _, points in routes]
    return sum(
        _crosses(a, b)
        for i, path in enumerate(paths)
        for other in paths[i + 1 :]
        for a in path
        for b in other
    )


ROUTE_GAP = 16.0  # how far a rerouted connector runs outside the boxes it passes


def clear_route(
    src: Box, dst: Box, obstacles: Sequence[Box], placed: Sequence[Sequence[Point]] = ()
) -> list[Point]:
    """Waypoints for a connector from `src` to `dst` that runs through none of `obstacles`:
    the straight line or a one- or two-bend route along a free channel beside the boxes
    (three bends when nothing simpler is clear), whichever crosses the fewest `placed`
    connectors, shortest first.
    Empty when no such route exists."""
    a, b = _centre(src), _centre(dst)
    inner = [_shrunk(o) for o in obstacles]

    def clear(points: Sequence[Point]) -> bool:
        return not any(_through(seg, o) for seg in _segments([a, *points, b]) for o in inner)

    every = (*obstacles, src, dst)
    xs = {v for o in every for v in (o[0] - ROUTE_GAP, o[0] + o[2] + ROUTE_GAP)}
    ys = {v for o in every for v in (o[1] - ROUTE_GAP, o[1] + o[3] + ROUTE_GAP)}
    candidates: list[list[Point]] = [[], [(a[0], b[1])], [(b[0], a[1])]]
    candidates += [[(x, a[1]), (x, b[1])] for x in sorted(xs)]
    candidates += [[(a[0], y), (b[0], y)] for y in sorted(ys)]
    others = [seg for route in placed for seg in _segments(route)]

    def cost(points: Sequence[Point]) -> tuple[int, float]:
        path = _segments([a, *points, b])
        return sum(_crosses(s, o) for s in path for o in others), _length([a, *points, b])

    routes = [c for c in candidates if clear(c)]
    if not routes:  # boxed in on both axes: out along one channel, across, in along another
        routes = [
            c
            for x in sorted(xs)
            for y in sorted(ys)
            for c in ([(x, a[1]), (x, y), (b[0], y)], [(a[0], y), (x, y), (x, b[1])])
            if clear(c)
        ]
    return min(routes, key=cost) if routes else []


def _length(points: Sequence[Point]) -> float:
    return sum(math.dist(p, q) for p, q in _segments(points))


def tangle(page: ET.Element) -> tuple[int, int]:
    """How tangled a page's connectors are: connector-through-box passes, then crossings."""
    boxes, labels = _boxes(page)
    routes = _routes(page, boxes)
    through = sum(
        1
        for s, t, points in routes
        for n in labels
        if n not in (s, t) and any(_through(seg, _shrunk(boxes[n])) for seg in _segments(points))
    )
    return through, _crossings(routes)


def page_defects(view_id: str, page: ET.Element, sequence: bool) -> list[str]:
    """Layout defects of one draw.io page."""
    boxes, labels = _boxes(page)
    nodes = sorted(labels)
    out = [
        f"{view_id}: nodes {a} and {b} overlap"
        for i, a in enumerate(nodes)
        for b in nodes[i + 1 :]
        if _overlap(boxes[a], boxes[b])
    ]
    out += [
        f"{view_id}: label of {n} overflows its box"
        for n in nodes
        if not sequence and label_height(labels[n], boxes[n][2]) > boxes[n][3] + 1
    ]
    if sequence:
        return out
    routes = _routes(page, boxes)
    for s, t, points in routes:
        out += [
            f"{view_id}: connector {s}->{t} runs through {n}"
            for n in nodes
            if n not in (s, t)
            and any(_through(seg, _shrunk(boxes[n])) for seg in _segments(points))
        ]
    crossings = _crossings(routes)
    allowed = max(MIN_CROSSINGS_ALLOWED, CROSSINGS_PER_EDGE * len(routes))
    if crossings > allowed:
        out.append(f"{view_id}: {crossings} edge crossings for {len(routes)} edges")
    return out


def readability_defects(views: Sequence[DiagramView], drawio_xml: str) -> list[str]:
    """Each view can be read at a glance: at most `MAX_VIEW_NODES` nodes, labels of at most
    `MAX_LABEL_CHARS`, and a clean layout in the delivered draw.io file."""
    from csa.deliverables.drawio import page_model  # drawio imports this module

    out: list[str] = []
    for view in views:
        if len(view.nodes) > MAX_VIEW_NODES:
            out.append(f"{view.id}: {len(view.nodes)} nodes; split views over {MAX_VIEW_NODES}")
        out += [
            f"{view.id}/{n.id}: label is {len(n.label)} chars (max {MAX_LABEL_CHARS})"
            for n in view.nodes
            if len(n.label) > MAX_LABEL_CHARS
        ]
    pages = {p.get("id"): page_model(p) for p in ET.fromstring(drawio_xml).iter("diagram")}
    for view in views:
        if (page := pages.get(view.id)) is not None:
            out += page_defects(view.id, page, view.kind == "sequence")
    return out
