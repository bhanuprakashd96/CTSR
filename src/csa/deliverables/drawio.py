"""One multi-page draw.io file: a page per view, overview first, nodes that expand into
another view carry a page link."""

from __future__ import annotations

import math
from collections.abc import Sequence
from xml.etree import ElementTree as ET

from csa.schemas.diagram import DiagramNode, DiagramView

NODE_W, NODE_H, GAP = 180, 70, 60
EDGE_STYLE = "edgeStyle=orthogonalEdgeStyle;rounded=1;endArrow=block;html=1;"


def _cell_id(node_id: str) -> str:
    """Prefixed so a node id can never collide with draw.io's reserved cells `0` and `1`."""
    return f"n:{node_id}"


def _node_style(node: DiagramNode) -> str:
    if node.external:
        return "ellipse;whiteSpace=wrap;html=1;fillColor=#f5f5f5;"
    fill = "#dae8fc" if node.expands_to else "#ffffff"
    return f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};"


def _add_node(root: ET.Element, node: DiagramNode, index: int, columns: int) -> None:
    attrs = {"id": _cell_id(node.id), "label": node.label}
    if node.expands_to:
        attrs["link"] = f"data:page/id,{node.expands_to}"
    wrapper = ET.SubElement(root, "object", attrs)
    cell = ET.SubElement(
        wrapper, "mxCell", {"style": _node_style(node), "vertex": "1", "parent": "1"}
    )
    ET.SubElement(
        cell,
        "mxGeometry",
        {
            "x": str(GAP + index % columns * (NODE_W + GAP)),
            "y": str(GAP + index // columns * (NODE_H + GAP)),
            "width": str(NODE_W),
            "height": str(NODE_H),
            "as": "geometry",
        },
    )


def _add_page(mxfile: ET.Element, view: DiagramView) -> None:
    page = ET.SubElement(mxfile, "diagram", id=view.id, name=view.title)
    root = ET.SubElement(ET.SubElement(page, "mxGraphModel"), "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    columns = max(1, math.ceil(math.sqrt(len(view.nodes))))
    for index, node in enumerate(view.nodes):
        _add_node(root, node, index, columns)
    known = {n.id for n in view.nodes}
    for index, edge in enumerate(view.edges):
        if edge.src not in known or edge.dst not in known:
            raise ValueError(f"view {view.id}: edge references an unknown node")
        label = f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label
        attrs = {
            "id": f"e{index}",
            "value": label,
            "style": EDGE_STYLE,
            "edge": "1",
            "parent": "1",
            "source": _cell_id(edge.src),
            "target": _cell_id(edge.dst),
        }
        cell = ET.SubElement(root, "mxCell", attrs)
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})


def to_drawio(views: Sequence[DiagramView]) -> str:
    """draw.io XML with one page per view; the overview is the first page."""
    mxfile = ET.Element("mxfile", host="csa")
    for view in sorted(views, key=lambda v: v.kind != "overview"):
        _add_page(mxfile, view)
    return ET.tostring(mxfile, encoding="unicode")
