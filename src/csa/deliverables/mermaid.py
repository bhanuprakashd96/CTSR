"""Mermaid source for one diagram view: sequenceDiagram for sequence views, flowchart LR
otherwise."""

from __future__ import annotations

import re

from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
_ASYNC_MARKERS = ("async", "pub/sub", "pubsub", "event", "queue", "response", "callback", "notify")


def view_stem(view_id: str) -> str:
    """File-name stem for a view's artifacts (`.mmd`, `.png`, `.svg`)."""
    return _UNSAFE.sub("_", view_id)


def _text(value: str) -> str:
    return value.replace('"', "#quot;").replace("|", "/").replace("\n", " ")


def _edge_text(edge: DiagramEdge) -> str:
    return " ".join(p for p in (edge.label, f"({edge.protocol})" if edge.protocol else "") if p)


def _validate_edges(view: DiagramView, ids: dict[str, str]) -> None:
    for edge in view.edges:
        for end in (edge.src, edge.dst):
            if end not in ids:
                raise ValueError(f"view {view.id}: edge references unknown node {end!r}")


def _node_line(node: DiagramNode, safe_id: str, indent: str = "    ") -> str:
    label = f'"{_text(node.label)}"'
    if node.external:
        return f"{indent}{safe_id}([{label}])"
    if node.expands_to:
        return f"{indent}{safe_id}[[{label}]]"
    return f"{indent}{safe_id}[{label}]"


def _to_sequence(view: DiagramView, ids: dict[str, str]) -> str:
    lines = [f"%% {_text(view.title)}", "sequenceDiagram"]
    for node in view.nodes:
        kind = "actor" if node.external else "participant"
        lines.append(f'    {kind} {ids[node.id]} as "{_text(node.label)}"')
    for edge in view.edges:
        text = _edge_text(edge)
        lowered = text.lower()
        arrow = "-->>" if any(m in lowered for m in _ASYNC_MARKERS) else "->>"
        suffix = f": {_text(text)}" if text else ": call"
        lines.append(f"    {ids[edge.src]}{arrow}{ids[edge.dst]}{suffix}")
    return "\n".join(lines) + "\n"


def to_mermaid(view: DiagramView) -> str:
    """Render `sequence` views as Mermaid `sequenceDiagram` and structural views as
    `flowchart LR` (with `subgraph` boundaries when nodes specify `group`)."""
    ids = {n.id: f"n{i}" for i, n in enumerate(view.nodes)}
    _validate_edges(view, ids)
    if view.kind == "sequence":
        return _to_sequence(view, ids)
    lines = [f"%% {_text(view.title)}", "flowchart LR"]
    grouped: dict[str, list[DiagramNode]] = {}
    ungrouped: list[DiagramNode] = []
    for node in view.nodes:
        if node.group:
            grouped.setdefault(node.group, []).append(node)
        else:
            ungrouped.append(node)
    for node in ungrouped:
        lines.append(_node_line(node, ids[node.id]))
    for idx, (group_name, members) in enumerate(grouped.items()):
        lines.append(f'    subgraph g{idx}["{_text(group_name)}"]')
        for node in members:
            lines.append(_node_line(node, ids[node.id], indent="        "))
        lines.append("    end")
    for edge in view.edges:
        text = _edge_text(edge)
        arrow = f"-->|{_text(text)}|" if text else "-->"
        lines.append(f"    {ids[edge.src]} {arrow} {ids[edge.dst]}")
    return "\n".join(lines) + "\n"
