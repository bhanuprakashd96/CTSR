"""Mermaid source for one diagram view: sequenceDiagram for sequence views, flowchart LR
otherwise."""

from __future__ import annotations

import hashlib
import re

from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView, is_async

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def view_stem(view_id: str) -> str:
    """File-name stem for a view's artifacts (`.mmd`, `.png`, `.svg`). Distinct ids always get
    distinct stems: an id that needs characters replaced also gets a short digest of itself."""
    safe = _UNSAFE.sub("_", view_id)
    if safe == view_id:
        return safe
    return f"{safe}-{hashlib.sha256(view_id.encode()).hexdigest()[:8]}"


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
        arrow = "-)" if is_async(edge) else "->>"
        suffix = f": {_text(text)}" if text else ": call"
        lines.append(f"    {ids[edge.src]}{arrow}{ids[edge.dst]}{suffix}")
    return "\n".join(lines) + "\n"


def to_mermaid(view: DiagramView) -> str:
    """Render `sequence` views as Mermaid `sequenceDiagram` and structural views as
    `flowchart` in the view's direction (with `subgraph` boundaries when nodes specify `group`)."""
    ids = {n.id: f"n{i}" for i, n in enumerate(view.nodes)}
    _validate_edges(view, ids)
    if view.kind == "sequence":
        return _to_sequence(view, ids)
    lines = [f"%% {_text(view.title)}", f"flowchart {view.direction}"]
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
        line = "-.->" if is_async(edge) else "-->"
        arrow = f"{line}|{_text(text)}|" if text else line
        lines.append(f"    {ids[edge.src]} {arrow} {ids[edge.dst]}")
    return "\n".join(lines) + "\n"
