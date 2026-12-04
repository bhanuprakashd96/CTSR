"""Mermaid flowchart source for one diagram view."""

from __future__ import annotations

import re

from csa.schemas.diagram import DiagramView

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def view_stem(view_id: str) -> str:
    """File-name stem for a view's artifacts (`.mmd`, `.png`, `.svg`)."""
    return _UNSAFE.sub("_", view_id)


def _text(value: str) -> str:
    return value.replace('"', "#quot;").replace("|", "/").replace("\n", " ")


def to_mermaid(view: DiagramView) -> str:
    """A `flowchart LR`: external actors are stadium shapes, nodes that expand into another
    view are subroutine shapes. Node ids are positional so any view id is safe."""
    ids = {n.id: f"n{i}" for i, n in enumerate(view.nodes)}
    lines = [f"%% {_text(view.title)}", "flowchart LR"]
    for node in view.nodes:
        label = f'"{_text(node.label)}"'
        if node.external:
            lines.append(f"    {ids[node.id]}([{label}])")
        elif node.expands_to:
            lines.append(f"    {ids[node.id]}[[{label}]]")
        else:
            lines.append(f"    {ids[node.id]}[{label}]")
    for edge in view.edges:
        for end in (edge.src, edge.dst):
            if end not in ids:
                raise ValueError(f"view {view.id}: edge references unknown node {end!r}")
        text = " ".join(p for p in (edge.label, f"({edge.protocol})" if edge.protocol else "") if p)
        arrow = f"-->|{_text(text)}|" if text else "-->"
        lines.append(f"    {ids[edge.src]} {arrow} {ids[edge.dst]}")
    return "\n".join(lines) + "\n"
