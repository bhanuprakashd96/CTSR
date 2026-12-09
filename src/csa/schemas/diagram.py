"""Diagram views: nodes map to decision records, edges are connections."""

from __future__ import annotations

from typing import Literal

from csa.schemas.base import Frozen


class DiagramNode(Frozen):
    id: str
    label: str
    record_ids: list[str]
    expands_to: str | None = None
    external: bool = False
    group: str | None = None


class DiagramEdge(Frozen):
    src: str
    dst: str
    label: str
    protocol: str | None = None


ASYNC_PROTOCOLS = frozenset(
    {"async", "pubsub", "event", "sqs", "sns", "kafka", "servicebus", "eventhub"}
)


def is_async(edge: DiagramEdge) -> bool:
    """Whether an edge is asynchronous: every format draws such an edge dashed."""
    proto = (edge.protocol or "").lower()
    return any(p in proto for p in ASYNC_PROTOCOLS) or "async" in edge.label.lower()


class DiagramView(Frozen):
    id: str
    title: str
    kind: Literal["context", "overview", "flow", "deployment", "security", "sequence", "program"]
    c4_level: Literal["L1", "L2", "L3"] | None = None
    purpose: str = ""
    direction: Literal["LR", "TB"] = "LR"
    nodes: list[DiagramNode]
    edges: list[DiagramEdge]
