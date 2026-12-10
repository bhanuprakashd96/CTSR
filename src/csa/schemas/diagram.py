"""Diagram views: nodes map to decision records, edges are connections."""

from __future__ import annotations

import re
from typing import Literal

from csa.schemas.base import Frozen

# Nodes in this group only link to a detail view: navigation, not a part of the system.
NAVIGATION_GROUP = "Architecture Views"


class DiagramNode(Frozen):
    id: str
    label: str
    record_ids: list[str]
    expands_to: str | None = None
    external: bool = False
    group: str | None = None


def is_navigation(node: DiagramNode) -> bool:
    return node.group == NAVIGATION_GROUP and node.expands_to is not None


class DiagramEdge(Frozen):
    src: str
    dst: str
    label: str
    protocol: str | None = None


ASYNC_PROTOCOLS = frozenset(
    {"async", "pubsub", "event", "queue", "sqs", "sns", "kafka", "servicebus", "eventhub"}
)


def is_async(edge: DiagramEdge) -> bool:
    """Whether an edge is asynchronous: every format draws such an edge dashed. Protocols are
    compared without punctuation, so `Pub/Sub` and `pub-sub` read as `pubsub`."""
    proto = re.sub(r"[^a-z0-9]", "", (edge.protocol or "").lower())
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
