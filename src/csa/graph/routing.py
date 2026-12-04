"""Stage order and the earliest stage a refinement must restart from."""

from __future__ import annotations

from collections.abc import Sequence

from csa.graph.state import ConstraintDelta, DesignState, RefinementKind

STAGES = (
    "framing",
    "ideation",
    "feasibility",
    "gcp_design",
    "cost_review",
    "review_board",
    "external_review",
    "planning",
    "composer",
)

_FRAMING_DELTAS = frozenset({"regions_residency", "compliance"})
_FIXED_START: dict[str, str | None] = {
    "question": None,
    "component_challenge": None,
    "component_override": "gcp_design",
    "continue_after_buy": "feasibility",
    "requirement_change": "framing",
    "start_next_project": "framing",
}


def start_stage_for(kind: RefinementKind, delta: ConstraintDelta | None = None) -> str | None:
    """Earliest stage a refinement re-runs from; None when it is answered from the records."""
    if kind == "constraint_change":
        if delta is None:
            raise ValueError("constraint_change requires a ConstraintDelta")
        return "framing" if delta.kind in _FRAMING_DELTAS else "gcp_design"
    if kind in _FIXED_START:
        return _FIXED_START[kind]
    raise ValueError(f"{kind!r} is not routed through stages (the CLI handles fork)")


def next_stage(current: str, state: DesignState) -> str:
    """Canonical successor of `current`; ideation jumps to composer on buy / don't-build."""
    if current not in STAGES:
        raise ValueError(f"unknown stage {current!r}")
    if current == "composer":
        raise ValueError("composer is the last stage")
    if current == "ideation" and state.get("stop_after_ideation"):
        return "composer"
    return STAGES[STAGES.index(current) + 1]


def cloud_note(named_clouds: Sequence[str]) -> str | None:
    """Visible note when the requirement doesn't ask for GCP only (Stage 1 designs GCP)."""
    if not named_clouds:
        return "No cloud was named; this is a GCP design (Stage 1 supports GCP only)."
    others = [c for c in named_clouds if c != "gcp"]
    if not others:
        return None
    named = ", ".join(c.upper() if c == "aws" else c.capitalize() for c in others)
    return f"You named {named}; Stage 1 supports GCP only, so this is a GCP design."
