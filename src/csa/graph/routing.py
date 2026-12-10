"""Stage order and the earliest stage a refinement must restart from."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from csa.cloud.profiles import DESIGNABLE_CLOUDS
from csa.graph.state import ConstraintDelta, DesignState, RefinementKind
from csa.schemas.cloud import DEFAULT_CLOUD, Cloud

STAGES = (
    "framing",
    "ideation",
    "feasibility",
    "cloud_design",
    "cost_review",
    "review_board",
    "external_review",
    "planning",
    "composer",
)

# What each stage writes, as the value that clears it. Review and gate state is cleared by
# `refine_reset`; the gates' own decisions (exceptions, budget decision) outlive a re-run.
# Ideation is absent: it rewrites its outputs whenever it runs, and emptied approaches with no
# approach record mean "build only" (see ideation `_is_build_only`).
STAGE_OUTPUTS: dict[str, dict[str, Any]] = {
    "feasibility": {"feasibility_records": [], "complexity": None},
    "cloud_design": {"design": None, "outline": None},
    "cost_review": {"cost": None, "pillar_review": []},
    "planning": {"plan": None},
    "composer": {"package_path": None, "manifest": None},
}


def outputs_after(stage: str, *, keep_design: bool = True) -> dict[str, Any]:
    """State update clearing what every stage after `stage` wrote, so a run that re-enters at
    `stage` never carries a later stage's stale output. The design is kept by default: the
    design stage revises it rather than starting over."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    later = STAGES[STAGES.index(stage) + 1 :]
    cleared = {k: v for s in later for k, v in STAGE_OUTPUTS.get(s, {}).items()}
    if keep_design:
        cleared.pop("design", None)
    return cleared


_FRAMING_DELTAS = frozenset({"regions_residency", "compliance"})
_FIXED_START: dict[str, str | None] = {
    "question": None,
    "component_challenge": None,
    "component_override": "cloud_design",
    "continue_after_buy": "feasibility",
    "requirement_change": "framing",
    "start_next_project": "framing",
}


def start_stage_for(kind: RefinementKind, delta: ConstraintDelta | None = None) -> str | None:
    """Earliest stage a refinement re-runs from; None when it is answered from the records."""
    if kind == "constraint_change":
        if delta is None:
            raise ValueError("constraint_change requires a ConstraintDelta")
        return "framing" if delta.kind in _FRAMING_DELTAS else "cloud_design"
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


_CLOUD_NAMES: dict[Cloud, str] = {"gcp": "GCP", "aws": "AWS", "azure": "Azure"}
_THREE_CLOUD_TAIL = "(three-cloud mode arrives in Stage 3)"


def select_cloud(named: Sequence[str]) -> Cloud:
    """First named cloud that has a profile; GCP when none qualifies."""
    return next((c for c in named if c in DESIGNABLE_CLOUDS), DEFAULT_CLOUD)


def cloud_note(named: Sequence[str]) -> str | None:
    """Visible note when the cloud picked is not simply the one cloud the requester named."""
    chosen = select_cloud(named)
    label = _CLOUD_NAMES[chosen]
    if not named:
        return f"No cloud was named; this is a GCP design {_THREE_CLOUD_TAIL}."
    if len(named) == 1:
        return None
    names = ", ".join(_CLOUD_NAMES[c] for c in named)  # type: ignore[index]
    article = "an" if label[0] in "AEIOU" else "a"
    return (
        f"You named {names}; Stage 2 designs one cloud per run, "
        f"so this is {article} {label} design {_THREE_CLOUD_TAIL}."
    )
