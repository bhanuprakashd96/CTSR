"""Ideation: 2-4 fundamentally different approaches, one chosen and defended."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from csa.context import RunContext
from csa.graph.routing import outputs_after
from csa.graph.state import DesignState
from csa.schemas.base import Frozen
from csa.schemas.brief import Approach
from csa.schemas.decision import DecisionRecord
from csa.stages.grounded import as_notes, requirement_lines, run_grounded, with_stage

ROLE = "ideation"
STOPPING_KINDS = ("buy", "dont_build")
BUILD_ONLY = "Propose build approaches only; the architect asked to continue past buy/dont_build."


class IdeationOutput(Frozen):
    approaches: list[Approach] = Field(min_length=2, max_length=4)
    approach_record: DecisionRecord


def _chosen(out: IdeationOutput) -> Approach | None:
    name = out.approach_record.chosen.strip().lower()
    return next((a for a in out.approaches if a.name.strip().lower() == name), None)


def _is_build_only(state: DesignState) -> bool:
    """Set by `continue_after_buy` when no build approach survived: approaches emptied and the
    approach record cleared, which never happens on a first run."""
    return "approaches" in state and not state.get("approach_record")


def _defects(build_only: bool) -> Any:
    def check(out: IdeationOutput) -> list[str]:
        rid = out.approach_record.id
        chosen = _chosen(out)
        if chosen is None:
            return [
                f"{rid}: chosen {out.approach_record.chosen!r} does not name one of the approaches"
            ]
        if build_only and chosen.kind != "build":
            return [f"{rid}: the chosen approach must be a build approach"]
        return []

    return check


def _user_prompt(state: DesignState, build_only: bool) -> str:
    parts = [
        f"## Requirement brief\n{state['brief'].model_dump_json(exclude_defaults=True)}",
        f"## Registered requirements\n{requirement_lines(state)}",
    ]
    if build_only:
        parts.append(BUILD_ONLY)
    return "\n\n".join(parts)


async def ideation_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    build_only = _is_build_only(state)
    out, left = await run_grounded(
        ctx,
        state,
        role=ROLE,
        user=_user_prompt(state, build_only),
        schema=IdeationOutput,
        records_of=lambda o: [o.approach_record],
        extra_defects=_defects(build_only),
    )
    chosen = _chosen(out)
    stop = chosen is not None and chosen.kind in STOPPING_KINDS
    notes = as_notes(ROLE, left)
    if stop and chosen:
        notes.append(
            f"Ideation recommends {chosen.kind} instead of a cloud design: {chosen.name}. "
            "Ask to continue if you still want a build design."
        )
    update: dict[str, Any] = {
        **(outputs_after(ROLE, keep_design=False) if stop else {}),
        "approaches": out.approaches,
        "approach_record": with_stage(out.approach_record, ROLE),
        "stop_after_ideation": stop,
    }
    if notes:
        update["stage_notes"] = notes
    return update
