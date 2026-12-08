"""Feasibility and right-sizing: the complexity class and the managed-versus-OSS records."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from csa.context import RunContext
from csa.graph.state import DesignState, effective_profile
from csa.schemas.base import Frozen
from csa.schemas.brief import ComplexityClass
from csa.schemas.decision import DecisionRecord
from csa.stages.cost_review import _accepts_overrun
from csa.stages.grounded import (
    as_notes,
    duplicate_ids,
    requirement_lines,
    run_grounded,
    with_stage,
)

ROLE = "feasibility"


class FeasibilityOutput(Frozen):
    """`records[0]` is the complexity record: its `chosen` is the class and its `why` the
    criteria."""

    complexity: ComplexityClass
    records: list[DecisionRecord] = Field(min_length=1)
    budget_conflict_reason: str | None = None
    estimated_monthly_usd: float | None = None
    cheapest_viable_description: str | None = None


def _defects(out: FeasibilityOutput) -> list[str]:
    found = duplicate_ids(out.records)
    first = out.records[0]
    if first.chosen.strip().lower() != out.complexity:
        found.append(f"{first.id}: the first record must name the class {out.complexity!r}")
    found += [
        f"{r.id}: OSS pick has no oss evidence"
        for r in out.records
        if r.provider == "oss" and not r.not_needed and all(e.kind != "oss" for e in r.evidence)
    ]
    return found


def _user_prompt(state: DesignState) -> str:
    parts = [
        f"## Requirement brief\n{state['brief'].model_dump_json(exclude_defaults=True)}",
        f"## Registered requirements\n{requirement_lines(state)}",
    ]
    if (budget := effective_profile(state).budget_monthly_usd) is not None:
        parts.append(f"## Monthly budget ceiling (USD)\n{budget:,.2f}")
    if approach := state.get("approach_record"):
        parts.append(f"## Selected approach\n{approach.model_dump_json(exclude_defaults=True)}")
    return "\n\n".join(parts)


async def feasibility_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    out, left = await run_grounded(
        ctx,
        state,
        role=ROLE,
        user=_user_prompt(state),
        schema=FeasibilityOutput,
        records_of=lambda o: o.records,
        extra_defects=_defects,
    )
    update: dict[str, Any] = {
        "complexity": out.complexity,
        "feasibility_records": [with_stage(r, ROLE) for r in out.records],
        "budget_conflict": None,
    }
    budget = effective_profile(state).budget_monthly_usd
    over_budget = (
        budget is not None
        and out.estimated_monthly_usd is not None
        and out.estimated_monthly_usd > budget
    )
    if out.budget_conflict_reason or over_budget:
        gap = (
            round(out.estimated_monthly_usd - budget, 2)
            if budget is not None and out.estimated_monthly_usd is not None
            else 0.0
        )
        if not _accepts_overrun(state.get("budget_decision"), gap):
            reason = (
                out.budget_conflict_reason
                or "feasibility unit economics exceed the monthly budget ceiling"
            )
            update["budget_conflict"] = {
                "origin": ROLE,
                "reason": reason,
                "gap_usd": max(gap, 0.0),
                "estimated_monthly_usd": out.estimated_monthly_usd,
                "cheapest_option": {
                    "description": out.cheapest_viable_description or reason,
                    "expected_monthly_usd": out.estimated_monthly_usd,
                },
            }
    if notes := as_notes(ROLE, left):
        update["stage_notes"] = notes
    return update
