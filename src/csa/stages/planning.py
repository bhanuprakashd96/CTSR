"""Planning: the delivery plan (effort, team, milestones, rollout phases), the multi-year TCO and
one risk register merged from the plan, the FMEA, the accepted risks and the standards gaps."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from csa.context import RunContext
from csa.deliverables.governance import uses_ai
from csa.graph.state import DesignState
from csa.schemas.base import Frozen
from csa.schemas.design import AcceptedRisk, CloudDesign, CostEstimate
from csa.stages.cost_review import EXPECTED, expected_monthly_usd
from csa.stages.grounded import as_notes, requirement_lines, run_grounded
from csa.standards.conformance import ControlAssessment

PLAN_ROLE = "project_manager"
TCO_ROLE = "finops"
STAGE = "planning"
FMEA_OWNER = "sre"
MONTHS_PER_YEAR = 12
GOVERNANCE_MILESTONES = (
    "impact assessment",
    "model cards",
    "red-teaming",
    "post-deployment monitoring",
)
HIGH_RISK_MILESTONES = ("conformity assessment",)


class TeamRole(Frozen):
    role: str
    count: float = Field(gt=0)


class Milestone(Frozen):
    name: str
    week: int = Field(ge=1)
    exit_criteria: str


class RolloutPhase(Frozen):
    name: str
    scope: str
    entry_criteria: str
    exit_criteria: str
    record_ids: list[str]
    rollback: str


class PlanRisk(Frozen):
    id: str
    text: str
    source: str
    owner: str
    mitigation: str | None = None
    record_ids: list[str] = []


class PlanOutput(Frozen):
    effort_person_weeks: float = Field(gt=0)
    team: list[TeamRole] = Field(min_length=1)
    milestones: list[Milestone] = Field(min_length=1)
    schedule_weeks: int = Field(gt=0)
    rollout_phases: list[RolloutPhase] = Field(min_length=1)
    assumptions: list[str] = []
    risks: list[PlanRisk] = []


class BuildCost(Frozen):
    build_usd: float = Field(ge=0)
    assumption: str


class ProjectPlan(Frozen):
    effort_person_weeks: float
    team: list[TeamRole]
    milestones: list[Milestone]
    schedule_weeks: int
    tco: dict[str, float]
    risks: list[PlanRisk]
    rollout_phases: list[RolloutPhase]
    assumptions: list[str]
    requirement_ids: list[str]


def build_tco(build_usd: float, cost: CostEstimate, years: int) -> dict[str, float]:
    """Build cost plus `years` of the expected-tier monthly run cost, at list prices and, when
    the estimate has discounts, at discounted prices."""
    monthly = cost.list_price_monthly_usd[EXPECTED]
    tco = {
        "build": round(build_usd, 2),
        "years": float(years),
        "monthly_list": round(monthly, 2),
        "total_list": round(build_usd + years * MONTHS_PER_YEAR * monthly, 2),
    }
    if cost.discounted_monthly_usd:
        discounted = cost.discounted_monthly_usd[EXPECTED]
        tco["monthly_discounted"] = round(discounted, 2)
        tco["total_discounted"] = round(build_usd + years * MONTHS_PER_YEAR * discounted, 2)
    return tco


def merge_risks(
    design: CloudDesign,
    accepted: Sequence[AcceptedRisk],
    assessments: Sequence[ControlAssessment],
    own: Sequence[PlanRisk],
) -> list[PlanRisk]:
    """The plan's own risks, then every high-likelihood failure mode, every accepted risk
    (budget overruns and open human objections included) and every standards gap that no
    accepted risk already covers. First occurrence of an id wins."""
    known = {r.id for r in design.records}
    fmea = [
        PlanRisk(
            id=f"risk:fmea:{fm.id}",
            text=f"{fm.category.value} on {fm.target}: {fm.trigger}",
            source="fmea",
            owner=FMEA_OWNER,
            mitigation=fm.mitigation,
            record_ids=[fm.target] if fm.target in known else [],
        )
        for fm in design.failure_modes
        if fm.likelihood == "high"
    ]
    carried = [
        PlanRisk(
            id=r.id,
            text=r.text,
            source=r.source,
            owner=r.owner or PLAN_ROLE,
            record_ids=r.record_ids,
        )
        for r in accepted
    ]
    accepted_ids = {r.id for r in accepted}
    gaps = [
        PlanRisk(
            id=f"risk:gap:{a.pack_id}:{a.control_id}",
            text=f"{a.pack_id}/{a.control_id} is assessed as {a.status}",
            source="gap",
            owner=a.accepted_risk_owner or PLAN_ROLE,
            mitigation=a.mitigation,
            record_ids=a.linked_ids,
        )
        for a in assessments
        if a.status in ("partial", "gap")
        and f"risk:standards:{a.pack_id}:{a.control_id}" not in accepted_ids
    ]
    unique: dict[str, PlanRisk] = {}
    for risk in [*own, *fmea, *carried, *gaps]:
        unique.setdefault(risk.id, risk)
    return list(unique.values())


def _letters(text: str) -> str:
    """Lower-case letters only, so "Red teaming" matches "red-teaming"."""
    return "".join(ch for ch in text.lower() if ch.isalpha())


def governance_milestones(state: DesignState) -> tuple[str, ...]:
    """The AI governance workstream the plan must carry; empty for a design without AI."""
    if not uses_ai(state["design"].records):
        return ()
    brief = state.get("brief")
    high = getattr(brief, "ai_risk_tier", "none") == "high"
    return GOVERNANCE_MILESTONES + (HIGH_RISK_MILESTONES if high else ())


def _plan_defects(
    out: PlanOutput, design: CloudDesign, governance: Sequence[str] = ()
) -> list[str]:
    known = {r.id for r in design.records}
    found = [
        f"{p.name}: not a design record: {i}"
        for p in out.rollout_phases
        for i in p.record_ids
        if i not in known
    ]
    found += [
        f"milestone {m.name!r} is in week {m.week}, after the {out.schedule_weeks}-week schedule"
        for m in out.milestones
        if m.week > out.schedule_weeks
    ]
    names = _letters(" ".join(m.name for m in out.milestones))
    found += [
        f"AI governance milestone missing: {g}"
        for g in governance
        if _letters(g).rstrip("s") not in names
    ]
    return found


def _live_requirement_ids(state: DesignState) -> list[str]:
    return [
        str(getattr(r, "id", r))
        for r in state.get("requirements", [])
        if getattr(r, "is_live", True)
    ]


def _plan_prompt(state: DesignState, cost: CostEstimate) -> str:
    records = [
        r.model_dump(
            mode="json",
            include={"id", "layer", "chosen", "provider", "launch_stage", "requirement_ids"},
        )
        for r in state["design"].records
        if not r.not_needed
    ]
    open_risks = [
        {"id": r.id, "source": r.source, "text": r.text} for r in state.get("accepted_risks", [])
    ]
    governance = governance_milestones(state)
    workstream = (
        "\n\nThe design uses AI: add an AI governance workstream with an owner and a milestone "
        f"named for each of: {', '.join(governance)}."
        if governance
        else ""
    )
    return (
        f"## Requirements\n{requirement_lines(state)}\n\n"
        f"## Design records\n{json.dumps(records, separators=(',', ':'))}\n\n"
        f"## Expected monthly cost (list, USD)\n{expected_monthly_usd(cost):,.2f}\n\n"
        "## Risks already on the register (do not repeat them)\n"
        f"{json.dumps(open_risks, separators=(',', ':'))}"
        "\n\nPlan the delivery of this design: effort, team, schedule, milestones, rollout phases, "
        "assumptions and the delivery risks of your own." + workstream
    )


def _build_prompt(plan: PlanOutput, years: int) -> str:
    shape = {
        "effort_person_weeks": plan.effort_person_weeks,
        "team": [t.model_dump() for t in plan.team],
        "schedule_weeks": plan.schedule_weeks,
        "tco_years": years,
    }
    return (
        f"## Delivery plan\n{json.dumps(shape, separators=(',', ':'))}\n\n"
        "Give the one-off build cost of this plan in USD for the TCO model: people at a loaded "
        "rate, migration, data load, security and compliance work, training. State the rate and "
        "the arithmetic in `assumption`."
    )


async def planning_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    design, cost = state["design"], state["cost"]
    years = ctx.settings.planning.tco_years
    governance = governance_milestones(state)
    planned, plan_left = await run_grounded(
        ctx, state, role=PLAN_ROLE, user=_plan_prompt(state, cost), schema=PlanOutput,
        records_of=lambda _: [], extra_defects=lambda o: _plan_defects(o, design, governance),
    )  # fmt: skip
    priced, build_left = await run_grounded(
        ctx, state, role=TCO_ROLE, user=_build_prompt(planned, years), schema=BuildCost,
        records_of=lambda _: [], extra_defects=lambda _: [],
    )  # fmt: skip
    plan = ProjectPlan(
        effort_person_weeks=planned.effort_person_weeks,
        team=planned.team,
        milestones=planned.milestones,
        schedule_weeks=planned.schedule_weeks,
        tco=build_tco(priced.build_usd, cost, years),
        risks=merge_risks(
            design,
            state.get("accepted_risks", []),
            state.get("assessments") or [],
            planned.risks,
        ),
        rollout_phases=planned.rollout_phases,
        assumptions=[*planned.assumptions, f"build cost: {priced.assumption}"],
        requirement_ids=_live_requirement_ids(state),
    )
    update: dict[str, Any] = {"plan": plan}
    notes = as_notes(STAGE, [*plan_left, *build_left])
    if fresh := [n for n in notes if n not in state.get("stage_notes", [])]:
        update["stage_notes"] = fresh
    return update
