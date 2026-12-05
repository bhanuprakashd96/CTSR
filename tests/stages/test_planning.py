from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from csa.graph.state import DesignState
from csa.requirements.model import Requirement
from csa.schemas.decision import CoverageArea
from csa.schemas.design import AcceptedRisk, CloudDesign, CostEstimate
from csa.schemas.failure import FailureCategory, FailureMode
from csa.schemas.profile import OrgProfile
from csa.stages.planning import (
    BuildCost,
    Milestone,
    PlanOutput,
    PlanRisk,
    ProjectPlan,
    RolloutPhase,
    TeamRole,
    build_tco,
    merge_risks,
    planning_node,
)
from csa.standards.conformance import ControlAssessment
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import MakeGroundedCtx, stage_record

RUN = "cloud_design-run"


def design() -> CloudDesign:
    return CloudDesign(
        cloud="gcp",
        records=[stage_record("cloud_design", id=RUN, layer=CoverageArea.compute_model)],
    )


def cost(discounted: float | None = None) -> CostEstimate:
    return CostEstimate(
        list_price_monthly_usd={"low": 500.0, "expected": 1000.0, "peak": 2000.0},
        discounted_monthly_usd=(
            None if discounted is None else {"low": 1.0, "expected": discounted, "peak": 3.0}
        ),
        by_record={RUN: {"low": 500.0, "expected": 1000.0, "peak": 2000.0}},
        evidence=[],
    )


def failure(fid: str, likelihood: str) -> FailureMode:
    return FailureMode(
        id=fid, requirement_ids=["REQ-1"], target=RUN, target_kind="component",
        category=FailureCategory.dependency_outage, trigger="zone outage",
        likelihood=likelihood, blast_radius="all users", detection="alert",
        mitigation="multi-zone", recovery="failover", test="chaos", evidence=[],
    )  # fmt: skip


def plan_out(**over: Any) -> PlanOutput:
    fields: dict[str, Any] = {
        "effort_person_weeks": 40.0,
        "team": [TeamRole(role="engineer", count=3.0)],
        "milestones": [Milestone(name="MVP live", week=8, exit_criteria="pilot users onboarded")],
        "schedule_weeks": 12,
        "rollout_phases": [
            RolloutPhase(
                name="Foundation", scope="landing zone", entry_criteria="budget approved",
                exit_criteria="CI/CD deploys to dev", record_ids=[RUN], rollback="destroy stack",
            )
        ],
        "assumptions": ["team already knows Terraform"],
        "risks": [],
    }  # fmt: skip
    return PlanOutput(**{**fields, **over})


def build(usd: float = 60000.0) -> BuildCost:
    return BuildCost(build_usd=usd, assumption="40 pw x $1500")


def requirement(rid: str, status: str = "active") -> Requirement:
    return Requirement(
        id=rid, text="t", kind="functional", status=status,  # type: ignore[arg-type]
        project_id="p1", history=[],
    )  # fmt: skip


async def plan(
    make_grounded_ctx: MakeGroundedCtx,
    run_node: Callable[..., Any],
    script: dict[str, list[Any]],
    **state: Any,
) -> tuple[dict[str, Any], FakeAgentRunner]:
    ctx, runner = make_grounded_ctx(script)
    base = {"design": design(), "cost": cost(), "requirements": [requirement("REQ-1")]}
    result = await run_node(planning_node, ctx, **{**base, **state})
    return result, runner


def test_tco_total_is_build_plus_years_of_expected_monthly_list() -> None:
    tco = build_tco(60000.0, cost(), years=3)
    assert tco["total_list"] == 60000.0 + 3 * 12 * 1000.0
    assert "total_discounted" not in tco


def test_tco_is_also_computed_at_discounted_prices() -> None:
    tco = build_tco(60000.0, cost(discounted=800.0), years=2)
    assert tco["total_list"] == 60000.0 + 2 * 12 * 1000.0
    assert tco["total_discounted"] == 60000.0 + 2 * 12 * 800.0


def test_merge_risks_takes_only_high_likelihood_failure_modes() -> None:
    d = design().model_copy(
        update={"failure_modes": [failure("fm-1", "high"), failure("fm-2", "low")]}
    )
    risks = merge_risks(d, [], [], [])
    assert [r.id for r in risks] == ["risk:fmea:fm-1"]
    assert risks[0].source == "fmea" and risks[0].record_ids == [RUN]


def test_merge_risks_adds_unaccepted_control_gaps_once() -> None:
    gap = ControlAssessment(pack_id="nist", control_id="PR.1", status="gap", mitigation="later")
    owned = ControlAssessment(
        pack_id="owasp", control_id="A1", status="partial", accepted_risk_owner="ciso"
    )
    met = ControlAssessment(pack_id="owasp", control_id="A2", status="met", linked_ids=[RUN])
    accepted = AcceptedRisk(
        id="risk:standards:owasp:A1", text="owasp/A1 partial", owner="ciso",
        source="standards", record_ids=[],
    )  # fmt: skip
    risks = merge_risks(design(), [accepted], [gap, owned, met], [])
    assert [r.id for r in risks] == ["risk:standards:owasp:A1", "risk:gap:nist:PR.1"]


async def test_plan_has_tco_team_schedule_and_live_requirement_ids(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, runner = await plan(
        make_grounded_ctx,
        run_node,
        {"project_manager": [plan_out()], "finops": [build()]},
        requirements=[requirement("REQ-1"), requirement("REQ-2", "withdrawn")],
        profile=OrgProfile(discounts={"*": 0.2}),
        cost=cost(discounted=800.0),
    )
    p: ProjectPlan = result["plan"]
    assert p.tco["total_list"] == 60000.0 + 3 * 12 * 1000.0
    assert p.tco["total_discounted"] == 60000.0 + 3 * 12 * 800.0
    assert p.effort_person_weeks == 40.0 and p.schedule_weeks == 12
    assert p.requirement_ids == ["REQ-1"]
    assert "team already knows Terraform" in p.assumptions
    assert "40 pw x $1500" in " ".join(p.assumptions)
    assert [c[0] for c in runner.calls] == ["project_manager", "finops"]
    assert "gcp_price_lookup" in runner.calls[1][4]
    assert "pmbok-planning" in runner.calls[0][1] and "tco-model" in runner.calls[1][1]


async def test_risks_include_human_open_items_and_an_accepted_overrun(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    overrun = AcceptedRisk(
        id="risk:budget:250.00", text="Expected monthly cost exceeds the budget by $250.00",
        owner="cfo", source="budget", record_ids=[],
    )  # fmt: skip
    open_ = AcceptedRisk(
        id="risk:human_open:human:1", text="Client CTO objection still open",
        owner="Client CTO", source="human_open", record_ids=[RUN],
    )  # fmt: skip
    own = PlanRisk(
        id="plan-1", text="quota lead time", source="planning", owner="project_manager",
        mitigation="request quota in week 1", record_ids=[],
    )  # fmt: skip
    d = design().model_copy(update={"failure_modes": [failure("fm-1", "high")]})
    result, _ = await plan(
        make_grounded_ctx,
        run_node,
        {"project_manager": [plan_out(risks=[own])], "finops": [build()]},
        design=d,
        accepted_risks=[overrun, open_],
    )
    risks = {r.id: r for r in result["plan"].risks}
    assert set(risks) == {
        "plan-1", "risk:budget:250.00", "risk:human_open:human:1", "risk:fmea:fm-1",
    }  # fmt: skip
    assert risks["risk:budget:250.00"].source == "budget"
    assert risks["risk:human_open:human:1"].source == "human_open"
    assert risks["risk:human_open:human:1"].owner == "Client CTO"


async def test_a_phase_naming_an_unknown_record_is_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    bad = plan_out(
        rollout_phases=[
            RolloutPhase(
                name="F", scope="s", entry_criteria="e", exit_criteria="x",
                record_ids=["ghost"], rollback="r",
            )
        ]
    )  # fmt: skip
    result, runner = await plan(
        make_grounded_ctx, run_node, {"project_manager": [bad, plan_out()], "finops": [build()]}
    )
    assert [c[0] for c in runner.calls] == ["project_manager", "project_manager", "finops"]
    assert "ghost" in runner.calls[1][2]
    assert not [n for n in result.get("stage_notes", []) if "ghost" in n]


async def test_a_milestone_past_the_schedule_is_left_as_a_stage_note(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    late = plan_out(milestones=[Milestone(name="Go live", week=20, exit_criteria="x")])
    result, _ = await plan(
        make_grounded_ctx, run_node, {"project_manager": [late, late], "finops": [build()]}
    )
    assert any("Go live" in n for n in result["stage_notes"])
    assert result["plan"].schedule_weeks == 12


def test_state_type_has_plan_key() -> None:
    assert "plan" in DesignState.__annotations__


@pytest.mark.parametrize("field", ["effort_person_weeks", "schedule_weeks"])
def test_plan_output_rejects_non_positive_effort_and_schedule(field: str) -> None:
    with pytest.raises(ValueError):
        plan_out(**{field: 0})
