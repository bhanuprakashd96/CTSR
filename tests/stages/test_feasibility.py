from __future__ import annotations

from collections.abc import Callable
from typing import Any

from csa.config import Settings
from csa.schemas.brief import Approach, ComplexityClass
from csa.schemas.decision import DecisionRecord
from csa.schemas.profile import OrgProfile
from csa.stages.feasibility import FeasibilityOutput, feasibility_node
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import MakeGroundedCtx, base_evidence, oss_evidence, stage_record

CHOSEN = stage_record("ideation", chosen="Custom agent")
APPROACHES = [Approach(name="Custom agent", summary="s", kind="build")]
OSS_ALTERNATIVES = [
    {"name": "Google Agent Engine", "why_rejected": "x"},
    {"name": "Cloud Workflows", "why_rejected": "y"},
]


def complexity(cls: str = "moderate") -> DecisionRecord:
    return stage_record(
        "feasibility",
        id="feasibility-complexity",
        chosen=cls,
        why="peak 50 rps, one region; driver: availability target",
    )


def oss_pick(**fields: Any) -> DecisionRecord:
    base: dict[str, Any] = {
        "id": "feasibility-orchestrator",
        "chosen": "LangGraph",
        "provider": "oss",
        "vendor": "LangChain",
        "evidence": [*base_evidence(), oss_evidence()],
        "alternatives": OSS_ALTERNATIVES,
    }
    return stage_record("feasibility", **{**base, **fields})


def output(*records: DecisionRecord, cls: ComplexityClass = "moderate") -> FeasibilityOutput:
    return FeasibilityOutput(complexity=cls, records=list(records) or [complexity(cls)])


async def run(
    make_grounded_ctx: MakeGroundedCtx,
    run_node: Callable[..., Any],
    *outputs: FeasibilityOutput,
    **state: Any,
) -> tuple[dict[str, Any], FakeAgentRunner]:
    ctx, runner = make_grounded_ctx({"feasibility": list(outputs)})
    result = await run_node(
        feasibility_node, ctx, approach_record=CHOSEN, approaches=APPROACHES, **state
    )
    return result, runner


async def test_tools_match_the_role_policy_and_skills_are_offered(
    s: Settings, make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    _, runner = await run(make_grounded_ctx, run_node, output())
    [(role, system, _, schema, tools)] = runner.calls
    assert (role, schema) == ("feasibility", FeasibilityOutput)
    assert set(tools) == {
        t for t in s.hooks.tool_policy["feasibility"] if "aws" not in t and "azure" not in t
    }
    assert "oss-evaluation" in system and "right-sizing" in system


async def test_complexity_and_records_are_returned(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, _ = await run(
        make_grounded_ctx, run_node, output(complexity("complex"), oss_pick(), cls="complex")
    )
    assert result["complexity"] == "complex"
    first, second = result["feasibility_records"]
    assert first.stage == "feasibility" and "driver" in first.why
    assert second.id == "feasibility-orchestrator"
    assert result.get("stage_notes", []) == []


async def test_oss_pick_without_oss_evidence_is_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    bad = oss_pick(evidence=base_evidence())
    result, runner = await run(
        make_grounded_ctx, run_node, output(complexity(), bad), output(complexity(), oss_pick())
    )
    assert len(runner.calls) == 2
    assert "feasibility-orchestrator: OSS pick has no oss evidence" in runner.calls[1][2]
    assert result.get("stage_notes", []) == []


async def test_banned_licence_is_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    agpl = oss_pick(evidence=[*base_evidence(), oss_evidence("license AGPL-3.0")])
    result, runner = await run(
        make_grounded_ctx,
        run_node,
        output(complexity(), agpl),
        output(complexity(), oss_pick()),
        profile=OrgProfile(banned_licenses=["AGPL-3.0"]),
    )
    assert len(runner.calls) == 2
    assert "banned_license:AGPL-3.0" in runner.calls[1][2]
    assert len(result["feasibility_records"]) == 2


async def test_first_record_must_name_the_class(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    wrong = FeasibilityOutput(complexity="simple", records=[complexity("complex")])
    result, runner = await run(make_grounded_ctx, run_node, wrong, output(cls="simple"))
    assert "must name the class" in runner.calls[1][2]
    assert result["complexity"] == "simple"


async def test_duplicate_record_ids_are_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    dup = output(complexity(), complexity())
    _, runner = await run(make_grounded_ctx, run_node, dup, output())
    assert "duplicate record id" in runner.calls[1][2]


async def test_defects_left_after_the_revision_become_stage_notes(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    bad = output(complexity(), oss_pick(evidence=base_evidence()))
    result, runner = await run(make_grounded_ctx, run_node, bad, bad)
    assert len(runner.calls) == 2
    assert any("no oss evidence" in n for n in result["stage_notes"])


async def test_feasibility_surfaces_early_budget_conflict(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    over = FeasibilityOutput(
        complexity="moderate",
        records=[complexity()],
        budget_conflict_reason="Managed video rate is $23,457/mo vs $3,000/mo ceiling",
        estimated_monthly_usd=23457.0,
        cheapest_viable_description="Reduce volume to 1,900 videos/mo",
    )
    result, runner = await run(
        make_grounded_ctx,
        run_node,
        over,
        profile=OrgProfile(budget_monthly_usd=3000.0),
    )
    assert "3,000.00" in runner.calls[0][2]
    conflict = result["budget_conflict"]
    assert conflict["origin"] == "feasibility"
    assert conflict["gap_usd"] == 20457.0
    assert conflict["cheapest_option"]["expected_monthly_usd"] == 23457.0


async def test_the_revision_gets_only_the_configured_verification_tools(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    dup = output(complexity(), complexity())
    _, runner = await run(make_grounded_ctx, run_node, dup, output())
    first, revision = runner.calls[0][4], runner.calls[1][4]
    assert len(first) > 2
    assert set(revision) <= {"fetch_official_page", "verify_claim"} and revision
