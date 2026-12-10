from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from csa.config import Settings
from csa.graph.state import refine_reset
from csa.schemas.brief import Approach
from csa.schemas.profile import OrgProfile
from csa.stages.ideation import IdeationOutput, ideation_node
from tests.stages.conftest import MakeGroundedCtx, base_evidence, oss_evidence, stage_record

BUILD = Approach(name="Custom agent", summary="build it", kind="build")
BUY = Approach(name="HR SaaS", summary="buy it", kind="buy")
SKIP = Approach(name="Update the wiki", summary="no build", kind="dont_build")


def output(chosen: str = "Custom agent", *approaches: Approach, **fields: Any) -> IdeationOutput:
    return IdeationOutput(
        approaches=list(approaches or (BUILD, BUY)),
        approach_record=stage_record("ideation", chosen=chosen, **fields),
    )


async def test_tools_match_the_role_policy(
    s: Settings, make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, runner = make_grounded_ctx({"ideation": [output()]})
    await run_node(ideation_node, ctx)
    [(role, _, _, schema, tools)] = runner.calls
    assert (role, schema) == ("ideation", IdeationOutput)
    gcp_policy = {t for t in s.hooks.tool_policy["ideation"] if "aws" not in t and "azure" not in t}
    assert set(tools) == gcp_policy - {"load_skill"}
    assert set(tools) == {
        "search_gcp_docs", "source_map_lookup", "fetch_official_page",
        "oss_project_info", "search_documents", "search_standards", "browse_docs",
    }  # fmt: skip


async def test_build_path_clears_the_stop_flag(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, _ = make_grounded_ctx({"ideation": [output()]})
    result = await run_node(ideation_node, ctx, stop_after_ideation=True)
    assert result["stop_after_ideation"] is False
    assert [a.name for a in result["approaches"]] == ["Custom agent", "HR SaaS"]
    assert result["approach_record"].stage == "ideation"
    assert result.get("stage_notes", []) == []
    assert refine_reset(result)["stop_after_ideation"] is False
    assert "design" not in result and "cost" not in result


@pytest.mark.parametrize(("approach", "kind"), [(BUY, "buy"), (SKIP, "dont_build")])
async def test_buy_and_dont_build_stop_the_run_with_a_note(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any], approach: Approach, kind: str
) -> None:
    ctx, _ = make_grounded_ctx({"ideation": [output(approach.name, BUILD, approach)]})
    result = await run_node(ideation_node, ctx)
    assert result["stop_after_ideation"] is True
    [note] = result["stage_notes"]
    assert kind in note and approach.name in note
    # an earlier build design, its cost and plan must not reach the package beside a buy pick
    assert (result["design"], result["cost"], result["plan"]) == (None, None, None)
    assert result["feasibility_records"] == []


async def test_missing_evidence_is_revised_once(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, runner = make_grounded_ctx({"ideation": [output(evidence=[]), output()]})
    result = await run_node(ideation_node, ctx)
    assert len(runner.calls) == 2
    assert "ideation-1: no evidence" in runner.calls[1][2]
    assert result.get("stage_notes", []) == []


async def test_defects_left_after_the_revision_become_stage_notes(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, runner = make_grounded_ctx({"ideation": [output(evidence=[]), output(evidence=[])]})
    result = await run_node(ideation_node, ctx)
    assert len(runner.calls) == 2
    assert any("no evidence" in n for n in result["stage_notes"])


async def test_banned_licence_is_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    agpl = output(
        provider="oss",
        vendor="Foo",
        evidence=[*base_evidence(), oss_evidence("AGPL-3.0")],
        alternatives=[
            {"name": "Google Agent Engine", "why_rejected": "x"},
            {"name": "Cloud Run", "why_rejected": "y"},
        ],
    )
    ctx, runner = make_grounded_ctx({"ideation": [agpl, output()]})
    await run_node(ideation_node, ctx, profile=OrgProfile(banned_licenses=["AGPL-3.0"]))
    assert len(runner.calls) == 2
    assert "banned_license:AGPL-3.0" in runner.calls[1][2]


async def test_chosen_must_name_an_approach(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, runner = make_grounded_ctx({"ideation": [output("Something else"), output()]})
    await run_node(ideation_node, ctx)
    assert "does not name one of the approaches" in runner.calls[1][2]


async def test_build_only_after_continue_rejects_a_buy_pick(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    ctx, runner = make_grounded_ctx({"ideation": [output("HR SaaS"), output()]})
    result = await run_node(ideation_node, ctx, approaches=[], approach_record=None)
    assert "build approaches only" in runner.calls[0][2]
    assert "must be a build approach" in runner.calls[1][2]
    assert result["stop_after_ideation"] is False


def test_between_two_and_four_approaches() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        output("Custom agent", BUILD)
