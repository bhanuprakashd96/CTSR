from __future__ import annotations

from typing import Any

from evals.build_golden import GoldenCase
from evals.judge import DIMENSIONS, ROLE, DimensionScore, Judgement, judge_design

from csa.config import Settings
from csa.context import build_context
from csa.prompts import PromptRegistry
from csa.schemas.decision import CoverageArea
from tests.evals.test_checks import design_of
from tests.fakes import FakeAgentRunner
from tests.grounding.conftest import record

CASE = GoldenCase(
    cloud="gcp",
    requirement="Serve a public API at 2,000 requests per second with low latency for our "
    "mobile app users",
    complexity="moderate",
    reference_url="https://cloud.google.com/architecture/x",
    reference_services=["Cloud Run", "Cloud SQL"],
    reference_failure_modes=["Regional outage"],
)


def _judgement(score: int = 4, skip: str | None = None) -> Judgement:
    return Judgement(
        scores=[
            DimensionScore(dimension=d, score=score, evidence=f"r1 shows {d} is handled well")
            for d in DIMENSIONS
            if d != skip
        ]
    )


def _ctx(s: Settings, runner: FakeAgentRunner) -> Any:
    return build_context(s, runner=runner, prompts=PromptRegistry())


async def test_judge_scores_each_dimension_from_zero_to_one_blind_to_the_source(
    s: Settings,
) -> None:
    runner = FakeAgentRunner({ROLE: [_judgement(4)]})
    scores, notes = await judge_design(_ctx(s, runner), CASE, design_of(record(id="r1")), 950.0)
    assert notes == [f"{d} 4/5: r1 shows {d} is handled well" for d in DIMENSIONS]
    assert scores == {**{f"judge_{d}": 0.75 for d in DIMENSIONS}, "judge_overall": 0.75}
    role, _, user, _, tools = runner.calls[0]
    assert role == ROLE and tools == []
    assert "Cloud SQL" in user and "Regional outage" in user and '"id":"r1"' in user
    assert "950" in user and "CSA" not in user


async def test_judge_reports_a_missing_dimension_and_scores_the_rest(s: Settings) -> None:
    runner = FakeAgentRunner({ROLE: [_judgement(5, skip="cost")]})
    scores, notes = await judge_design(_ctx(s, runner), CASE, design_of(record()), None)
    assert "judge_cost" not in scores and scores["judge_overall"] == 1.0
    assert notes == ["judge gave no score for cost"]


async def test_judge_failure_is_a_note_not_a_crash(s: Settings) -> None:
    runner = FakeAgentRunner({ROLE: [RuntimeError("model unavailable")]})
    scores, notes = await judge_design(_ctx(s, runner), CASE, design_of(record()), None)
    assert scores == {} and notes == ["judge failed: RuntimeError: model unavailable"]


async def test_judge_sees_ruled_out_areas_as_one_line_each_not_as_components(
    s: Settings,
) -> None:
    runner = FakeAgentRunner({ROLE: [_judgement(4)]})
    ruled_out = record(
        id="r2", layer=CoverageArea.compute_model, not_needed=True, why="no compute in scope"
    )
    await judge_design(_ctx(s, runner), CASE, design_of(record(id="r1"), ruled_out), 950.0)
    user = runner.calls[0][2]
    assert '"id":"r1"' in user and '"id":"r2"' not in user
    assert "## Areas ruled out" in user
    assert "- compute_model: no compute in scope" in user


async def test_judge_is_told_a_cost_total_leaves_out_unpriced_lines(s: Settings) -> None:
    runner = FakeAgentRunner({ROLE: [_judgement(4)]})
    await judge_design(_ctx(s, runner), CASE, design_of(record(id="r1")), 81.0, unpriced=5)
    user = runner.calls[0][2]
    assert "Expected monthly cost (USD): 81 for the priced lines only" in user
    assert "5 billed lines have no verified price" in user
