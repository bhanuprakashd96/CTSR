"""Rubric judge of the evaluation harness: a separate model scores a design's architectural
judgement against the published reference architecture of its golden case.

Its scores measure quality relative to the reference and the baseline. Until they are calibrated
against expert grades they are a regression signal, not proof of expert-level quality. Give the
`design_judge` role its own model in `models.overrides` so it does not grade its own work.
"""

from __future__ import annotations

import json
import statistics
from typing import Literal

from pydantic import BaseModel, Field

from csa.context import RunContext
from csa.review.stakeholders import records_json
from csa.schemas.design import CloudDesign
from evals.build_golden import GoldenCase

JUDGE_ERROR_CHARS = 300
RULED_OUT_CHARS = 160
ROLE = "design_judge"
DIMENSIONS = ("tradeoffs", "simplicity", "nfr_fit", "cost", "operability")
MIN_SCORE, MAX_SCORE = 1, 5
MIN_EVIDENCE_CHARS = 20
Dimension = Literal["tradeoffs", "simplicity", "nfr_fit", "cost", "operability"]


class DimensionScore(BaseModel):
    dimension: Dimension
    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    evidence: str = Field(min_length=MIN_EVIDENCE_CHARS)


class Judgement(BaseModel):
    scores: list[DimensionScore]


def _ruled_out(design: CloudDesign) -> str:
    lines = [
        f"- {r.layer.value if r.layer else r.id}: {r.why[:RULED_OUT_CHARS]}"
        for r in design.records
        if r.not_needed
    ]
    return "\n".join(lines) or "- (none)"


def _user(case: GoldenCase, design: CloudDesign, monthly_usd: float | None, unpriced: int) -> str:
    reference = {
        "services": case.reference_services,
        "failure_modes": case.reference_failure_modes,
    }
    cost = "unknown" if monthly_usd is None else f"{monthly_usd:,.0f}"
    if monthly_usd is not None and unpriced:
        cost += f" for the priced lines only; {unpriced} billed lines have no verified price"
    built = design.model_copy(update={"records": [r for r in design.records if not r.not_needed]})
    return (
        f"## Requirement\n{case.requirement}\n\n"
        f"## Reference architecture (published)\n{json.dumps(reference, separators=(',', ':'))}"
        f"\n\n## Candidate design\nDecision records:\n{records_json(built)}\n"
        f"Failure modes designed for: {len(design.failure_modes)}\n"
        f"Expected monthly cost (USD): {cost}\n\n"
        f"## Areas ruled out (no component; reviewed and not needed)\n{_ruled_out(design)}\n\n"
        "Score the candidate on every dimension."
    )


async def judge_design(
    ctx: RunContext,
    case: GoldenCase,
    design: CloudDesign,
    monthly_usd: float | None,
    *,
    unpriced: int = 0,
) -> tuple[dict[str, float], list[str]]:
    """Scores `judge_<dimension>` and `judge_overall`, each from 0 (score 1) to 1 (score 5),
    and notes on what went wrong. A judge failure is a note, so it never stops the eval."""
    try:
        out: Judgement = await ctx.runner.run(
            ROLE,
            system=ctx.prompts.get(ROLE).text,
            user=_user(case, design, monthly_usd, unpriced),
            schema=Judgement,
        )
    except Exception as e:
        return {}, [f"judge failed: {type(e).__name__}: {e}"[:JUDGE_ERROR_CHARS]]
    given = {s.dimension: (s.score - MIN_SCORE) / (MAX_SCORE - MIN_SCORE) for s in out.scores}
    scores = {f"judge_{d}": given[d] for d in DIMENSIONS if d in given}
    notes = [f"judge gave no score for {d}" for d in DIMENSIONS if d not in given]
    notes += [
        f"{s.dimension} {s.score}/{MAX_SCORE}: {s.evidence}"
        for s in out.scores
        if s.score < MAX_SCORE
    ]
    if scores:
        scores["judge_overall"] = round(statistics.fmean(scores.values()), 4)
    return scores, notes
