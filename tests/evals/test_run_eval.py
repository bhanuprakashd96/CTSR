from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from evals.build_golden import GoldenCase, write_golden
from evals.run_eval import (
    CaseOutcome,
    CaseRunner,
    CaseScore,
    EvalResult,
    conflict_profile,
    evaluate,
    find_regressions,
    render_report,
    score_case,
    why_not_questions,
)

from csa.grounding.source_map import SourceMap
from csa.schemas.design import AcceptedRisk
from csa.schemas.profile import OrgProfile
from evals import run_eval as ev
from tests.conftest import REPO_ROOT
from tests.deliverables.conftest import make_design

GCP = SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")


def golden(name: str = "a", services: tuple[str, ...] = ("pick compute_model",)) -> GoldenCase:
    return GoldenCase(
        cloud="gcp",
        requirement=f"Requirement {name}: a small team needs a web app with sign-in and a database",
        complexity="simple",
        reference_url=f"https://cloud.google.com/architecture/{name}",
        reference_services=list(services),
        reference_failure_modes=["Dependency outage"],
    )


def outcome(**over: object) -> CaseOutcome:
    return CaseOutcome(**{"design": make_design(), "source_map": GCP, **over})  # type: ignore[arg-type]


def test_score_case_scores_structural_checks_and_recall() -> None:
    scored = score_case(golden(), outcome(answer_consistency=0.5))
    assert scored.scores["coverage"] == 1.0
    assert scored.scores["alternatives"] == 0.0  # the fixture's reasons are one word
    assert scored.scores["fmea_recall"] == 1.0
    assert scored.scores["answer_consistency"] == 0.5
    assert scored.defects["alternatives"] and not scored.defects["coverage"]


def test_score_case_adds_judge_scores_and_reports_judge_notes() -> None:
    notes = ["judge gave no score for cost"]
    judged = outcome(judgement={"judge_overall": 0.75}, judge_notes=notes)
    scored = score_case(golden(), judged)
    assert scored.scores["judge_overall"] == 0.75
    assert scored.defects["judge"] == ["judge gave no score for cost"]


def test_score_case_without_a_design_scores_zero_with_the_reason() -> None:
    scored = score_case(golden(), CaseOutcome(design=None, source_map=GCP, error="budget"))
    assert scored.scores == dict.fromkeys(["design_produced", *ev.CASE_METRICS], 0.0)
    assert scored.defects == {"design_produced": ["budget"]}


def test_a_produced_design_scores_design_produced_and_every_case_metric() -> None:
    scores = score_case(golden(), outcome(answer_consistency=1.0)).scores
    assert scores["design_produced"] == 1.0 and set(scores) == {"design_produced", *ev.CASE_METRICS}


def test_one_failed_case_among_many_is_a_regression() -> None:
    ok, failed = outcome(answer_consistency=1.0), CaseOutcome(design=None, source_map=GCP)
    scored = [score_case(golden("a"), ok)] * 14 + [score_case(golden("b"), failed)]
    scores = ev._aggregate(scored, [])
    baseline = ev._aggregate([score_case(golden("a"), ok)] * 15, [])
    found = find_regressions(scores, baseline, 0.05)
    assert any(f.startswith("design_produced") for f in found)


def test_conflict_profile_bans_the_first_reference_service() -> None:
    assert conflict_profile(golden(services=("Cloud Run", "Pub/Sub"))) == OrgProfile(
        banned_services=["Cloud Run"]
    )
    assert conflict_profile(golden(services=())) is None


def test_why_not_questions_name_the_first_rejected_alternative() -> None:
    questions = why_not_questions(make_design(), limit=2)
    assert len(questions) == 2 and all(q.startswith("Why not ") for q in questions)


class Recorder:
    def __init__(self, conflict_risk: bool = True) -> None:
        self.calls: list[tuple[str, OrgProfile | None]] = []
        self.conflict_risk = conflict_risk

    async def __call__(self, case: GoldenCase, profile: OrgProfile | None) -> CaseOutcome:
        self.calls.append((case.requirement, profile))
        if profile is None:
            return outcome()
        risks = [
            AcceptedRisk(
                id="risk:must:1",
                text="x",
                owner="o",
                source="unresolved_must",
                record_ids=[r.id for r in make_design().records],
            )
        ]
        return outcome(profile=profile, accepted_risks=risks if self.conflict_risk else [])


async def test_evaluate_averages_cases_and_runs_one_conflicting_profile_case() -> None:
    runner = Recorder()
    result = await evaluate([golden("a"), golden("b")], runner)
    assert [p is not None for _, p in runner.calls] == [False, False, True]
    assert result.scores["coverage"] == 1.0 and result.scores["alternatives"] == 0.0
    assert result.scores["profile_violations_flagged"] == 1.0
    assert [c.reference_url[-1] for c in result.cases] == ["a", "b"]


async def test_evaluate_runs_every_case_and_the_profile_case_concurrently() -> None:
    import asyncio

    started = asyncio.Event()
    inner = Recorder()
    count = 0

    async def runner(case: GoldenCase, profile: OrgProfile | None) -> CaseOutcome:
        nonlocal count
        count += 1
        if count == 3:
            started.set()
        await asyncio.wait_for(started.wait(), 1)  # times out unless all three run at once
        return await inner(case, profile)

    result = await evaluate([golden("a"), golden("b")], runner)
    assert len(inner.calls) == 3 and result.scores["profile_violations_flagged"] == 1.0


async def test_evaluate_scores_a_silent_pass_of_the_conflicting_profile_as_zero() -> None:
    result = await evaluate([golden("a")], Recorder(conflict_risk=False))
    assert result.scores["profile_violations_flagged"] == 0.0


async def test_evaluate_skips_the_profile_case_without_reference_services() -> None:
    runner = Recorder()
    result = await evaluate([golden("a", services=())], runner)
    assert len(runner.calls) == 1 and "profile_violations_flagged" not in result.scores


def test_find_regressions_uses_the_tolerance_and_reports_missing_metrics() -> None:
    baseline = {"coverage": 1.0, "fmea": 0.9, "sources": 0.8, "gone": 0.5}
    scores = {"coverage": 0.96, "fmea": 0.8, "sources": 1.0}
    found = find_regressions(scores, baseline, 0.05)
    assert [f.split(":")[0] for f in found] == ["fmea", "gone"]


def test_write_outputs_creates_the_output_directory(tmp_path: Path) -> None:
    out = tmp_path / "new" / "out"
    ev.write_outputs(EvalResult({"fmea": 1.0}, []), "# report\n", out)
    assert (out / "report.md").read_text() == "# report\n\nRun mode: smart\n"
    assert json.loads((out / "report.json").read_text())["scores"] == {"fmea": 1.0}


def test_render_report_lists_regressions_and_capped_defects() -> None:
    case = CaseScore("https://x", {"fmea": 0.0}, {"fmea": [f"d{i}" for i in range(7)], "ok": []})
    result = EvalResult({"fmea": 0.0}, [case])
    text = render_report(result, {"fmea": 1.0}, 0.05, ["fmea: regressed"])
    assert "| fmea | 1.000 | 0.000 |" in text and "- fmea: regressed" in text
    assert "- fmea: d4" in text and "d5" not in text and "and 2 more" in text


# --- main ----------------------------------------------------------------------------------


def factory_of(runner: CaseRunner, tolerance: float = 0.05) -> ev.RunnerFactory:
    async def make() -> tuple[CaseRunner, float]:
        return runner, tolerance

    return make


def args_for(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--golden", str(tmp_path / "golden.json"),
        "--baseline", str(tmp_path / "baseline.json"),
        "--out-dir", str(tmp_path),
        *extra,
    ]  # fmt: skip


def test_main_skips_without_live_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("CSA_LIVE", raising=False)
    assert ev.main(args_for(tmp_path), factory_of(Recorder())) == 0
    assert "SKIPPED" in capsys.readouterr().out
    assert not (tmp_path / "report.md").exists()


def test_main_needs_a_golden_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CSA_LIVE", "1")
    assert ev.main(args_for(tmp_path), factory_of(Recorder())) == ev.EXIT_NO_GOLDEN


def test_main_writes_baseline_then_passes_and_fails_on_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CSA_LIVE", "1")
    write_golden([golden("a")], tmp_path / "golden.json")
    assert ev.main(args_for(tmp_path, "--write-baseline"), factory_of(Recorder())) == 0
    baseline = json.loads((tmp_path / "baseline.json").read_text())["scores"]
    assert baseline["coverage"] == 1.0
    assert ev.main(args_for(tmp_path), factory_of(Recorder())) == 0
    assert (tmp_path / "report.md").is_file()
    assert json.loads((tmp_path / "report.json").read_text())["scores"] == baseline

    (tmp_path / "baseline.json").write_text(json.dumps({"scores": {"alternatives": 1.0}}))
    assert ev.main(args_for(tmp_path), factory_of(Recorder())) == ev.EXIT_REGRESSION
    assert "alternatives" in (tmp_path / "report.md").read_text()
    assert ev.main(args_for(tmp_path, "--tolerance", "1.0"), factory_of(Recorder())) == 0


# --- token usage -----------------------------------------------------------------------------


class TokenRecorder(Recorder):
    def __init__(self, input_tokens: int) -> None:
        super().__init__()
        self.input_tokens = input_tokens

    async def __call__(self, case: GoldenCase, profile: OrgProfile | None) -> CaseOutcome:
        got = await super().__call__(case, profile)
        tokens = {
            "input": self.input_tokens,
            "cache_read": self.input_tokens // 2,
            "output": 10,
            "model_calls": 4,
        }
        return dataclasses.replace(got, tokens=tokens)


async def test_evaluate_reports_mean_tokens_per_case_and_cache_share() -> None:
    result = await evaluate([golden("a"), golden("b")], TokenRecorder(1000))
    assert result.usage["input"] == 1000 and result.usage["cache_read"] == 500
    assert result.usage["cache_read_share"] == 0.5
    assert result.usage["model_calls"] == 4


def test_find_token_regressions_flags_input_growth_past_the_tolerance() -> None:
    assert ev.find_token_regressions({"input": 1090.0}, {"input": 1000.0}, 0.10) == []
    assert ev.find_token_regressions({"input": 1200.0}, {"input": 1000.0}, 0.10)
    assert ev.find_token_regressions({"input": 5.0}, {}, 0.10) == []


def test_main_fails_when_tokens_grow_past_the_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CSA_LIVE", "1")
    write_golden([golden("a")], tmp_path / "golden.json")
    assert ev.main(args_for(tmp_path, "--write-baseline"), factory_of(TokenRecorder(1000))) == 0
    assert json.loads((tmp_path / "baseline.json").read_text())["usage"]["input"] == 1000
    assert ev.main(args_for(tmp_path), factory_of(TokenRecorder(1050))) == 0
    assert ev.main(args_for(tmp_path), factory_of(TokenRecorder(2000))) == ev.EXIT_REGRESSION
    assert "Token usage" in (tmp_path / "report.md").read_text()


def test_outputs_record_the_run_mode(tmp_path: Path) -> None:
    ev.write_outputs(EvalResult({"fmea": 1.0}, []), "# report\n", tmp_path, run_mode="deep")
    assert json.loads((tmp_path / "report.json").read_text())["run_mode"] == "deep"
    assert (tmp_path / "report.md").read_text().startswith("# report\n\nRun mode: deep")


async def test_repeat_runs_each_case_n_times_and_reports_the_spread() -> None:
    runner = Recorder()
    flaky = iter([1.0, 0.0, 1.0, 1.0])

    async def run(case: GoldenCase, profile: OrgProfile | None) -> CaseOutcome:
        got = await runner(case, profile)
        over = next(flaky, 1.0) == 0.0  # this run went past its call ceiling
        return dataclasses.replace(got, tokens={"model_calls": 5}, call_ceiling=4 if over else 20)

    result = await evaluate([golden("a"), golden("b")], run, repeat=2)
    assert [r.split(":")[0][-1] for r, p in runner.calls if p is None] == ["a", "a", "b", "b"]
    assert len(result.cases) == 4
    assert result.scores["call_budget"] == 0.75
    assert result.spread["call_budget"] == 0.5  # case a: 1 vs 0; case b: 1 vs 1
    assert result.spread["coverage"] == 0.0
    report = render_report(result, {}, 0.05, [])
    assert "## Run-to-run spread" in report and "| call_budget | 0.500 |" in report
    single = await evaluate([golden("a")], Recorder())
    assert single.spread == {}


def test_repeat_below_one_is_rejected() -> None:
    with pytest.raises(SystemExit):
        ev.main(["--repeat", "0"])
