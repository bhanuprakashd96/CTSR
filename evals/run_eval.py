"""Runs the golden set through the design graph and scores the designs (spec section 15).

External review is off, so a run never waits for a human. The scores go to `evals/report.md` and
`evals/report.json`; the exit code is non-zero when a score falls more than the tolerance below
`evals/baseline.json`. Run live with `CSA_LIVE=1`:

    uv run python -m evals.run_eval [--write-baseline]
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import statistics
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from csa.cloud.profiles import library_for_cloud, profile_for, source_map_for, tools_for
from csa.config import RUN_MODES, load_settings, load_thresholds
from csa.context import RunContext
from csa.graph.build import build_graph, production_context
from csa.graph.state import effective_profile
from csa.grounding.gcp_models import PublisherModel
from csa.grounding.source_map import SourceMap
from csa.memory.store import NS, make_store
from csa.requirements.model import Requirement
from csa.requirements.registry import RequirementRegistry
from csa.schemas.cloud import Cloud
from csa.schemas.decision import UNVERIFIED
from csa.schemas.design import AcceptedRisk, CloudDesign, ExceptionApproval
from csa.schemas.profile import OrgProfile
from csa.stages.cost_review import expected_monthly_usd
from csa.stages.intake import PROFILE_KEY
from csa.standards.conformance import ControlAssessment
from csa.standards.guardrails import violation_rule
from csa.standards.model import StandardsPack
from evals import checks
from evals.build_golden import GoldenCase, load_golden, run_in_graph
from evals.judge import judge_design

EVALS_DIR = Path(__file__).parent
DEFAULT_GOLDEN = EVALS_DIR / "golden.json"
DEFAULT_BASELINE = EVALS_DIR / "baseline.json"
MAX_PAUSES = 10
AUDIT_PAGE = 500
ANSWER_QUESTIONS = 3
DEFECTS_SHOWN = 5
EXIT_REGRESSION = 1
EXIT_NO_GOLDEN = 2
# Mean input tokens per case may grow this fraction past the baseline before the eval fails.
TOKEN_TOLERANCE = 0.10
TOKEN_KINDS = ("input", "cache_read", "cache_write", "output")
PROFILE_METRIC = "profile_violations_flagged"
DESIGN_METRIC = "design_produced"
CASE_METRICS = (
    "coverage",
    "alternatives",
    "sources",
    "fact_check",
    "models_exist",
    "model_surfaces",
    "right_sizing",
    "fmea",
    "diagrams",
    "diagram_readability",
    "traceability",
    "conformance",
    "fmea_recall",
    "service_recall",
    "answer_consistency",
    "call_budget",
)
AUTO_ANSWERS: dict[str, Any] = {
    "missing_facts": "No further detail is available: assume sensible defaults and record each "
    "as an assumption.",
    "decomposition_proposal": {"decision": "approve"},
    "budget_infeasible": {"action": "accept_overrun"},
    "compliance_conflict": lambda payload: {
        "decision": "approved_exception",
        "rules": list(dict.fromkeys(violation_rule(v) for v in payload.get("violations", []))),
        "approver": "eval harness",
        "reason": "recorded so the case runs to a scored design; the conflict stays an accepted "
        "risk",
    },
}


class UnresolvedPause(Exception):
    """The graph paused for input the harness has no automatic answer for."""


@dataclass(frozen=True)
class CaseOutcome:
    """What one graph run produced, with the context the checks need."""

    design: CloudDesign | None
    source_map: SourceMap
    profile: OrgProfile = field(default_factory=OrgProfile)
    requirements: Sequence[Requirement] = ()
    complexity: str | None = None
    right_sizing_limits: dict[str, Any] | None = None
    expected_monthly_usd: float | None = None
    library: Sequence[StandardsPack] = ()
    assessments: Sequence[ControlAssessment] = ()
    exceptions: Sequence[ExceptionApproval] = ()
    accepted_risks: Sequence[AcceptedRisk] = ()
    model_catalog: Sequence[PublisherModel] | None = None
    answer_consistency: float | None = None
    error: str | None = None
    tokens: dict[str, int] = field(default_factory=dict)
    call_ceiling: int | None = None  # the run's model-call ceiling; more calls fail the case
    judgement: dict[str, float] = field(default_factory=dict)
    judge_notes: Sequence[str] = ()


@dataclass(frozen=True)
class CaseScore:
    reference_url: str
    scores: dict[str, float]
    defects: dict[str, list[str]]


@dataclass(frozen=True)
class EvalResult:
    scores: dict[str, float]
    cases: list[CaseScore]
    usage: dict[str, float] = field(default_factory=dict)
    # with repeated runs: per metric, the mean over cases of (max - min) across a case's runs
    spread: dict[str, float] = field(default_factory=dict)


CaseRunner = Callable[[GoldenCase, OrgProfile | None], Awaitable[CaseOutcome]]
RunnerFactory = Callable[[], Awaitable[tuple[CaseRunner, float]]]


def _structural_defects(o: CaseOutcome, design: CloudDesign) -> dict[str, list[str]]:
    return {
        "coverage": checks.check_coverage(design),
        "alternatives": checks.check_alternatives(design),
        "sources": checks.check_sources(design),
        "fact_check": checks.check_fact_quotes(design),
        "models_exist": checks.check_models_exist(design, o.model_catalog),
        "model_surfaces": checks.check_model_surfaces(design, o.source_map),
        "right_sizing": checks.check_right_sizing(
            design, o.complexity, o.right_sizing_limits, o.expected_monthly_usd
        ),
        "fmea": checks.check_fmea(design),
        "diagrams": checks.check_diagrams(design),
        "diagram_readability": checks.check_diagram_readability(design),
        "traceability": checks.check_traceability(design, o.requirements),
        "conformance": checks.check_conformance(design, o.library, o.assessments, o.exceptions),
        "call_budget": _over_budget(o),
    }


def _over_budget(o: CaseOutcome) -> list[str]:
    calls = o.tokens.get("model_calls")
    if o.call_ceiling is None or calls is None or calls <= o.call_ceiling:
        return []
    return [f"{calls} model calls; the ceiling is {o.call_ceiling}"]


def score_case(case: GoldenCase, outcome: CaseOutcome) -> CaseScore:
    """Score one outcome: 1.0 or 0.0 per structural check, a ratio for FMEA recall and answer
    consistency. A run that produced no design scores 0.0 on every check, so it drags every
    averaged metric (and `design_produced`) down instead of vanishing from them."""
    design = outcome.design
    if design is None:
        reason = outcome.error or "no design was produced"
        zeros = {name: 0.0 for name in (DESIGN_METRIC, *CASE_METRICS)}
        return CaseScore(case.reference_url, zeros, {DESIGN_METRIC: [reason]})
    defects = _structural_defects(outcome, design)
    scores = {DESIGN_METRIC: 1.0}
    scores |= {name: 0.0 if found else 1.0 for name, found in defects.items()}
    scores["fmea_recall"] = checks.fmea_recall(design, case.reference_failure_modes)
    scores["service_recall"] = checks.service_recall(design, case.reference_services)
    misses = {
        "fmea_recall": checks.missed_failure_modes(design, case.reference_failure_modes),
        "service_recall": checks.missed_services(design, case.reference_services),
    }
    defects |= {name: [f"missed: {m}" for m in found] for name, found in misses.items() if found}
    if outcome.answer_consistency is not None:
        scores["answer_consistency"] = outcome.answer_consistency
    scores |= outcome.judgement
    if outcome.judge_notes:
        defects["judge"] = list(outcome.judge_notes)
    return CaseScore(case.reference_url, scores, defects)


def conflict_profile(case: GoldenCase) -> OrgProfile | None:
    """A profile that bans the first service the reference design uses; None without one."""
    return (
        OrgProfile(banned_services=case.reference_services[:1]) if case.reference_services else None
    )


def _profile_flagged(outcome: CaseOutcome) -> float:
    if outcome.design is None:
        return 0.0
    flagged = checks.check_profile_violations_flagged(
        outcome.design,
        outcome.profile,
        library=outcome.library,
        accepted_risks=outcome.accepted_risks,
    )
    return 1.0 if flagged else 0.0


def _aggregate(
    case_scores: Sequence[CaseScore], profile_scores: Sequence[float]
) -> dict[str, float]:
    by_metric: dict[str, list[float]] = {}
    for c in case_scores:
        for name, value in c.scores.items():
            by_metric.setdefault(name, []).append(value)
    if profile_scores:
        by_metric[PROFILE_METRIC] = list(profile_scores)
    return {name: round(statistics.fmean(v), 4) for name, v in sorted(by_metric.items())}


async def evaluate(cases: Sequence[GoldenCase], runner: CaseRunner, repeat: int = 1) -> EvalResult:
    """Run every case `repeat` times, and the first case that names a reference service once
    more with a deliberately conflicting profile, all concurrently. Scores are means over every
    run; with `repeat` > 1 the result also reports each metric's run-to-run spread."""
    conflicting = next(((c, p) for c in cases if (p := conflict_profile(c)) is not None), None)
    repeated = [case for case in cases for _ in range(repeat)]
    runs = [runner(case, None) for case in repeated]
    if conflicting is not None:
        runs.append(runner(*conflicting))
    results = await asyncio.gather(*runs)
    outcomes = list(results[: len(repeated)])
    scored = [score_case(case, o) for case, o in zip(repeated, outcomes, strict=True)]
    profile_scores = [_profile_flagged(o) for o in results[len(repeated) :]]
    spread = run_spread(scored, repeat) if repeat > 1 else {}
    return EvalResult(_aggregate(scored, profile_scores), scored, mean_tokens(outcomes), spread)


def run_spread(scored: Sequence[CaseScore], repeat: int) -> dict[str, float]:
    """Per metric, the mean over cases of (max - min) across each case's `repeat` runs; the
    runs of one case are adjacent in `scored`."""
    gaps: dict[str, list[float]] = {}
    for start in range(0, len(scored), repeat):
        runs = scored[start : start + repeat]
        for name in sorted({n for r in runs for n in r.scores}):
            values = [r.scores[name] for r in runs if name in r.scores]
            gaps.setdefault(name, []).append(max(values) - min(values))
    return {name: round(statistics.fmean(v), 4) for name, v in gaps.items()}


def mean_tokens(outcomes: Sequence[CaseOutcome]) -> dict[str, float]:
    """Mean tokens and model calls per case over the cases that reported usage, and the share of
    input that was read from the prompt cache; {} when no case reported usage."""
    measured = [o.tokens for o in outcomes if o.tokens]
    if not measured:
        return {}
    kinds = (*TOKEN_KINDS, "model_calls")
    usage = {k: round(statistics.fmean(t.get(k, 0) for t in measured), 1) for k in kinds}
    usage["cache_read_share"] = (
        round(usage["cache_read"] / usage["input"], 4) if usage["input"] else 0.0
    )
    return usage


def find_token_regressions(
    usage: dict[str, float], baseline: dict[str, float], tolerance: float
) -> list[str]:
    """Mean input tokens per case grown more than `tolerance` (a fraction) past the baseline."""
    base, now = baseline.get("input"), usage.get("input")
    if not base or now is None or now <= base * (1 + tolerance):
        return []
    return [f"input tokens: {now:.0f} per case is above baseline {base:.0f} + {tolerance:.0%}"]


def find_regressions(
    scores: dict[str, float], baseline: dict[str, float], tolerance: float
) -> list[str]:
    """Metrics that fell more than `tolerance` below the baseline, or are no longer reported."""
    out: list[str] = []
    for name, base in sorted(baseline.items()):
        if name not in scores:
            out.append(f"{name}: not reported (baseline {base:.3f})")
        elif scores[name] < base - tolerance:
            out.append(f"{name}: {scores[name]:.3f} is below baseline {base:.3f} - {tolerance}")
    return out


def render_report(
    result: EvalResult, baseline: dict[str, float], tolerance: float, regressions: list[str]
) -> str:
    lines = ["# Evaluation report", "", f"Tolerance: {tolerance}", ""]
    lines += ["| metric | baseline | score |", "|---|---|---|"]
    for name, value in result.scores.items():
        base = f"{baseline[name]:.3f}" if name in baseline else "-"
        lines.append(f"| {name} | {base} | {value:.3f} |")
    if result.spread:
        lines += ["", "## Run-to-run spread (mean max - min per case)", "",
                  "| metric | spread |", "|---|---|"]  # fmt: skip
        lines += [f"| {k} | {v:.3f} |" for k, v in result.spread.items()]
    if result.usage:
        lines += ["", "## Token usage (mean per case)", "", "| kind | value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in result.usage.items()]
    lines += ["", "## Regressions", ""]
    lines += [f"- {r}" for r in regressions] or ["None."]
    lines += ["", "## Defects by case", ""]
    for c in result.cases:
        found = {name: d for name, d in c.defects.items() if d}
        if not found:
            continue
        lines.append(f"### {c.reference_url}")
        for name, defects in found.items():
            lines += [f"- {name}: {d}" for d in defects[:DEFECTS_SHOWN]]
            if len(defects) > DEFECTS_SHOWN:
                lines.append(f"- {name}: ... and {len(defects) - DEFECTS_SHOWN} more")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_outputs(
    result: EvalResult, report: str, out_dir: Path, run_mode: str = RUN_MODES[0]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    title, _, rest = report.partition("\n")
    marked = f"{title}\n\nRun mode: {run_mode}\n{rest}"
    (out_dir / "report.md").write_text(marked, encoding="utf-8")
    payload = {
        "run_mode": run_mode,
        "scores": result.scores,
        "usage": result.usage,
        "spread": result.spread,
        "cases": [
            {"reference_url": c.reference_url, "scores": c.scores, "defects": c.defects}
            for c in result.cases
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_baseline(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Baseline scores and token usage ({} for either when absent)."""
    if not path.is_file():
        return {}, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    scores = {k: float(v) for k, v in raw["scores"].items()}
    return scores, {k: float(v) for k, v in raw.get("usage", {}).items()}


def why_not_questions(design: CloudDesign, limit: int = ANSWER_QUESTIONS) -> list[str]:
    """ "Why not X?" for the first rejected alternative of the first `limit` decisions."""
    decided = [r for r in design.records if not r.not_needed and r.alternatives]
    return [f"Why not {r.alternatives[0].name} for {r.chosen}?" for r in decided[:limit]]


async def _answer_pauses(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> None:
    for _ in range(MAX_PAUSES):
        pauses = result.get("__interrupt__")
        if not pauses:
            return
        payload = pauses[0].value
        kind = payload.get("type")
        if kind not in AUTO_ANSWERS:
            raise UnresolvedPause(f"the graph paused for {kind!r}, which has no automatic answer")
        answer = AUTO_ANSWERS[kind]
        resume = answer(payload) if callable(answer) else answer
        result = await graph.ainvoke(Command(resume=resume), config)
    raise UnresolvedPause(f"the graph still paused after {MAX_PAUSES} automatic answers")


async def run_case_live(
    ctx: RunContext, case: GoldenCase, profile: OrgProfile | None
) -> CaseOutcome:
    """Run one case through the real graph on in-process stores (so a conflicting profile never
    outlives its run), then collect what the checks need."""
    settings = ctx.settings
    local = settings.model_copy(
        update={"secrets": settings.secrets.model_copy(update={"postgres_uri": None})}
    )
    store = make_store(local)
    if profile is not None:
        await store.aput(NS.profile(settings.org_id), PROFILE_KEY, profile.model_dump(mode="json"))
    graph = build_graph(ctx, checkpointer=InMemorySaver(), store=store)
    config = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}", "user_id": "eval"}}
    named = f"{case.requirement}\n\nDesign this on {profile_for(case.cloud).display_name}."
    first = {"messages": [HumanMessage(named)], "external_review": False}
    try:
        await _answer_pauses(graph, config, await graph.ainvoke(first, config))
    except UnresolvedPause as err:
        return CaseOutcome(design=None, source_map=source_map_for(ctx, case.cloud), error=str(err))
    except Exception as err:  # one crashed case must not discard the concurrent cases' results
        error = f"{type(err).__name__}: {err}"
        return CaseOutcome(design=None, source_map=source_map_for(ctx, case.cloud), error=error)
    finally:
        try:
            await save_audit(store, settings, config["configurable"]["thread_id"])
        except Exception as err:  # the case's own outcome matters more than its audit file
            print(f"audit not saved: {type(err).__name__}: {err}", file=sys.stderr)
    state = (await graph.aget_state(config)).values
    design: CloudDesign | None = state.get("design")
    if design is None:
        package = state.get("package_path") or "none"
        error = state.get("error") or f"no design was produced (package: {package})"
        return CaseOutcome(
            design=None, source_map=source_map_for(ctx, case.cloud), error=str(error)
        )
    return await _collect(ctx, case, graph, config, store, state, design, profile)


async def save_audit(store: Any, settings: Any, thread_id: str) -> Path:
    """Write the run's audit trail (agent and tool events, timestamped) to
    `<output_dir>/live/audit/<thread>.jsonl`, so a slow case can be explained after the run."""
    path = Path(settings.output_dir) / "live" / "audit" / f"{thread_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    namespace = NS.audit(settings.org_id, thread_id)
    lines: list[str] = []
    while page := await store.asearch(namespace, limit=AUDIT_PAGE, offset=len(lines)):
        lines += [json.dumps({"key": item.key, **item.value}, default=str) for item in page]
    path.write_text("".join(f"{line}\n" for line in sorted(lines)))
    return path


async def _library(
    ctx: RunContext, store: Any, profile: OrgProfile, cloud: Cloud
) -> list[StandardsPack]:
    """The packs the run was reviewed against: the org's library with its own cloud's framework
    only, as the design stages load it."""
    loaded = ctx.library_for(store, profile, ctx.settings.org_id)
    return library_for_cloud(await loaded if inspect.isawaitable(loaded) else loaded, cloud)


async def _collect(
    ctx: RunContext,
    case: GoldenCase,
    graph: Any,
    config: dict[str, Any],
    store: Any,
    state: dict[str, Any],
    design: CloudDesign,
    conflict: OrgProfile | None,
) -> CaseOutcome:
    complexity = state.get("complexity")
    profile = effective_profile(state) if "profile" in state else (conflict or OrgProfile())
    cost = state.get("cost")
    requirements = await RequirementRegistry(ctx.settings.org_id).list(
        store, project_id=state["project_id"]
    )
    monthly = None if cost is None or not cost.by_record else expected_monthly_usd(cost)
    unpriced = 0 if cost is None else sum(e.source_url == UNVERIFIED for e in cost.evidence)
    consistency = None
    judgement: dict[str, float] = {}
    notes: list[str] = []
    if conflict is None:
        consistency = await checks.check_answer_consistency(
            graph, config["configurable"]["thread_id"], why_not_questions(design)
        )
        thread = config["configurable"]["thread_id"]
        identity = {"thread_id": f"{thread}-judge", "project_id": state["project_id"]}
        judgement, notes = await run_in_graph(
            ctx,
            lambda: judge_design(ctx, case, design, monthly, unpriced=unpriced),
            store=store,
            identity=identity,
        )
    return CaseOutcome(
        design=design,
        source_map=source_map_for(ctx, case.cloud),
        profile=profile,
        requirements=requirements,
        complexity=complexity,
        right_sizing_limits=load_thresholds(ctx.settings).get("right_sizing", {}).get(complexity),
        expected_monthly_usd=monthly,
        library=await _library(ctx, store, profile, case.cloud),
        assessments=state.get("assessments") or [],
        exceptions=state.get("exceptions") or [],
        accepted_risks=state.get("accepted_risks") or [],
        model_catalog=await tools_for(ctx, case.cloud).catalog_models(),
        answer_consistency=consistency,
        tokens=await _run_tokens(ctx, store, config, state),
        call_ceiling=ctx.settings.resilience.run_model_call_ceiling,
        judgement=judgement,
        judge_notes=notes,
    )


async def _run_tokens(
    ctx: RunContext, store: Any, config: dict[str, Any], state: dict[str, Any]
) -> dict[str, int]:
    """The run's model token totals and model call count from its budget records."""
    thread_id = config["configurable"]["thread_id"]
    run_seq = state.get("run_seq", 0)
    spend = await ctx.budget.summary(store, ctx.settings.org_id, thread_id, run_seq)
    return {**{k: int(v) for k, v in spend["tokens"].items()}, "model_calls": int(spend["calls"])}


async def live_runner_factory() -> tuple[CaseRunner, float]:
    settings = load_settings()
    ctx = await production_context(settings)

    async def run(case: GoldenCase, profile: OrgProfile | None) -> CaseOutcome:
        return await run_case_live(ctx, case, profile)

    tolerance = float(load_thresholds(settings)["eval"]["regression_tolerance"])
    return run, tolerance


async def _main(args: argparse.Namespace, factory: RunnerFactory) -> int:
    if os.environ.get("CSA_LIVE") != "1":
        print("SKIPPED: the evaluation calls live models; set CSA_LIVE=1 with model keys")
        return 0
    if not args.golden.is_file():
        print(f"no golden set at {args.golden}; run `python -m evals.build_golden` first")
        return EXIT_NO_GOLDEN
    runner, configured = await factory()
    tolerance = configured if args.tolerance is None else args.tolerance
    result = await evaluate(load_golden(args.golden), runner, repeat=args.repeat)
    baseline, baseline_usage = _load_baseline(args.baseline)
    regressions = (
        []
        if args.write_baseline
        else find_regressions(result.scores, baseline, tolerance)
        + find_token_regressions(result.usage, baseline_usage, args.token_tolerance)
    )
    report = render_report(result, baseline, tolerance, regressions)
    mode = load_settings().run_mode
    write_outputs(result, report, args.out_dir, run_mode=mode)
    if args.write_baseline:
        payload = {"scores": result.scores, "usage": result.usage}
        args.baseline.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote baseline to {args.baseline}")
    for line in regressions:
        print(f"REGRESSION {line}")
    return EXIT_REGRESSION if regressions else 0


def main(argv: Sequence[str] | None = None, factory: RunnerFactory = live_runner_factory) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the design graph on the golden set")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out-dir", type=Path, default=EVALS_DIR)
    parser.add_argument("--tolerance", type=float, default=None)
    parser.add_argument("--token-tolerance", type=float, default=TOKEN_TOLERANCE)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument(
        "--repeat", type=int, default=1, help="run each case N times and report the spread"
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    return asyncio.run(_main(args, factory))


if __name__ == "__main__":
    sys.exit(main())
