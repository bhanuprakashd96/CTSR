from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.config import Settings
from csa.context import build_context
from csa.graph.state import DesignState
from csa.grounding.aws_backend import AwsBackend
from csa.grounding.azure_backend import AzureBackend
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.prompts import PromptRegistry
from csa.requirements.intake import IntakeAssessment, RelatedRequirement
from csa.requirements.registry import RequirementRegistry
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea
from csa.schemas.design import AcceptedRisk, CloudDesign, CostEstimate, PillarFinding
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from csa.stages.cost_review import (
    PILLARS,
    CheapestOption,
    CostLine,
    CostOutput,
    PillarOutput,
    _billed_services,
    _line_defects,
    _service_prices,
    apply_discounts,
    cost_driving_areas,
    cost_review_node,
)
from csa.stages.gates import budget_gate_node, requirement_placement_node
from tests.conftest import REPO_ROOT
from tests.fakes import FakeAgentRunner
from tests.grounding.conftest import RUN_PAGE, VENDORS, evidence
from tests.stages.conftest import BRIEF, MakeGroundedCtx, cfg, pause, stage_record

TIERS = ("low", "expected", "peak")
CHEAPEST = CheapestOption(description="Cloud Run only, no GKE", expected_monthly_usd=400.0)
RUN = "cloud_design-run"
SQL = "cloud_design-sql"
BQ = "cloud_design-bq"


def design() -> CloudDesign:
    return CloudDesign(
        cloud="gcp",
        records=[
            stage_record("cloud_design", id=RUN, layer=CoverageArea.compute_model),
            stage_record("cloud_design", id=SQL, layer=CoverageArea.operational_db),
            stage_record("cloud_design", id=BQ, layer=CoverageArea.analytical_db),
        ],
    )


def line(record_id: str, expected: float | None, service: str = "Cloud Run") -> CostLine:
    usd = (
        None
        if expected is None
        else {"low": expected / 2, "expected": expected, "peak": expected * 2}
    )
    ev = [evidence(RUN_PAGE, "price")] if usd else []
    return CostLine(
        record_id=record_id, service=service, monthly_usd=usd, assumption="1M req", evidence=ev
    )


def cost_out(
    run: float | None = 600.0, sql: float | None = 300.0, bq: float | None = 100.0
) -> CostOutput:
    return CostOutput(
        lines=[
            line(RUN, run, "Cloud Run"),
            line(SQL, sql, "Cloud SQL"),
            line(BQ, bq, "BigQuery"),
        ]
    )


def pillars(*, skip: str | None = None) -> PillarOutput:
    return PillarOutput(
        findings=[
            PillarFinding(pillar=p, finding=f"{p} ok", record_ids=[RUN], severity="info")
            for p in PILLARS
            if p != skip
        ]
    )


async def review(
    make_grounded_ctx: MakeGroundedCtx,
    run_node: Callable[..., Any],
    script: dict[str, list[Any]],
    **state: Any,
) -> tuple[dict[str, Any], FakeAgentRunner]:
    ctx, runner = make_grounded_ctx(script)
    result = await run_node(cost_review_node, ctx, design=design(), **state)
    return result, runner


def test_service_discount_beats_the_wildcard() -> None:
    got = apply_discounts(
        {"Cloud Run": 100.0, "BigQuery": 200.0, "Cloud SQL": 50.0},
        {"*": 0.1, "BigQuery": 0.5},
    )
    assert got == pytest.approx({"Cloud Run": 90.0, "BigQuery": 100.0, "Cloud SQL": 45.0})


def test_no_discount_leaves_prices_and_bad_rates_are_rejected() -> None:
    assert apply_discounts({"Cloud Run": 10.0}, {"BigQuery": 0.5}) == {"Cloud Run": 10.0}
    with pytest.raises(ValueError, match="between 0 and 1"):
        apply_discounts({"Cloud Run": 10.0}, {"*": 1.5})


async def test_tiers_by_record_and_discounted_totals(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, runner = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [cost_out()], "solution_architect": [pillars()]},
        profile=OrgProfile(discounts={"*": 0.1, "BigQuery": 0.5}, budget_monthly_usd=2000),
    )
    cost = result["cost"]
    assert cost.list_price_monthly_usd == {"low": 500.0, "expected": 1000.0, "peak": 2000.0}
    assert cost.discounted_monthly_usd == pytest.approx(
        {"low": 430.0, "expected": 860.0, "peak": 1720.0}
    )
    assert cost.by_record[RUN] == {"low": 300.0, "expected": 600.0, "peak": 1200.0}
    assert cost.within_budget is True
    assert result["budget_conflict"] is None
    assert [c[0] for c in runner.calls] == ["finops", "solution_architect"]
    assert "gcp_price_lookup" in runner.calls[0][4]


async def test_a_missing_price_is_unverified_and_the_run_continues(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, _ = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [cost_out(bq=None)], "solution_architect": [pillars()]},
        profile=OrgProfile(budget_monthly_usd=5000),
    )
    cost = result["cost"]
    assert BQ not in cost.by_record
    assert cost.list_price_monthly_usd["expected"] == 900.0
    assert cost.within_budget is None
    unverified = [e for e in cost.evidence if e.source_url == "UNVERIFIED"]
    assert len(unverified) == 1 and BQ in unverified[0].claim
    assert any("UNVERIFIED" in n and BQ in n for n in result["stage_notes"])
    assert len(result["pillar_review"]) == 6


async def test_six_pillars_are_covered_and_a_missing_one_is_revised(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, runner = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [cost_out()], "solution_architect": [pillars(skip="sustainability"), pillars()]},
    )
    assert {f.pillar for f in result["pillar_review"]} == set(PILLARS) and len(PILLARS) == 6
    assert "sustainability" in runner.calls[2][2]
    assert result.get("stage_notes", []) == []


async def test_uncovered_pillar_after_the_revision_becomes_a_stage_note(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    bad = pillars(skip="cost")
    result, _ = await review(
        make_grounded_ctx, run_node, {"finops": [cost_out()], "solution_architect": [bad, bad]}
    )
    assert any("cost" in n and "pillar" in n for n in result["stage_notes"])


async def test_cost_lines_are_checked_and_revised_once(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    bad = CostOutput(lines=[line("nope", 10.0), line(RUN, 600.0), line(RUN, 1.0), line(SQL, 300.0)])
    result, runner = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [bad, cost_out()], "solution_architect": [pillars()]},
    )
    revision = runner.calls[1][2]
    assert "nope: not a design record" in revision
    assert f"{RUN}: more than one cost line" in revision
    assert f"{BQ}: no cost line" in revision
    assert result["cost"].by_record.keys() == {RUN, SQL, BQ}


async def test_priced_line_needs_price_evidence_and_all_tiers(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    no_evidence = CostLine(
        record_id=RUN,
        service="Cloud Run",
        monthly_usd={"expected": 5.0},
        assumption="a",
        evidence=[],
    )
    bad = CostOutput(lines=[no_evidence, line(SQL, 3.0), line(BQ, 3.0)])
    _, runner = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [bad, cost_out()], "solution_architect": [pillars()]},
    )
    revision = runner.calls[1][2]
    assert f"{RUN}: priced without price evidence" in revision
    assert f"{RUN}: tiers must be" in revision


async def test_over_budget_asks_for_the_cheapest_variant_then_sets_the_conflict(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, runner = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [cost_out(), CHEAPEST], "solution_architect": [pillars()]},
        profile=OrgProfile(budget_monthly_usd=800),
    )
    assert result["cost"].within_budget is False
    assert result["budget_conflict"] == {
        "gap_usd": 200.0,
        "cheapest_option": {"description": CHEAPEST.description, "expected_monthly_usd": 400.0},
    }
    assert [c[0] for c in runner.calls] == ["finops", "solution_architect", "finops"]
    assert runner.calls[2][3] is CheapestOption


async def test_budget_override_in_the_profile_overrides_is_used(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    result, _ = await review(
        make_grounded_ctx,
        run_node,
        {"finops": [cost_out()], "solution_architect": [pillars()]},
        profile=OrgProfile(budget_monthly_usd=100),
        profile_overrides={"budget_monthly_usd": 1000},
    )
    assert result["budget_conflict"] is None and result["cost"].within_budget is True


@pytest.mark.parametrize(("accepted", "paused"), [(200.0, False), (250.0, False), (199.0, True)])
async def test_accepted_overrun_at_or_above_the_gap_does_not_pause_again(
    make_grounded_ctx: MakeGroundedCtx,
    run_node: Callable[..., Any],
    accepted: float,
    paused: bool,
) -> None:
    script: dict[str, list[Any]] = {"finops": [cost_out()], "solution_architect": [pillars()]}
    if paused:
        script["finops"].append(CHEAPEST)
    result, runner = await review(
        make_grounded_ctx,
        run_node,
        script,
        profile=OrgProfile(budget_monthly_usd=800),
        budget_decision={"action": "accept_overrun", "accepted_gap_usd": accepted},
    )
    assert (result["budget_conflict"] is not None) is paused
    assert [c[0] for c in runner.calls].count("finops") == (2 if paused else 1)


def estimate(by_record: dict[str, float]) -> CostEstimate:
    return CostEstimate(
        list_price_monthly_usd={"expected": sum(by_record.values())},
        by_record={k: {"expected": v} for k, v in by_record.items()},
        evidence=[],
    )


def test_cost_driving_areas_cover_eighty_percent_highest_first() -> None:
    cost = estimate({RUN: 600.0, SQL: 250.0, BQ: 150.0})
    assert cost_driving_areas(cost, design()) == [
        CoverageArea.compute_model,
        CoverageArea.operational_db,
    ]
    assert cost_driving_areas(estimate({RUN: 800.0, SQL: 150.0, BQ: 50.0}), design()) == [
        CoverageArea.compute_model
    ]


def test_cost_driving_areas_dedupe_layers_and_ignore_unknown_records() -> None:
    d = CloudDesign(
        cloud="gcp",
        records=[
            stage_record("cloud_design", id="a", layer=CoverageArea.storage),
            stage_record("cloud_design", id="b", layer=CoverageArea.storage),
            stage_record("cloud_design", id="c", layer=CoverageArea.cdn),
        ],
    )
    cost = estimate({"a": 40.0, "b": 30.0, "c": 30.0, "ghost": 500.0})
    assert cost_driving_areas(cost, d) == [CoverageArea.storage, CoverageArea.cdn]
    assert cost_driving_areas(estimate({}), d) == []


# --- budget gate -------------------------------------------------------------------------------


def gate_graph(
    make_grounded_ctx: MakeGroundedCtx, script: dict[str, list[Any]], store: InMemoryStore
) -> tuple[Any, FakeAgentRunner]:
    ctx, runner = make_grounded_ctx(script)

    async def stub(state: DesignState) -> dict[str, Any]:
        return {}

    async def review_board(state: DesignState) -> Command[Any]:
        seen = state.get("stage_notes", [])
        if "board-looped" in seen:
            return Command(update={"stage_notes": ["board-done"]}, goto=END)
        return Command(update={"stage_notes": ["board-looped"]}, goto="cost_review")

    async def framing(state: DesignState) -> dict[str, Any]:
        return {"stage_notes": ["reached:framing"]}

    async def cloud_design(state: DesignState) -> dict[str, Any]:
        return {"stage_notes": ["reached:cloud_design"]}

    graph = StateGraph(DesignState)
    graph.add_node("cost_review", partial(cost_review_node, ctx=ctx))
    graph.add_node("budget_gate", partial(budget_gate_node, ctx=ctx))
    graph.add_node("requirement_placement", partial(requirement_placement_node, ctx=ctx))
    graph.add_node("review_board", review_board)
    graph.add_node("framing", framing)
    graph.add_node("cloud_design", cloud_design)
    graph.add_edge(START, "cost_review")
    graph.add_conditional_edges(
        "cost_review",
        lambda s: "budget_gate" if s.get("budget_conflict") else "review_board",
        ["budget_gate", "review_board"],
    )
    graph.add_edge("framing", END)
    graph.add_edge("cloud_design", END)
    return graph.compile(checkpointer=InMemorySaver(), store=store), runner


def gate_input(**over: Any) -> dict[str, Any]:
    return {
        "org_id": "default",
        "project_id": "p1",
        "requirement": "Build it",
        "profile": OrgProfile(budget_monthly_usd=800),
        "brief": BRIEF,
        "design": design(),
        **over,
    }


@pytest.fixture
def paused_gate(make_grounded_ctx: MakeGroundedCtx, store: InMemoryStore) -> Callable[..., Any]:
    async def go(
        extra_script: dict[str, list[Any]] | None = None, **state: Any
    ) -> tuple[Any, FakeAgentRunner]:
        script: dict[str, list[Any]] = {
            "finops": [cost_out(), CHEAPEST, *(extra_script or {}).get("finops", [])],
            "solution_architect": [pillars(), pillars()],
            "requirements_analyst": (extra_script or {}).get("requirements_analyst", []),
        }
        graph, runner = gate_graph(make_grounded_ctx, script, store)
        first = await graph.ainvoke(gate_input(**state), cfg())
        value = pause(first)
        assert value["type"] == "budget_infeasible"
        assert value["gap_usd"] == 200.0
        assert value["cheapest_option"]["description"] == CHEAPEST.description
        assert value["budget_monthly_usd"] == 800
        assert value["expected_monthly_usd"] == 1000.0
        return graph, runner

    return go


async def test_accept_overrun_records_the_risk_and_the_next_cost_pass_does_not_pause(
    paused_gate: Callable[..., Any], store: InMemoryStore
) -> None:
    graph, runner = await paused_gate({"finops": [cost_out()]})
    done = await graph.ainvoke(Command(resume={"action": "accept_overrun"}), cfg())

    assert "__interrupt__" not in done
    assert done["budget_decision"] == {"action": "accept_overrun", "accepted_gap_usd": 200.0}
    [risk] = done["accepted_risks"]
    assert risk.source == "budget" and "200.00" in risk.text
    assert done["stage_notes"][-2:] == ["board-looped", "board-done"]
    assert done["budget_conflict"] is None
    assert [c[0] for c in runner.calls].count(
        "finops"
    ) == 3  # pass 1: cost + cheapest; pass 2: cost


async def test_a_new_accepted_overrun_replaces_the_stale_one(
    paused_gate: Callable[..., Any],
) -> None:
    stale = AcceptedRisk(id="risk:budget:100.00", text="old overrun", owner="requester",
                         source="budget", record_ids=[])  # fmt: skip
    other = AcceptedRisk(id="risk:x", text="other", owner="ciso", source="fmea", record_ids=[])
    graph, _ = await paused_gate({"finops": [cost_out()]}, accepted_risks=[stale, other])
    done = await graph.ainvoke(Command(resume={"action": "accept_overrun"}), cfg())
    assert [r.id for r in done["accepted_risks"]] == ["risk:x", "risk:budget:200.00"]


async def test_resuming_the_gate_does_not_rerun_cost(paused_gate: Callable[..., Any]) -> None:
    graph, runner = await paused_gate()
    before = len(runner.calls)
    await graph.ainvoke(Command(resume={"action": "new_budget", "monthly_usd": 1500}), cfg())
    assert len(runner.calls) == before


async def test_new_budget_reruns_design_for_the_cost_driving_areas(
    paused_gate: Callable[..., Any],
) -> None:
    graph, _ = await paused_gate()
    done = await graph.ainvoke(Command(resume={"action": "new_budget", "monthly_usd": 500}), cfg())

    assert done["profile_overrides"] == {"budget_monthly_usd": 500}
    assert done["budget_decision"] == {"action": "new_budget", "monthly_usd": 500}
    assert done["start_stage"] == "cloud_design"
    assert done["rerun_areas"] == ["compute_model", "operational_db"]
    assert done["stage_notes"][-1] == "reached:cloud_design"
    assert done["cost"] is None and done["pillar_review"] == []  # the old estimate is stale
    assert done["design"] is not None  # kept: the design stage revises it


async def test_reduce_scope_is_placed_by_intake_then_goes_to_framing(
    paused_gate: Callable[..., Any], store: InMemoryStore
) -> None:
    await RequirementRegistry("default").register(
        store, "Show an analytics dashboard", "functional", "p1", "chat", idem_key="k"
    )
    cut = IntakeAssessment(
        related=[
            RelatedRequirement(requirement_id="REQ-001", relationship="conflicts", reason="cut")
        ],
        placement="existing_project",
    )
    graph, _ = await paused_gate({"requirements_analyst": [cut]})
    text = "drop the analytics dashboard"
    placing = await graph.ainvoke(
        Command(resume={"action": "reduce_scope", "text": f"  {text} "}), cfg()
    )
    value = pause(placing)
    assert value["type"] == "requirement_placement"
    assert value["conflicts"][0]["existing"] == "Show an analytics dashboard"

    done = await graph.ainvoke(Command(resume={"decision": "accept"}), cfg())

    assert done["budget_decision"] == {"action": "reduce_scope", "text": text}
    assert done["requirement"] == f"Build it\n\nScope reduction: {text}"
    assert done["stage_notes"][-1] == "reached:framing"


async def test_rejected_scope_reduction_asks_the_budget_question_again(
    paused_gate: Callable[..., Any], store: InMemoryStore
) -> None:
    graph, _ = await paused_gate({"finops": [cost_out()]})
    placing = await graph.ainvoke(
        Command(resume={"action": "reduce_scope", "text": "drop the dashboard"}), cfg()
    )
    assert pause(placing)["type"] == "requirement_placement"

    again = await graph.ainvoke(Command(resume={"decision": "reject"}), cfg())

    assert pause(again)["type"] == "budget_infeasible"
    assert "not applied" in again["messages"][-1].content
    assert await RequirementRegistry("default").list(store) == []
    done = await graph.ainvoke(Command(resume={"action": "accept_overrun"}), cfg())
    assert done["stage_notes"][-1] == "board-done"


async def test_two_scope_reductions_in_one_run_register_both(
    paused_gate: Callable[..., Any], store: InMemoryStore
) -> None:
    await RequirementRegistry("default").register(
        store, "Show an analytics dashboard", "functional", "p1", "chat", idem_key="k"
    )
    cut = IntakeAssessment(
        related=[RelatedRequirement(requirement_id="REQ-001", relationship="extends", reason="")],
        placement="existing_project",
    )
    graph, _ = await paused_gate({"requirements_analyst": [cut, cut]})
    texts = ["drop the dashboard", "use a smaller database"]
    for text in texts:
        await graph.ainvoke(Command(resume={"action": "reduce_scope", "text": text}), cfg())
        await graph.ainvoke(Command(resume={"decision": "accept"}), cfg())
        # Same run again: the budget gate re-fires before the run sequence moves on.
        await graph.aupdate_state(cfg(), {}, as_node="cost_review")
        assert pause(await graph.ainvoke(None, cfg()))["type"] == "budget_infeasible"

    registered = [r.text for r in await RequirementRegistry("default").list(store)]
    assert registered == ["Show an analytics dashboard", *texts]


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "nonsense"},
        {"action": "new_budget"},
        {"action": "new_budget", "monthly_usd": -5},
        {"action": "reduce_scope", "text": "  "},
    ],
)
async def test_invalid_resume_pauses_again_with_the_error(
    paused_gate: Callable[..., Any], bad: dict[str, Any]
) -> None:
    graph, _ = await paused_gate()
    again = await graph.ainvoke(Command(resume=bad), cfg())
    value = pause(again)
    assert value["type"] == "budget_infeasible" and value["error"]


def test_settings_fixture_has_the_cost_tiers(s: Settings) -> None:
    assert s.cost.tiers == TIERS


@pytest.mark.parametrize(("cloud", "other"), [("aws", "azure"), ("azure", "aws")])
async def test_finops_prices_with_the_run_cloud_tool(
    s: Settings, http: httpx.AsyncClient, run_node: Callable[..., Any], cloud: Cloud, other: str
) -> None:
    runner = FakeAgentRunner({"finops": [cost_out()], "solution_architect": [pillars()]})
    cloud_map = SourceMap.load(REPO_ROOT / "config" / "sources" / f"{cloud}.yaml")
    backend = (
        AwsBackend(docs_tools=[], pricing=None, bedrock=None)
        if cloud == "aws"
        else AzureBackend(http)
    )
    box = GroundingTools(
        s,
        cloud=cloud,
        backend=backend,
        source_maps={cloud: cloud_map},
        vendors=VENDORS,
        client=http,
    )
    ctx = build_context(
        s,
        runner=runner,
        tools={cloud: box},
        skills=SkillRegistry(s),
        prompts=PromptRegistry(),
        source_maps={cloud: cloud_map},
        library_for=lambda *_: [],
    )
    await run_node(cost_review_node, ctx, design=design(), cloud=cloud)
    _, system, _, _, tools = runner.calls[0]
    assert f"{cloud}_price_lookup" in tools
    assert f"{other}_price_lookup" not in tools and "gcp_price_lookup" not in tools
    assert f"{cloud}-cost-estimation" in system and "gcp-cost-estimation" not in system
    assert f'provider="{cloud}"' in system


class PriceRecorder(AzureBackend):
    """An Azure backend whose price list is canned: one SKU per (service, query) it knows."""

    def __init__(self, http: httpx.AsyncClient, known: dict[tuple[str, str | None], str]) -> None:
        super().__init__(http)
        self.known = known
        self.asked: list[tuple[str, str | None, str | None]] = []

    async def price_lookup(
        self, service: str, region: str | None, query: str | None, limit: int
    ) -> str:
        self.asked.append((service, region, query))
        sku = self.known.get((service, query))
        items = [{"skuName": sku, "retailPrice": 0.075, "unitOfMeasure": "1 Hour"}] if sku else []
        url = f"https://prices.azure.com/api/retail/prices?service={service}"
        return json.dumps({"service": service, "source_url": url, "items": items})


async def test_smart_finops_gets_price_facts_for_each_billed_service_without_tools(
    s: Settings,
    http: httpx.AsyncClient,
    run_node: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_pages(*_: Any) -> list[Any]:
        return []

    monkeypatch.setattr("csa.stages.grounded.stage_pack", no_pages)
    backend = PriceRecorder(http, {("Azure App Service", "B1"): "B1", ("SQL Database", None): "S0"})
    cloud_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "azure.yaml")
    box = GroundingTools(
        s, cloud="azure", backend=backend, source_maps={"azure": cloud_map}, vendors=VENDORS,
        client=http,
    )  # fmt: skip
    synth = s.model_copy(update={"design": s.design.model_copy(update={"pipeline": "synthesis"})})
    runner = FakeAgentRunner({"finops": [cost_out()], "solution_architect": [pillars()]})
    ctx = build_context(
        synth, runner=runner, tools={"azure": box}, skills=SkillRegistry(synth),
        prompts=PromptRegistry(), source_maps={"azure": cloud_map}, library_for=lambda *_: [],
    )  # fmt: skip
    billed = CloudDesign(
        cloud="azure",
        records=[
            stage_record("cloud_design", id=RUN, layer=CoverageArea.compute_model,
                         chosen="App Service Basic B1 Linux", catalog_ids=["Azure App Service"]),
            stage_record("cloud_design", id=SQL, layer=CoverageArea.operational_db,
                         chosen="Azure SQL serverless", catalog_ids=["SQL Database"]),
            stage_record("cloud_design", id=BQ, layer=CoverageArea.analytical_db,
                         chosen="none", catalog_ids=["Azure Synapse"], not_needed=True),
        ],
    )  # fmt: skip
    await run_node(
        cost_review_node, ctx, design=billed, cloud="azure",
        profile=OrgProfile(approved_regions=["eastus"]),
    )  # fmt: skip
    role, _, user, _, tools = runner.calls[0]
    assert role == "finops" and tools == []
    assert "## Price facts" in user
    assert '"skuName": "B1"' in user and '"skuName": "S0"' in user
    assert "?service=SQL Database" in user
    asked = {(svc, q) for svc, region, q in backend.asked if region == "eastus"}
    assert ("Azure App Service", "B1") in asked and ("SQL Database", None) in asked
    assert all(svc != "Azure Synapse" for svc, _, _ in backend.asked)


def test_price_hints_name_skus_tiers_and_products_beyond_the_service() -> None:
    billed = CloudDesign(
        cloud="azure",
        records=[
            stage_record("cloud_design", id=RUN, chosen="App Service Basic B1 Linux",
                         catalog_ids=["Azure App Service"]),
            stage_record("cloud_design", id=SQL, chosen="Azure SQL (serverless, auto-pause)",
                         catalog_ids=["SQL Database"]),
            stage_record("cloud_design", id=BQ, chosen="Log Analytics workspace with a cap",
                         catalog_ids=["Azure Monitor"]),
        ],
    )  # fmt: skip
    hints = _billed_services(billed)
    assert hints["Azure App Service"][0] == "B1" and "basic" in hints["Azure App Service"]
    assert hints["SQL Database"] == ["serverless"]
    assert hints["Azure Monitor"] == ["Log Analytics"]


async def test_price_facts_use_the_cloud_price_region_when_no_region_is_approved(
    s: Settings,
    http: httpx.AsyncClient,
    run_node: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_pages(*_: Any) -> list[Any]:
        return []

    monkeypatch.setattr("csa.stages.grounded.stage_pack", no_pages)
    backend = PriceRecorder(http, {("SQL Database", None): "S0"})
    cloud_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "azure.yaml")
    box = GroundingTools(
        s, cloud="azure", backend=backend, source_maps={"azure": cloud_map}, vendors=VENDORS,
        client=http,
    )  # fmt: skip
    synth = s.model_copy(update={"design": s.design.model_copy(update={"pipeline": "synthesis"})})
    only_sql = CostOutput(lines=[line(RUN, 300.0, "SQL Database")])
    runner = FakeAgentRunner({"finops": [only_sql], "solution_architect": [pillars()]})
    ctx = build_context(
        synth, runner=runner, tools={"azure": box}, skills=SkillRegistry(synth),
        prompts=PromptRegistry(), source_maps={"azure": cloud_map}, library_for=lambda *_: [],
    )  # fmt: skip
    billed = CloudDesign(
        cloud="azure",
        records=[
            stage_record("cloud_design", id=RUN, chosen="Azure SQL", catalog_ids=["SQL Database"])
        ],
    )  # fmt: skip
    await run_node(cost_review_node, ctx, design=billed, cloud="azure", profile=OrgProfile())
    assert {region for _, region, _ in backend.asked} == {"eastus"}
    assert "region `eastus`" in runner.calls[0][2]


def test_a_zero_line_needs_no_price_evidence_only_when_its_record_bills_nothing() -> None:
    practice = stage_record("cloud_design", id=RUN, chosen="Polly retries", catalog_ids=[])
    billed = stage_record("cloud_design", id=SQL, chosen="Azure SQL", catalog_ids=["SQL Database"])
    zero = {t: 0.0 for t in TIERS}
    lines = CostOutput(
        lines=[
            CostLine(record_id=RUN, service="Polly", monthly_usd=zero, assumption="library"),
            CostLine(record_id=SQL, service="SQL Database", monthly_usd=zero, assumption="free"),
        ]
    )
    found = _line_defects(lines, CloudDesign(cloud="azure", records=[practice, billed]), TIERS)
    assert found == [f"{SQL}: priced without price evidence"]


def test_a_sku_hint_also_tries_the_spaced_form_the_price_list_uses() -> None:
    billed = CloudDesign(
        cloud="azure",
        records=[stage_record("cloud_design", id=RUN, chosen="Premium v3 P1v3, 3 instances",
                              catalog_ids=["Azure App Service"])],
    )  # fmt: skip
    assert _billed_services(billed)["Azure App Service"][:2] == ["P1v3", "P1 v3"]


async def test_finops_sees_which_records_bill_a_catalog_service(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any]
) -> None:
    _, runner = await review(
        make_grounded_ctx, run_node, {"finops": [cost_out()], "solution_architect": [pillars()]}
    )
    assert '"catalog_ids":' in runner.calls[0][2]


def test_sku_hints_come_first_across_records_and_every_billed_service_is_priced() -> None:
    records = [
        stage_record("cloud_design", id=f"r{i}", chosen=f"Standard tier Product{i}",
                     catalog_ids=[f"Service {i}"])
        for i in range(12)
    ] + [
        stage_record("cloud_design", id="a", chosen="Basic serverless Log Analytics plan",
                     catalog_ids=["Service 0"]),
        stage_record("cloud_design", id="b", chosen="Premium v3 P1v3", catalog_ids=["Service 0"]),
    ]  # fmt: skip
    hints = _billed_services(CloudDesign(cloud="azure", records=records))
    assert len(hints) == 12
    assert hints["Service 0"][:2] == ["P1v3", "P1 v3"]


async def test_a_product_hint_with_no_rows_is_looked_up_as_its_own_service(
    s: Settings, http: httpx.AsyncClient
) -> None:
    backend = PriceRecorder(http, {("Log Analytics", None): "Analytics Logs"})
    cloud_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "azure.yaml")
    box = GroundingTools(
        s, cloud="azure", backend=backend, source_maps={"azure": cloud_map}, vendors=VENDORS,
        client=http,
    )  # fmt: skip
    text = await _service_prices(
        box["azure_price_lookup"], "Azure Monitor", "eastus", ["Log Analytics"]
    )
    assert '"skuName": "Analytics Logs"' in text
    assert ("Azure Monitor", "eastus", "Log Analytics") in backend.asked


async def test_the_defects_a_stage_is_revised_for_are_saved_for_diagnosis(
    make_grounded_ctx: MakeGroundedCtx, run_node: Callable[..., Any], tmp_path: Any
) -> None:
    import dataclasses

    from csa.runtime.stage_cache import intermediate_dir

    no_evidence = CostLine(
        record_id=RUN, service="Cloud Run", monthly_usd={t: 5.0 for t in TIERS}, assumption="a"
    )
    bad = CostOutput(lines=[no_evidence, line(SQL, 3.0), line(BQ, 3.0)])
    ctx, _ = make_grounded_ctx({"finops": [bad, cost_out()], "solution_architect": [pillars()]})
    cache = ctx.settings.cache.model_copy(update={"save_intermediate": True})
    own = ctx.settings.model_copy(update={"cache": cache, "output_dir": str(tmp_path)})
    ctx = dataclasses.replace(ctx, settings=own)
    result = await run_node(cost_review_node, ctx, design=design())
    saved = intermediate_dir(own, result.get("project_id") or "p1", 0)
    files = list(saved.parent.parent.rglob("grounded_rev_finops_CostOutput_defects.json"))
    assert files and f"{RUN}: priced without price evidence" in files[0].read_text()


def test_a_zero_line_costed_in_another_priced_line_needs_no_price_evidence() -> None:
    sql = stage_record("cloud_design", id=SQL, chosen="Azure SQL", catalog_ids=["SQL Database"])
    scale = stage_record("cloud_design", id=RUN, chosen="same DB", catalog_ids=["SQL Database"])
    lone = stage_record("cloud_design", id=BQ, chosen="Synapse", catalog_ids=["Azure Synapse"])
    zero = {t: 0.0 for t in TIERS}
    lines = CostOutput(
        lines=[
            line(SQL, 30.0, "SQL Database"),
            CostLine(record_id=RUN, service="SQL Database", monthly_usd=zero, assumption="in SQL"),
            CostLine(record_id=BQ, service="Azure Synapse", monthly_usd=zero, assumption="free"),
        ]
    )
    found = _line_defects(lines, CloudDesign(cloud="azure", records=[sql, scale, lone]), TIERS)
    assert found == [f"{BQ}: priced without price evidence"]


def test_a_zero_line_that_names_the_line_it_is_costed_in_needs_no_price_evidence() -> None:
    sql = stage_record("cloud_design", id=SQL, chosen="Azure SQL", catalog_ids=["SQL Database"])
    ha = stage_record("cloud_design", id=RUN, chosen="zonal HA", catalog_ids=["NAT Gateway"])
    zero = {t: 0.0 for t in TIERS}
    lines = CostOutput(
        lines=[
            CostLine(record_id=SQL, service="SQL Database", monthly_usd=None, assumption="?"),
            CostLine(record_id=RUN, service="HA", monthly_usd=zero, assumption=f"Costed in {SQL}."),
        ]
    )
    assert _line_defects(lines, CloudDesign(cloud="azure", records=[sql, ha]), TIERS) == []
