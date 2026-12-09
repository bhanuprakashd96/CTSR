from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.cli import fork, resume
from csa.graph import build
from csa.graph.state import ConstraintDelta, DesignState
from csa.memory.versions import list_versions
from csa.runtime.budget import BudgetExceeded
from csa.runtime.runner import AllModelsFailed, MalformedModelOutput
from csa.stages.refine import RefineOutput
from tests.graph.conftest import (
    BUY,
    SchemaRunner,
    Stubs,
    cfg,
    executed,
    first_turn,
    put_profile,
    turn,
)
from tests.stages.conftest import framed

Graph = Callable[..., Any]


async def state_of(graph: Any, thread: str = "t1") -> dict[str, Any]:
    return dict((await graph.aget_state(cfg(thread))).values)


async def test_end_to_end_with_fakes_produces_versioned_package(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    graph = graph_for(SchemaRunner())
    ran = await executed(graph, first_turn())
    assert ran == [
        "intake", "framing", "ideation", "feasibility", "cloud_design", "cost_review",
        "review_board", "external_review", "planning", "composer",
    ]  # fmt: skip
    state = await state_of(graph)
    package = Path(state["package_path"])
    assert package.name == "v1" and (package / "design.md").is_file()
    decisions = json.loads((package / "decisions.json").read_text())
    assert {d["id"] for d in decisions} >= {"cloud_design-run", "cloud_design-sql"}
    assert state["status"] == "draft"
    assert "Design v1 is draft" in state["messages"][-1].text
    [v1] = await list_versions(store, "default", state["project_id"])
    assert v1.version == 1 and v1.package_path == state["package_path"]


async def test_buy_decision_skips_cloud_design(graph_for: Graph, stubs: Stubs) -> None:
    stubs.ideation_choice = BUY
    graph = graph_for(SchemaRunner())
    ran = await executed(graph, first_turn())
    assert ran == ["intake", "framing", "ideation", "composer"]
    assert stubs.design_calls == []
    assert (await state_of(graph))["stop_after_ideation"] is True


async def test_budget_refinement_runs_from_design_in_canonical_order(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    await put_profile(store, budget_monthly_usd=2000.0)
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": 1000.0})
    runner = SchemaRunner({"refine": [RefineOutput(kind="constraint_change"), delta]})
    graph = graph_for(runner)
    await executed(graph, first_turn())
    # executed = streamed node names filtered to STAGES plus intake/refine
    executed_names = await executed(graph, turn("Our budget is half that"))
    assert executed_names == [
        "intake", "refine", "cloud_design", "cost_review", "review_board", "external_review",
        "planning", "composer",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "error",
    [
        BudgetExceeded("model call ceiling 10 exceeded (11)"),
        AllModelsFailed("framing", "timeout; timeout"),
        MalformedModelOutput("framing", "brief missing"),
    ],
)
async def test_budget_exceeded_ends_with_incomplete_package(
    graph_for: Graph, stubs: Stubs, error: Exception
) -> None:
    graph = graph_for(SchemaRunner({"framing": [error]}))
    ran = await executed(graph, first_turn())
    assert ran == ["intake", "framing", "composer"]
    state = await state_of(graph)
    assert state["status"] == "incomplete"
    assert state["error"].startswith("framing: ")
    assert state["failed_stage"] == "framing"
    assert (Path(state["package_path"]) / "design.md").is_file()
    assert (Path(state["package_path"]) / "design.docx").is_file()
    assert "partial" in state["messages"][-1].text


async def test_every_stage_logs_its_duration(
    graph_for: Graph, stubs: Stubs, capsys: pytest.CaptureFixture[str]
) -> None:
    await executed(graph_for(SchemaRunner()), first_turn())
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    ends = {x["stage"]: x for x in lines if x["event"] == "stage_end"}
    assert {"framing", "cloud_design", "composer"} <= set(ends)
    assert all(x["latency_ms"] >= 0 and x["thread_id"] == "t1" for x in ends.values())


async def test_guarded_node_reraises_interrupts(
    graph_for: Graph, stubs: Stubs, capsys: pytest.CaptureFixture[str]
) -> None:
    asking = framed(brief_over={"missing_critical": ["Is personal data involved?"]})
    graph = graph_for(SchemaRunner({"framing": [asking]}))
    result = await graph.ainvoke(first_turn(), cfg())
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    assert [x["stage"] for x in lines if x["event"] == "stage_paused"] == ["ask_missing_facts"]
    [pause] = result["__interrupt__"]
    assert pause.value["type"] == "missing_facts"
    snapshot = await graph.aget_state(cfg())
    assert snapshot.next == ("ask_missing_facts",)
    assert not snapshot.values.get("error")


async def test_error_inside_composer_ends_incomplete_without_looping(
    graph_for: Graph, stubs: Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    async def failing_composer(state: DesignState, *, ctx: Any) -> dict[str, Any]:
        calls.append(1)
        raise BudgetExceeded("spend limit exceeded")

    monkeypatch.setitem(build.NODES, "composer", failing_composer)
    graph = graph_for(SchemaRunner({"framing": [BudgetExceeded("ceiling")]}))
    ran = await executed(graph, first_turn())
    assert ran == ["intake", "framing", "composer"] and calls == [1]
    state = await state_of(graph)
    assert state["status"] == "incomplete"
    assert state["error"] == "composer: spend limit exceeded"
    package = Path(state["package_path"])
    assert package.name == "incomplete-run1"
    assert json.loads((package / "status.json").read_text())["status"] == "incomplete"
    assert json.loads((package / "decisions.json").read_text()) == []
    assert (await graph.aget_state(cfg())).next == ()


async def test_review_gate_pauses_after_framing_when_enabled(
    graph_for: Graph, stubs: Stubs
) -> None:
    graph = graph_for(SchemaRunner())
    result = await graph.ainvoke(first_turn(review_gates=["framing"]), cfg())
    [pause] = result["__interrupt__"]
    assert pause.value == {"type": "review_gate", "stage": "framing"}
    assert stubs.design_calls == []
    ran = await executed(graph, Command(resume="continue"))
    assert ran[0] == "ideation" and ran[-1] == "composer"


async def test_review_gates_pass_through_when_not_enabled(graph_for: Graph, stubs: Stubs) -> None:
    graph = graph_for(SchemaRunner())
    seen: list[str] = []
    async for chunk in graph.astream(first_turn(), cfg(), stream_mode="updates"):
        seen += list(chunk)
    gates = [n for n in seen if n.startswith("review_gate_")]
    assert gates == [f"review_gate_{s}" for s in build.GATED_STAGES]
    assert "__interrupt__" not in seen


async def test_fork_creates_variant_thread_and_keeps_original(
    graph_for: Graph, stubs: Stubs
) -> None:
    graph = graph_for(SchemaRunner(), saver=InMemorySaver())
    await executed(graph, first_turn())
    original = await graph.aget_state(cfg())
    checkpoint = original.config["configurable"]["checkpoint_id"]
    overrides = {"budget_monthly_usd": 500.0}

    variant = await fork(graph, "t1", checkpoint, {"profile_overrides": overrides})

    forked = await graph.aget_state(cfg(variant))
    assert variant != "t1" and forked.values["profile_overrides"] == overrides
    assert forked.values["package_path"] == original.values["package_path"]
    assert len(forked.values["messages"]) == len(original.values["messages"])
    after = await graph.aget_state(cfg())
    assert after.config["configurable"]["checkpoint_id"] == checkpoint
    assert "profile_overrides" not in after.values
    with pytest.raises(ValueError, match="no state"):
        await fork(graph, "nope", checkpoint, {})


async def test_a_forked_thread_refines_independently(graph_for: Graph, stubs: Stubs) -> None:
    question = RefineOutput(kind="question", answer="It is serverless.")
    graph = graph_for(SchemaRunner({"refine": [question]}))
    await executed(graph, first_turn())
    checkpoint = (await graph.aget_state(cfg())).config["configurable"]["checkpoint_id"]
    variant = await fork(graph, "t1", checkpoint, {})
    ran = await executed(graph, {"messages": [HumanMessage("why Cloud Run?")]}, variant)
    assert ran == ["intake", "refine"]
    assert len((await state_of(graph))["messages"]) == 2


async def test_feasibility_timeout_gives_partial_documents_and_recovers_via_resume(
    make_ctx: Callable[..., Any],
    store: InMemoryStore,
    stubs: Stubs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    async def flaky_feasibility(state: DesignState, *, ctx: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise AllModelsFailed("feasibility", "TimeoutError: ; TimeoutError:")
        return {"complexity": "moderate", "feasibility_records": []}

    monkeypatch.setitem(build.NODES, "feasibility", flaky_feasibility)
    graph = build.build_graph(make_ctx(SchemaRunner()), checkpointer=InMemorySaver(), store=store)
    ran = await executed(graph, first_turn(), thread="t-rec")
    assert ran == ["intake", "framing", "ideation", "feasibility", "composer"]
    partial = await state_of(graph, "t-rec")
    assert partial["status"] == "incomplete"
    assert partial["failed_stage"] == "feasibility"
    assert (Path(partial["package_path"]) / "design.docx").is_file()

    recovered = await resume(graph, "t-rec")
    assert recovered["status"] == "draft"
    assert recovered.get("failed_stage") is None
    assert (Path(recovered["package_path"]) / "design.docx").is_file()


async def test_early_feasibility_budget_conflict_pauses_before_cloud_design(
    make_ctx: Callable[..., Any],
    store: InMemoryStore,
    stubs: Stubs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def conflict_feasibility(state: DesignState, *, ctx: Any) -> dict[str, Any]:
        return {
            "complexity": "moderate",
            "feasibility_records": [],
            "budget_conflict": {
                "origin": "feasibility",
                "reason": "over budget",
                "gap_usd": 5000.0,
                "estimated_monthly_usd": 8000.0,
                "cheapest_option": {"description": "cut volume", "expected_monthly_usd": 2500.0},
            },
        }

    monkeypatch.setitem(build.NODES, "feasibility", conflict_feasibility)
    await put_profile(store, budget_monthly_usd=3000.0)
    graph = build.build_graph(make_ctx(SchemaRunner()), checkpointer=InMemorySaver(), store=store)
    paused = await graph.ainvoke(first_turn(), cfg("t-early"))
    assert paused["__interrupt__"][0].value["origin"] == "feasibility"
    assert stubs.design_calls == []

    done = await graph.ainvoke(
        Command(resume={"action": "accept_overrun", "owner": "cfo"}), cfg("t-early")
    )
    assert done["status"] == "draft" and len(stubs.design_calls) == 1


async def test_a_stage_past_its_deadline_ends_at_the_composer(
    make_ctx: Callable[..., Any],
    store: InMemoryStore,
    stubs: Stubs,
    monkeypatch: pytest.MonkeyPatch,
    default_yaml: Any,
    full_env: dict[str, str],
) -> None:
    import asyncio

    from csa.config import load_settings

    async def stuck_feasibility(state: DesignState, *, ctx: Any) -> dict[str, Any]:
        await asyncio.sleep(5)
        return {"complexity": "moderate", "feasibility_records": []}

    monkeypatch.setitem(build.NODES, "feasibility", stuck_feasibility)
    own = load_settings(
        default_yaml, {**full_env, "CSA__RESILIENCE__STAGE_TIMEOUTS_S__FEASIBILITY": "0.05"}
    )
    graph = build.build_graph(
        make_ctx(SchemaRunner(), own=own), checkpointer=InMemorySaver(), store=store
    )
    ran = await executed(graph, first_turn(), thread="t-late")
    assert ran == ["intake", "framing", "ideation", "feasibility", "composer"]
    state = await state_of(graph, "t-late")
    assert state["failed_stage"] == "feasibility"
    assert "deadline" in state["error"]


def test_every_stage_has_its_own_deadline_in_the_shipped_config(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    from csa.config import load_settings

    deadlines = load_settings(default_yaml, full_env).resilience.stage_timeouts_s
    assert set(build.NODES) <= set(deadlines)
    assert all(seconds > 0 for seconds in deadlines.values())


async def test_a_timeout_inside_a_stage_is_not_mistaken_for_its_deadline() -> None:
    async def failing() -> None:
        raise TimeoutError("tool timed out")

    with pytest.raises(TimeoutError, match="tool timed out"):
        await build._within_deadline(failing(), "framing", 5)


async def test_an_interrupt_passes_through_the_stage_deadline() -> None:
    from langgraph.errors import GraphInterrupt

    async def pausing() -> None:
        raise GraphInterrupt(())

    with pytest.raises(GraphInterrupt):
        await build._within_deadline(pausing(), "framing", 5)


def test_stage_deadlines_name_only_real_stages_and_outlast_a_full_retry_chain(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    from csa.config import load_settings

    resilience = load_settings(default_yaml, full_env).resilience
    assert set(resilience.stage_timeouts_s) <= set(build.NODES)
    from csa.runtime.attempts import AttemptBudgetMiddleware

    budget = AttemptBudgetMiddleware(load_settings(default_yaml, full_env))

    def worst_call(stage: str) -> float:
        base = resilience.role_timeouts.get(stage, resilience.model_timeout_s)
        return sum(
            budget._attempt_timeout(base, n) for n in range(resilience.max_attempts_per_request)
        )

    model_stages = {"intake", "refine", "requirement_placement", "framing", "ideation",
                    "feasibility", "cloud_design", "cost_review", "review_board",
                    "external_rebut", "external_review", "planning", "composer"}  # fmt: skip
    assert all(resilience.stage_timeouts_s[s] >= worst_call(s) for s in model_stages)
