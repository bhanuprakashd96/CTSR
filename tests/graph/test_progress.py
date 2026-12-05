from __future__ import annotations

from collections.abc import Callable
from typing import Any

from csa.graph.build import GATED_STAGES
from csa.runtime.budget import BudgetExceeded
from tests.graph.conftest import EXECUTED, SchemaRunner, Stubs, cfg, first_turn

Graph = Callable[..., Any]


async def events_of(graph: Any, value: Any) -> list[dict[str, Any]]:
    return [e async for e in graph.astream(value, cfg(), stream_mode="custom")]


async def test_progress_events_streamed_per_stage(graph_for: Graph, stubs: Stubs) -> None:
    events = await events_of(graph_for(SchemaRunner()), first_turn())

    assert all(set(e) == {"stage", "status", "detail"} for e in events)
    stages = list(dict.fromkeys(e["stage"] for e in events))
    assert [s for s in stages if s in EXECUTED] == [
        "intake", "framing", "ideation", "feasibility", "cloud_design", "cost_review",
        "review_board", "external_review", "planning", "composer",
    ]  # fmt: skip
    assert {f"review_gate_{s}" for s in GATED_STAGES} <= set(stages)
    for stage in stages:
        assert [e["status"] for e in events if e["stage"] == stage] == ["started", "done"]


async def test_a_pause_streams_waiting(graph_for: Graph, stubs: Stubs) -> None:
    events = await events_of(graph_for(SchemaRunner()), first_turn(review_gates=["framing"]))
    assert events[-2:] == [
        {"stage": "review_gate_framing", "status": "started", "detail": ""},
        {"stage": "review_gate_framing", "status": "waiting", "detail": "paused for the architect"},
    ]


async def test_a_run_ending_error_streams_the_error(graph_for: Graph, stubs: Stubs) -> None:
    graph = graph_for(SchemaRunner({"framing": [BudgetExceeded("ceiling 5 exceeded")]}))
    events = await events_of(graph, first_turn())
    assert {
        "stage": "framing",
        "status": "error",
        "detail": "framing: ceiling 5 exceeded",
    } in events
    assert events[-1] == {"stage": "composer", "status": "done", "detail": ""}
