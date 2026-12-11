from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.graph.state import ConstraintDelta
from csa.memory.versions import list_versions
from csa.program.model import ProgramProject
from csa.program.service import ProgramService
from csa.requirements.intake import IntakeAssessment, RelatedRequirement
from csa.schemas.design import AcceptedRisk, ExceptionApproval
from csa.schemas.manifest import Objection
from csa.stages.refine import FORK_HINT, RefineOutput, refine_middleware
from tests.graph.conftest import (
    BUY,
    RUN,
    SQL,
    SQL_PAGE,
    FakeTools,
    SchemaRunner,
    Stubs,
    cfg,
    executed,
    first_turn,
    last_text,
    put_profile,
    run_record,
    sql_record,
    turn,
)
from tests.grounding.conftest import NOW, RUN_PAGE, evidence
from tests.stages.conftest import framed

Graph = Callable[..., Any]
EXTENDS_FIRST = IntakeAssessment(
    related=[RelatedRequirement(requirement_id="REQ-001", relationship="extends", reason="r")],
    placement="existing_project",
)
RERUN_FROM_DESIGN = [
    "intake", "refine", "cloud_design", "cost_review", "review_board", "external_review",
    "planning", "composer",
]  # fmt: skip


async def state_of(graph: Any, thread: str = "t1") -> dict[str, Any]:
    return dict((await graph.aget_state(cfg(thread))).values)


async def updates_of(graph: Any, value: Any, node: str) -> dict[str, Any]:
    """The update `node` wrote during this turn."""
    found: dict[str, Any] = {}
    async for chunk in graph.astream(value, cfg(), stream_mode="updates"):
        found = chunk.get(node) or found
    return found


async def test_why_question_answered_with_sources_without_rerun(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    answer = RefineOutput(
        kind="question",
        answer="Cloud SQL was chosen because the data is relational and small.",
        record_id=SQL,
    )
    runner = SchemaRunner({"refine": [answer]})
    graph = graph_for(runner)
    await executed(graph, first_turn())
    before = await state_of(graph)

    ran = await executed(graph, turn("why not AlloyDB?"))

    assert ran == ["intake", "refine"]
    after = await state_of(graph)
    text = last_text(after)
    assert text.startswith("Cloud SQL was chosen")
    assert f"Requirements behind {SQL}: R-1." in text
    assert f"Sources:\n- {SQL_PAGE}" in text
    assert after["design"] == before["design"] and after["package_path"] == before["package_path"]
    assert len(await list_versions(store, "default", after["project_id"])) == 1
    assert len(stubs.design_calls) == 1
    [(role, schema)] = [c for c in runner.calls if c[0] == "refine"]
    assert schema is RefineOutput


async def test_component_challenge_answered_first_then_override_reruns(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    challenge = RefineOutput(
        kind="component_challenge", answer="AlloyDB costs more for this load.", record_id=SQL
    )
    insist = RefineOutput(kind="component_override", record_id=SQL)
    graph = graph_for(SchemaRunner({"refine": [challenge, insist]}))
    await executed(graph, first_turn())

    assert await executed(graph, turn("why not AlloyDB?")) == ["intake", "refine"]
    assert "AlloyDB costs more" in last_text(await state_of(graph))

    ran = await executed(graph, turn("Use AlloyDB anyway."))

    assert ran == RERUN_FROM_DESIGN
    assert stubs.design_calls[-1]["areas"] == ["operational_db"]
    state = await state_of(graph)
    assert state["requirement"].endswith(f"Architect override on {SQL}: Use AlloyDB anyway.")
    assert [v.version for v in await list_versions(store, "default", state["project_id"])] == [
        1,
        2,
    ]


async def test_override_of_an_unknown_record_asks_which_one(graph_for: Graph, stubs: Stubs) -> None:
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="component_override")]}))
    await executed(graph, first_turn())
    assert await executed(graph, turn("use something else")) == ["intake", "refine"]
    assert "Which decision record" in last_text(await state_of(graph))


async def test_fork_request_points_to_the_cli(graph_for: Graph, stubs: Stubs) -> None:
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="fork")]}))
    await executed(graph, first_turn())
    assert await executed(graph, turn("what if we used AWS?")) == ["intake", "refine"]
    assert last_text(await state_of(graph)) == FORK_HINT


async def test_refine_clears_old_signoff_so_reopened_design_is_draft_until_reviewed(
    graph_for: Graph, stubs: Stubs
) -> None:
    override = RefineOutput(kind="component_override", record_id=RUN)
    graph = graph_for(SchemaRunner({"refine": [override]}))
    await graph.ainvoke(first_turn(external_review=True), cfg())
    await graph.ainvoke(Command(resume={"decision": "approve"}), cfg())
    signed = await state_of(graph)
    assert signed["status"] == "final" and signed["signoffs"]

    paused = await graph.ainvoke(turn("Use GKE instead"), cfg())

    assert paused["__interrupt__"][0].value["type"] == "external_stakeholder_review"
    reopened = await state_of(graph)
    assert reopened["status"] == "draft" and reopened["signoffs"] == []
    await graph.ainvoke(Command(resume={"decision": "approve"}), cfg())
    assert (await state_of(graph))["status"] == "final"


async def test_constraint_change_halves_budget_and_specialists_see_new_value(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    await put_profile(store, budget_monthly_usd=2000.0)
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": 1000.0})
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="constraint_change"), delta]}))
    await executed(graph, first_turn())

    await executed(graph, turn("The budget is half that."))

    assert [c["budget"] for c in stubs.design_calls] == [2000.0, 1000.0]
    state = await state_of(graph)
    assert state["profile_overrides"] == {"budget_monthly_usd": 1000.0}
    assert state["profile"].budget_monthly_usd == 2000.0


async def test_constraint_delta_call_sees_current_profile_and_field_names(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    await put_profile(store, budget_monthly_usd=2000.0, banned_services=["Cloud Functions"])
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": 1000.0})
    runner = SchemaRunner({"refine": [RefineOutput(kind="constraint_change"), delta]})
    graph = graph_for(runner)
    await executed(graph, first_turn())

    await executed(graph, turn("Also ban Cloud Run."))

    [ask] = [
        u
        for (_, schema), u in zip(runner.calls, runner.users, strict=True)
        if schema is ConstraintDelta
    ]
    assert "budget_monthly_usd" in ask and "banned_services" in ask
    assert '"Cloud Functions"' in ask
    assert "full new value" in ask


async def test_budget_constraint_reruns_only_cost_driving_areas(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    await put_profile(store, budget_monthly_usd=2000.0)
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": 1000.0})
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="constraint_change"), delta]}))
    await executed(graph, first_turn())

    assert await executed(graph, turn("halve the budget")) == RERUN_FROM_DESIGN

    assert [c["areas"] for c in stubs.design_calls] == [None, ["compute_model"]]


async def test_invalid_constraint_value_is_reported_without_a_rerun(
    graph_for: Graph, stubs: Stubs
) -> None:
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": "a lot"})
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="constraint_change"), delta]}))
    await executed(graph, first_turn())
    assert await executed(graph, turn("budget is a lot")) == ["intake", "refine"]
    assert last_text(await state_of(graph)).startswith("I could not apply that constraint change")


async def test_residency_change_restarts_at_framing_and_can_hit_compliance_gate(
    graph_for: Graph, stubs: Stubs
) -> None:
    delta = ConstraintDelta(
        kind="regions_residency", changes={"approved_regions": ["europe-west3"]}
    )
    conflict = framed(conflicts=["gdpr:residency: data must stay in the EU"])
    runner = SchemaRunner(
        {"refine": [RefineOutput(kind="constraint_change"), delta], "framing": [framed(), conflict]}
    )
    graph = graph_for(runner)
    await executed(graph, first_turn())

    ran = await executed(graph, turn("Data must stay in Germany."))

    assert ran == ["intake", "refine", "framing"]
    snapshot = await graph.aget_state(cfg())
    assert snapshot.next == ("compliance_gate",)
    assert snapshot.values["profile_overrides"] == {"approved_regions": ["europe-west3"]}
    assert snapshot.values["start_stage"] == "framing"


async def test_continue_after_buy_runs_feasibility_and_design_and_saves_new_version(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore
) -> None:
    stubs.ideation_choice = BUY
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="continue_after_buy")]}))
    assert "cloud_design" not in await executed(graph, first_turn())

    ran = await executed(graph, turn("Design the build option anyway."))

    assert ran == [
        "intake", "refine", "feasibility", "cloud_design", "cost_review", "review_board",
        "external_review", "planning", "composer",
    ]  # fmt: skip
    state = await state_of(graph)
    assert [a.kind for a in state["approaches"]] == ["build"]
    assert state["approach_record"] is None and state["stop_after_ideation"] is False
    versions = await list_versions(store, "default", state["project_id"])
    assert [v.version for v in versions] == [1, 2]


async def test_continue_after_buy_without_a_build_approach_reruns_ideation(
    graph_for: Graph, stubs: Stubs
) -> None:
    stubs.ideation_choice = BUY
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="continue_after_buy")]}))
    await executed(graph, first_turn())
    await graph.aupdate_state(cfg(), {"approaches": [BUY]})
    stubs.ideation_choice = BUY.model_copy(update={"kind": "build", "name": "Custom agent"})

    ran = await executed(graph, turn("continue"))

    assert ran[:3] == ["intake", "refine", "ideation"] and ran[-1] == "composer"


async def program_with_next(store: InMemoryStore) -> ProgramService:
    svc = ProgramService("default")
    nxt = ProgramProject(
        project_id="p-next", title="Analytics workstream", scope="Analytics workstream"
    )
    await svc.create(store, "platform", [nxt], program_id="prog-1")
    return svc


def kind_script(kind: str) -> list[Any]:
    out: list[Any] = [
        RefineOutput(kind=kind, record_id=RUN, requirement_ids=["R-1"])  # type: ignore[arg-type]
    ]
    if kind == "constraint_change":
        out.append(
            ConstraintDelta(kind="sla_rto_rpo", changes={"rto_rpo_standards": {"rto": "1h"}})
        )
    return out


@pytest.mark.parametrize(
    "kind",
    [
        "component_override",
        "constraint_change",
        "requirement_change",
        "continue_after_buy",
        "start_next_project",
    ],
)
async def test_every_rerun_kind_takes_common_reset_path_and_increments_run_seq(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, kind: str
) -> None:
    stale = evidence(RUN_PAGE, "price", retrieved_at=NOW - timedelta(days=30))
    stubs.design_records = lambda: [run_record(evidence=[stale]), sql_record()]
    tools = FakeTools()
    graph = graph_for(
        SchemaRunner({"refine": kind_script(kind), "requirements_analyst": [EXTENDS_FIRST]}),
        tools={"gcp": tools},
        programs=await program_with_next(store),
    )
    await executed(graph, first_turn(program_id="prog-1"))
    first = await state_of(graph)
    imported = Objection(id="doc:1", raised_by="cfo", text="too costly", evidence=[], is_human=True)
    await graph.aupdate_state(cfg(), {"human_objections": [imported]})

    reset = await updates_of(graph, turn("change it"), "refine")
    if kind == "requirement_change":
        # The reset waits for the accepted placement.
        accept = Command(resume={"decision": "accept"})
        reset = await updates_of(graph, accept, "requirement_placement")

    assert reset["status"] == "draft" and reset["signoffs"] == [] and reset["error"] is None
    assert reset["board_settled"] is False and reset["debate_round"] == 0
    assert reset["human_objections"] == [imported]
    assert tools.refetched == [RUN_PAGE]
    state = await state_of(graph)
    assert state["run_seq"] == first["run_seq"] + 1
    assert state["status"] == "draft" and state["package_path"] != first["package_path"]
    if kind == "start_next_project":
        assert state["project_id"] == "p-next" and state["requirement"] == "Analytics workstream"


async def test_start_next_project_without_a_planned_project_says_so(
    graph_for: Graph, stubs: Stubs
) -> None:
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="start_next_project")]}))
    await executed(graph, first_turn())
    assert await executed(graph, turn("next project")) == ["intake", "refine"]
    assert "no planned project" in last_text(await state_of(graph))


async def test_requirement_change_reruns_framing_then_design_for_impacted_areas(
    graph_for: Graph, stubs: Stubs
) -> None:
    stubs.design_records = lambda: [
        run_record(requirement_ids=["REQ-001"]),
        sql_record(requirement_ids=["REQ-001"]),
    ]
    change = RefineOutput(kind="requirement_change")
    graph = graph_for(SchemaRunner({"refine": [change], "requirements_analyst": [EXTENDS_FIRST]}))
    await executed(graph, first_turn())

    ran = await executed(graph, turn("Answers must also cover payroll."))
    ran += await executed(graph, Command(resume={"decision": "accept"}))

    assert ran[:3] == ["intake", "refine", "framing"] and ran[-1] == "composer"
    assert stubs.design_calls[-1]["areas"] == ["compute_model", "operational_db"]
    assert (await state_of(graph))["requirement"].endswith(
        "Requirement change: Answers must also cover payroll."
    )


async def test_reopened_design_drops_old_review_risks_and_rereviews_all_records(
    graph_for: Graph, stubs: Stubs
) -> None:
    override = RefineOutput(kind="component_override", record_id=SQL)
    graph = graph_for(SchemaRunner({"refine": [override]}))
    await executed(graph, first_turn())
    review_risk = AcceptedRisk(
        id="risk:review:1", text="t", owner="sre", source="signoff_withheld", record_ids=[RUN]
    )
    kept = AcceptedRisk(
        id="risk:compliance:gdpr", text="t", owner="dpo", source="compliance", record_ids=[],
        rule="gdpr",
    )  # fmt: skip
    exception = ExceptionApproval(id="exc:gdpr", rule="gdpr", approver="dpo", reason="r", at=NOW)
    await graph.aupdate_state(
        cfg(), {"accepted_risks": [review_risk, kept], "exceptions": [exception]}
    )
    assert stubs.board_saw == [["pending", "pending"]]

    reset = await updates_of(graph, turn("Use AlloyDB"), "refine")

    assert [r.id for r in reset["accepted_risks"].items] == ["risk:compliance:gdpr"]
    assert {r.review_status for r in reset["design"].records} == {"pending"}
    assert stubs.board_saw[-1] == ["pending", "pending"]


async def test_stale_prices_revalidated_on_reopen(graph_for: Graph, stubs: Stubs) -> None:
    stale = evidence(RUN_PAGE, "price", retrieved_at=NOW - timedelta(days=30))
    fresh = evidence(SQL_PAGE, "docs", retrieved_at=NOW)
    stubs.design_records = lambda: [run_record(evidence=[stale]), sql_record(evidence=[fresh])]
    tools = FakeTools()
    graph = graph_for(
        SchemaRunner({"refine": [RefineOutput(kind="component_override", record_id=SQL)]}),
        tools={"gcp": tools},
    )
    await executed(graph, first_turn())

    reset = await updates_of(graph, turn("Use AlloyDB"), "refine")

    assert tools.refetched == [RUN_PAGE]
    by_id = {r.id: r for r in reset["design"].records}
    assert by_id[RUN].evidence[0].retrieved_at == NOW + timedelta(days=60)
    assert by_id[SQL].evidence[0].retrieved_at == NOW


def test_refine_role_summarises_long_conversations(
    make_ctx: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    settings = make_ctx(SchemaRunner()).settings
    [summarize] = refine_middleware(settings)
    assert type(summarize).__name__ == "SummarizationMiddleware"
    assert summarize.trigger == ("tokens", settings.refinement.summarize_trigger_tokens)
    assert summarize.keep == ("messages", settings.refinement.summarize_keep_messages)


async def test_a_challenge_reply_restates_the_records_rejections_and_flip_verbatim(
    graph_for: Graph, stubs: Stubs
) -> None:
    asked = RefineOutput(kind="question", answer="It fits the load.", record_id=SQL)
    graph = graph_for(SchemaRunner({"refine": [asked, asked]}))
    await executed(graph, first_turn())

    await executed(graph, turn("Why not GKE Autopilot here?"))
    reply = last_text(await state_of(graph))
    assert "It fits the load." in reply
    assert f"Alternatives {SQL} rejected:\n- GKE Autopilot: x\n- Compute Engine: y" in reply
    assert "It would flip when: f" in reply

    await executed(graph, turn("What does it cost?"))
    assert "rejected:" not in last_text(await state_of(graph))
