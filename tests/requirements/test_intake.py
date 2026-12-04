from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.program.service import ProgramService
from csa.requirements.intake import (
    IntakeAssessment,
    IntakeResult,
    PlacementDecision,
    RelatedRequirement,
    apply_intake,
    classify_intake,
)
from csa.requirements.registry import RequirementRegistry
from csa.review.critics import traceability_critic
from csa.schemas.design import CloudDesign
from csa.stages.refine import RefineOutput
from tests.graph.conftest import (
    SchemaRunner,
    Stubs,
    cfg,
    executed,
    first_turn,
    last_text,
    run_record,
    sql_record,
    turn,
)
from tests.review.conftest import in_graph

ORG = "default"
HR = "Staff can ask HR questions in chat"
EU = "All data stays in the EU"


def related(rid: str, relationship: str, reason: str = "linked") -> RelatedRequirement:
    return RelatedRequirement.model_validate(
        {"requirement_id": rid, "relationship": relationship, "reason": reason}
    )


async def seed(store: InMemoryStore, *texts: str, project: str = "p1") -> list[str]:
    reg = RequirementRegistry(ORG)
    return [
        (await reg.register(store, t, "functional", project, "chat", idem_key=f"{project}:{t}")).id
        for t in texts
    ]


async def interrupt_value(graph: Any) -> dict[str, Any]:
    snap = await graph.aget_state(cfg())
    [value] = [i.value for task in snap.tasks for i in task.interrupts]
    return value  # type: ignore[no-any-return]


async def test_nothing_to_compare_is_a_new_project_without_a_model_call(
    make_ctx: Any, store: InMemoryStore
) -> None:
    runner = SchemaRunner()
    result = await classify_intake(
        HR, RequirementRegistry(ORG), make_ctx(runner), store=store, project_id="p1"
    )
    assert result == IntakeResult(
        requirement_text=HR, placement="new_project", rationale="no existing requirements"
    )
    assert runner.calls == []


async def test_classify_keeps_only_known_links_with_registry_texts(
    make_ctx: Any, store: InMemoryStore
) -> None:
    [hr] = await seed(store, HR)
    out = IntakeAssessment(
        related=[
            related(hr, "extends"),
            related("REQ-999", "conflicts"),
            related(hr, "independent"),
        ],
        placement="existing_project",
    )
    runner = SchemaRunner({"requirements_analyst": [out]})
    result = await classify_intake(
        "Also answer payroll questions", RequirementRegistry(ORG), make_ctx(runner),
        store=store, project_id="p1",
    )  # fmt: skip
    assert [(r.requirement_id, r.text, r.project_id) for r in result.related] == [(hr, HR, "p1")]
    assert result.placement == "existing_project" and result.target_project_id == "p1"
    assert HR in runner.users[0]


async def test_independent_requirement_becomes_a_new_project(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    runner = SchemaRunner(
        {
            "refine": [RefineOutput(kind="requirement_change")],
            "requirements_analyst": [IntakeAssessment(placement="new_project")],
        }
    )
    graph = graph_for(runner)
    await executed(graph, first_turn())
    first = (await graph.aget_state(cfg())).values

    assert await executed(graph, turn("Track the delivery fleet")) == ["intake", "refine"]
    assert (await interrupt_value(graph))["placement"] == "new_project"
    ran = await executed(graph, Command(resume={"decision": "accept"}))

    assert ran[0] == "framing" and ran[-1] == "composer"
    state = (await graph.aget_state(cfg())).values
    assert state["project_id"] != first["project_id"]
    assert state["requirement"] == "Track the delivery fleet"
    new = await RequirementRegistry(ORG).list(store, project_id=state["project_id"])
    assert "Track the delivery fleet" in [r.text for r in new]


async def test_new_project_from_a_program_bound_run_leaves_the_program(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    runner = SchemaRunner(
        {
            "refine": [RefineOutput(kind="requirement_change")],
            "requirements_analyst": [IntakeAssessment(placement="new_project")],
        }
    )
    graph = graph_for(runner)
    await executed(graph, first_turn(program_id="prog-1"))

    await executed(graph, turn("Track the delivery fleet"))
    await executed(graph, Command(resume={"decision": "accept"}))

    state = (await graph.aget_state(cfg())).values
    assert state["program_id"] is None
    new = await RequirementRegistry(ORG).list(store, project_id=state["project_id"])
    assert new and all(r.program_id is None for r in new)


async def test_change_in_a_program_member_project_registers_under_its_program(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    stubs.design_records = lambda: [run_record(requirement_ids=["REQ-001"]), sql_record()]
    extends = IntakeAssessment(
        related=[related("REQ-001", "extends")], placement="existing_project"
    )
    runner = SchemaRunner(
        {"refine": [RefineOutput(kind="requirement_change")], "requirements_analyst": [extends]}
    )
    graph = graph_for(runner)
    await executed(graph, first_turn(program_id="prog-1"))
    project = (await graph.aget_state(cfg())).values["project_id"]

    await executed(graph, turn("Answers must also cover payroll."))
    await executed(graph, Command(resume={"decision": "accept"}))

    state = (await graph.aget_state(cfg())).values
    assert state["project_id"] == project and state["program_id"] == "prog-1"
    reqs = await RequirementRegistry(ORG).list(store, project_id=project)
    [payroll] = [r for r in reqs if r.text == "Answers must also cover payroll."]
    assert payroll.program_id == "prog-1"


async def test_dependent_requirement_joins_a_program_with_an_interface(
    store: InMemoryStore,
) -> None:
    [hr] = await seed(store, HR)
    result = IntakeResult(
        requirement_text="Analytics on HR chat usage",
        related=[related(hr, "depends_on", "reads the chat logs").model_copy(
            update={"text": HR, "project_id": "p1"})],
        placement="program_member",
        target_project_id="p2",
    )  # fmt: skip
    programs = ProgramService(ORG)

    changed = await apply_intake(
        result, PlacementDecision(decision="accept"), RequirementRegistry(ORG), programs,
        store=store, idem_key="k1",
    )  # fmt: skip

    program = await programs.get(store, "program-p1")
    assert program is not None
    assert [p.project_id for p in program.projects] == ["p1", "p2"]
    assert program.project("p2").depends_on == ["p1"]  # type: ignore[union-attr]
    [link] = program.interfaces
    assert (link.provider_project_id, link.consumer_project_id) == ("p1", "p2")
    assert link.description == "reads the chat logs"
    [new] = await RequirementRegistry(ORG).list(store, project_id="p2")
    assert changed == [new.id] and new.program_id == "program-p1"


async def test_conflict_always_pauses_with_both_texts(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    [eu] = await seed(store, EU, project="other")
    proposal = IntakeAssessment(
        related=[related(eu, "conflicts", "different residency")], placement="new_project"
    )
    graph = graph_for(SchemaRunner({"requirements_analyst": [proposal]}))
    text = "Keep all data in us-central1"

    assert await executed(graph, first_turn(text)) == ["intake"]

    value = await interrupt_value(graph)
    assert value["type"] == "requirement_placement"
    assert value["conflicts"] == [
        {"requirement_id": eu, "existing": EU, "new": text, "reason": "different residency"}
    ]
    ran = await executed(graph, Command(resume={"decision": "accept"}))
    assert ran[0] == "framing"
    assert (await RequirementRegistry(ORG).get(store, eu)).status == "withdrawn"


async def test_change_reruns_only_its_traced_areas(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    stubs.design_records = lambda: [
        run_record(requirement_ids=["REQ-001"]),
        sql_record(requirement_ids=["REQ-002"]),
    ]
    proposal = IntakeAssessment(
        related=[related("REQ-002", "extends")], placement="existing_project"
    )
    runner = SchemaRunner(
        {"refine": [RefineOutput(kind="requirement_change")], "requirements_analyst": [proposal]}
    )
    graph = graph_for(runner)
    await executed(graph, first_turn())
    await executed(graph, turn("Latency must also hold at peak"))

    ran = await executed(graph, Command(resume={"decision": "accept"}))

    assert ran[0] == "framing" and ran[-1] == "composer"
    assert stubs.design_calls[-1]["areas"] == ["operational_db"]
    assert (
        (await graph.aget_state(cfg()))
        .values["requirement"]
        .endswith("Requirement change: Latency must also hold at peak")
    )


async def test_rejected_change_is_dropped(
    graph_for: Any, stubs: Stubs, store: InMemoryStore
) -> None:
    runner = SchemaRunner({"refine": [RefineOutput(kind="requirement_change")]})
    graph = graph_for(runner)
    await executed(graph, first_turn())
    await executed(graph, turn("Add a payroll bot"))
    before = len(await RequirementRegistry(ORG).list(store))

    paused = (await graph.aget_state(cfg())).values

    assert await executed(graph, Command(resume={"decision": "reject"})) == []

    state = (await graph.aget_state(cfg())).values
    assert "not applied" in last_text(state)
    assert len(await RequirementRegistry(ORG).list(store)) == before
    assert len(stubs.design_calls) == 1
    kept = ("signoffs", "status", "board_settled", "design", "objections", "package_path")
    assert {k: state.get(k) for k in kept} == {k: paused.get(k) for k in kept}
    assert state["board_settled"] is True
    assert {r.review_status for r in state["design"].records} == {"passed"}


async def test_edit_without_a_placement_pauses_again(graph_for: Any, stubs: Stubs) -> None:
    graph = graph_for(SchemaRunner({"refine": [RefineOutput(kind="requirement_change")]}))
    await executed(graph, first_turn())
    await executed(graph, turn("Add a payroll bot"))

    await executed(graph, Command(resume={"decision": "edit"}))

    value = await interrupt_value(graph)
    assert value["type"] == "requirement_placement" and "placement" in value["error"]


async def test_withdrawal_leaves_orphans_that_are_flagged(store: InMemoryStore) -> None:
    hr, eu = await seed(store, HR, EU)
    reg = RequirementRegistry(ORG)
    stale = await reg.list(store)
    result = IntakeResult(
        requirement_text="Data may live in any region",
        related=[related(eu, "conflicts").model_copy(update={"text": EU, "project_id": "p1"})],
        placement="existing_project",
        target_project_id="p1",
    )

    changed = await apply_intake(
        result, PlacementDecision(decision="accept"), reg, None, store=store, idem_key="k2"
    )

    assert eu in changed
    design = CloudDesign(
        cloud="gcp",
        records=[run_record(requirement_ids=[hr]), sql_record(requirement_ids=[eu])],
    )
    got = await in_graph(
        store,
        lambda st: traceability_critic(st, None),  # type: ignore[arg-type]
        org_id=ORG, project_id="p1", design=design, requirements=stale,
    )  # fmt: skip
    assert [o.text for o in got] == [
        f"{sql_record().id}: serves no live requirement (withdrawn: {eu}); flagged for removal"
    ]


async def test_rejected_placement_changes_nothing(store: InMemoryStore) -> None:
    result = IntakeResult(requirement_text="x", placement="new_project", target_project_id="p9")
    out = await apply_intake(
        result, PlacementDecision(decision="reject"), RequirementRegistry(ORG), None,
        store=store, idem_key="k3",
    )  # fmt: skip
    assert out == [] and await RequirementRegistry(ORG).list(store) == []


async def test_pure_withdrawal_registers_no_new_requirement(store: InMemoryStore) -> None:
    hr, eu = await seed(store, HR, EU)
    reg = RequirementRegistry(ORG)
    result = IntakeResult(
        requirement_text="Drop the EU residency rule",
        related=[related(eu, "conflicts").model_copy(update={"text": EU, "project_id": "p1"})],
        placement="existing_project",
        target_project_id="p1",
        withdraws=True,
    )

    changed = await apply_intake(
        result, PlacementDecision(decision="accept"), reg, None, store=store, idem_key="k4"
    )

    assert changed == [eu]
    assert (await reg.get(store, eu)).status == "withdrawn"
    assert [r.id for r in await reg.list(store) if r.is_live] == [hr]


async def test_withdrawal_flag_needs_a_conflict(make_ctx: Any, store: InMemoryStore) -> None:
    [hr] = await seed(store, HR)
    runner = SchemaRunner(
        {
            "requirements_analyst": [
                IntakeAssessment(related=[related(hr, "conflicts")], withdraws=True),
                IntakeAssessment(related=[related(hr, "extends")], withdraws=True),
            ]
        }
    )
    ctx = make_ctx(runner)
    for expected in (True, False):
        got = await classify_intake(
            "Drop HR chat", RequirementRegistry(ORG), ctx, store=store, project_id="p1"
        )
        assert got.withdraws is expected
