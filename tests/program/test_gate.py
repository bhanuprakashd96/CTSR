from __future__ import annotations

from collections.abc import Callable

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.context import RunContext
from csa.program.service import ProgramService
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import build_graph, cfg, framed, human, make_ctx, pause, store  # noqa: F401  (fixtures)

SPLIT = {
    "fits_one_design": False,
    "proposed_projects": [{"name": "portal", "depends_on": ["ingest"]}, {"name": "ingest"}],
    "interfaces": [{"from": "ingest", "to": "portal", "description": "events"}],
}


async def test_approved_decomposition_creates_an_ordered_program_and_continues_with_the_first(
    make_ctx: Callable[..., RunContext],  # noqa: F811
    store: InMemoryStore,  # noqa: F811
) -> None:
    svc = ProgramService("default")
    graph = build_graph(make_ctx(FakeAgentRunner({"framing": [framed(scope_over=SPLIT)]}),
                                 programs=svc), store)  # fmt: skip
    assert pause(await graph.ainvoke(human("Build the platform"), cfg()))["type"] == (
        "decomposition_proposal"
    )

    done = await graph.ainvoke(Command(resume={"decision": "approve"}), cfg())

    program = await svc.get(store, done["program_id"])
    assert program is not None and program.goal
    assert [(p.title, p.status) for p in program.projects] == [
        ("ingest", "designing"),
        ("portal", "planned"),
    ]
    assert program.projects[0].project_id == done["project_id"]
    assert done["requirements"][0].program_id == program.id
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_rejected_decomposition_and_no_program_service_create_no_program(
    make_ctx: Callable[..., RunContext],  # noqa: F811
    store: InMemoryStore,  # noqa: F811
) -> None:
    svc = ProgramService("default")
    rejecting = build_graph(make_ctx(FakeAgentRunner({"framing": [framed(scope_over=SPLIT)]}),
                                     programs=svc), store)  # fmt: skip
    plain = build_graph(make_ctx(FakeAgentRunner({"framing": [framed(scope_over=SPLIT)]})), store)
    await rejecting.ainvoke(human("Big"), cfg("a"))
    await plain.ainvoke(human("Big"), cfg("b"))

    rejected = await rejecting.ainvoke(Command(resume={"decision": "reject"}), cfg("a"))
    approved = await plain.ainvoke(Command(resume={"decision": "approve"}), cfg("b"))

    assert rejected.get("program_id") is None and approved.get("program_id") is None
