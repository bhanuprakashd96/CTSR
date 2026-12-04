from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.program.model import ProgramProject
from csa.program.service import ProgramService
from csa.stages.refine import RefineOutput
from tests.graph.conftest import (  # noqa: F401  (fixtures)
    SchemaRunner,
    Stubs,
    cfg,
    executed,
    first_turn,
    graph_for,
    make_ctx,
    settings,
    store,
    stubs,
    turn,
)


async def test_start_next_project_frames_the_next_planned_project_with_a_new_project_id(
    graph_for: Callable[..., Any],  # noqa: F811
    stubs: Stubs,  # noqa: F811
    store: InMemoryStore,  # noqa: F811
) -> None:
    svc = ProgramService("default")
    nxt = ProgramProject(project_id="p-next", title="Analytics", scope="Batch analytics")
    made = await svc.create(store, "platform", [nxt])
    runner = SchemaRunner({"refine": [RefineOutput(kind="start_next_project")]})
    graph = graph_for(runner, programs=svc)
    await executed(graph, first_turn(program_id=made.id))
    first = (await graph.aget_state(cfg())).values["project_id"]

    ran = await executed(graph, turn("start the next project"))

    state = (await graph.aget_state(cfg())).values
    assert ran[:3] == ["intake", "refine", "framing"] and ran[-1] == "composer"
    assert state["project_id"] == "p-next" != first
    assert state["requirement"] == "Batch analytics"
    program = await svc.get(store, made.id)
    assert program is not None
    assert [(p.project_id, p.status, p.latest_version) for p in program.projects] == [
        ("p-next", "draft", 1)
    ]
