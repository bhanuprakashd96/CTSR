from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.program.model import Interface, ProgramProject
from csa.program.service import ProgramService, shared_decisions_for
from csa.review.board import CRITIC_OWNERS
from csa.review.critics import CRITICS, program_consistency_critic
from csa.schemas.decision import ControlDeviation
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from tests.review.conftest import MakeCtx, design, gcp_map, in_graph, make_ctx, rec  # noqa: F401  (fixtures)

ORG = "default"


def member(pid: str, title: str) -> ProgramProject:
    return ProgramProject(project_id=pid, title=title, scope=title, status="draft")


async def program(store: InMemoryStore, svc: ProgramService) -> str:
    made = await svc.create(store, "platform", [member("p0", "Identity"), member("p1", "Portal")])
    await svc.promote_shared_decision(
        store, made.id, rec("idp", "authentication", chosen="Cloud Identity"), "p0"
    )
    return made.id


async def critic(ctx: Any, store: InMemoryStore, **state: Any) -> list[Any]:
    found: list[Any] = await in_graph(
        store, lambda st: program_consistency_critic(st, ctx), **state
    )
    return found


async def test_a_contradicted_shared_decision_needs_a_deviation_record(
    make_ctx: MakeCtx,  # noqa: F811
) -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    ctx = make_ctx(programs=svc)
    pid = await program(store, svc)
    okta = rec("auth", "authentication", chosen="Okta")
    deviation = ControlDeviation(
        control_id="shared:authentication", reason="partner SSO", compensating_measure="federate"
    )

    contradicted = await critic(ctx, store, program_id=pid, design=design(okta))
    deviated = await critic(
        ctx,
        store,
        program_id=pid,
        design=design(okta.model_copy(update={"controls_deviated": [deviation]})),
    )
    aligned = await critic(
        ctx,
        store,
        program_id=pid,
        design=design(rec("a", "authentication", chosen="cloud identity")),
    )

    [o] = contradicted
    assert o.severity == "must" and o.record_id == "auth"
    assert o.text.startswith("shared:authentication: auth chooses 'Okta'")
    [d] = deviated
    assert d.severity == "should" and "enterprise architect sign-off" in d.text
    assert aligned == []
    assert CRITIC_OWNERS[o.raised_by] == "enterprise_architect"


async def test_an_interface_without_a_diagram_edge_is_objected_to(
    make_ctx: MakeCtx,  # noqa: F811
) -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    ctx = make_ctx(programs=svc)
    pid = await program(store, svc)
    link = Interface(
        id="if-1", provider_project_id="p0", consumer_project_id="p1", description="SSO tokens"
    )
    await svc.set_interface(store, pid, link)
    own = rec("run", "compute_model")
    nodes = [
        DiagramNode(id="run", label="Cloud Run", record_ids=["run"]),
        DiagramNode(id="idp", label="Identity", record_ids=[], external=True),
    ]
    drawn = DiagramView(
        id="overview", title="o", kind="overview", nodes=nodes,
        edges=[DiagramEdge(src="idp", dst="run", label="tokens")],
    )  # fmt: skip
    bare = drawn.model_copy(update={"edges": []})

    missing = await critic(ctx, store, program_id=pid, design=design(own, views=[bare]))
    present = await critic(ctx, store, program_id=pid, design=design(own, views=[drawn]))

    assert [o.text for o in missing] == [
        "interface if-1: no diagram edge to or from project Identity (SSO tokens)"
    ]
    assert present == []


async def test_a_standalone_project_has_no_program_overhead(
    make_ctx: MakeCtx,  # noqa: F811
) -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    ctx = make_ctx(programs=svc)
    okta = design(rec("auth", "authentication", chosen="Okta"))
    await program(store, svc)

    assert program_consistency_critic in CRITICS
    assert await critic(ctx, store, design=okta) == []
    assert await critic(make_ctx(), store, design=okta, program_id="x") == []
    assert await in_graph(store, lambda st: shared_decisions_for(st, ctx)) == []
    assert await in_graph(store, lambda st: shared_decisions_for(st, make_ctx())) == []


async def test_shared_decisions_reach_the_other_projects_only(
    make_ctx: MakeCtx,  # noqa: F811
) -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    ctx = make_ctx(programs=svc)
    pid = await program(store, svc)

    mine = await in_graph(store, lambda st: shared_decisions_for(st, ctx), program_id=pid)
    owner = await in_graph(
        store, lambda st: shared_decisions_for(st, ctx), program_id=pid, project_id="p0"
    )

    assert [s.id for s in mine] == ["authentication"] and owner == []
