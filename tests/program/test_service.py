from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.cloud.specialists import shared_section
from csa.program.model import Interface, ProgramProject, SharedDecision
from csa.program.service import ProgramService, projects_from_proposal
from csa.requirements.registry import RequirementRegistry
from csa.schemas.decision import DecisionRecord
from tests.grounding.conftest import record

ORG = "default"


def project(pid: str, status: str = "draft", **over: object) -> ProgramProject:
    fields: dict[str, object] = {
        "project_id": pid,
        "title": pid.upper(),
        "scope": f"scope of {pid}",
        "status": status,
        "latest_version": None if status == "planned" else 1,
    }
    return ProgramProject.model_validate({**fields, **over})


def identity(chosen: str) -> DecisionRecord:
    return record(id="rec-auth", layer="authentication", chosen=chosen)


async def test_create_orders_projects_by_dependency() -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    portal = project("portal", "planned", depends_on=["ingest"])
    report = project("report", "planned", depends_on=["portal", "ingest"])
    made = await svc.create(store, "platform", [report, portal, project("ingest", "planned")])

    got = await svc.get(store, made.id)

    assert got is not None and got.org_id == ORG
    assert [p.project_id for p in got.projects] == ["ingest", "portal", "report"]
    assert await svc.get(store, "missing") is None


def test_proposal_projects_follow_dependencies_and_the_first_reuses_the_run_project() -> None:
    proposed: list[dict[str, Any]] = [
        {"name": "portal", "depends_on": ["ingest"]},
        {"name": "ingest", "scope": "load"},
    ]
    interfaces = [{"from": "ingest", "to": "portal", "description": "events"}, {"from": "x"}]

    projects, links = projects_from_proposal(proposed, interfaces, "p-run")

    assert [p.title for p in projects] == ["ingest", "portal"]
    assert projects[0].project_id == "p-run" and projects[0].status == "designing"
    assert projects[0].scope == "load" and projects[1].status == "planned"
    assert projects[1].depends_on == ["p-run"] and projects[1].project_id != "p-run"
    [link] = links
    assert (link.provider_project_id, link.consumer_project_id) == ("p-run", projects[1].project_id)
    assert link.description == "events"


async def test_identity_change_flags_dependents_but_not_planned_projects() -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    projects = [project("p1"), project("p2", depends_on=["p1"]), project("p3", "planned")]
    made = await svc.create(store, "platform", projects)

    assert await svc.promote_shared_decision(store, made.id, identity("Cloud Identity"), "p1") == []
    again = await svc.promote_shared_decision(store, made.id, identity("Cloud Identity"), "p1")
    flags = await svc.promote_shared_decision(store, made.id, identity("Okta"), "p1")

    assert again == []
    assert flags == [("p2", "shared decision authentication changed to 'Okta' in project P1")]
    got = await svc.get(store, made.id)
    assert got is not None
    assert {p.project_id: p.status for p in got.projects} == {
        "p1": "draft",
        "p2": "impacted",
        "p3": "planned",
    }
    [shared] = got.shared_decisions
    assert (shared.id, shared.record.chosen, shared.owner_project_id) == (
        "authentication",
        "Okta",
        "p1",
    )


async def test_a_shared_decision_is_not_taken_over_by_another_project() -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    made = await svc.create(store, "platform", [project("p1"), project("p2")])
    await svc.promote_shared_decision(store, made.id, identity("Cloud Identity"), "p1")

    assert await svc.promote_shared_decision(store, made.id, identity("Okta"), "p2") == []

    got = await svc.get(store, made.id)
    assert got is not None and got.shared_decisions[0].record.chosen == "Cloud Identity"


async def test_removing_a_project_flags_its_consumers_and_withdraws_its_requirements() -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    projects = [project("p1"), project("p2"), project("p3", depends_on=["p1"]), project("p4")]
    made = await svc.create(store, "platform", projects)
    link = Interface(
        id="if-1", provider_project_id="p1", consumer_project_id="p2", description="events"
    )
    assert await svc.set_interface(store, made.id, link) == []
    registry = RequirementRegistry(ORG)
    req = await registry.register(store, "ingest", "functional", "p1", "chat", idem_key="k")

    flags = await svc.remove_project(store, made.id, "p1")

    assert sorted(flags) == [
        ("p2", "project P1 was removed from the program"),
        ("p3", "project P1 was removed from the program"),
    ]
    got = await svc.get(store, made.id)
    assert got is not None
    assert [p.project_id for p in got.projects] == ["p2", "p3", "p4"]
    assert got.interfaces == [] and got.project("p3").depends_on == []  # type: ignore[union-attr]
    assert got.project("p4").status == "draft"  # type: ignore[union-attr]
    assert (await registry.get(store, req.id)).status == "withdrawn"


async def test_changed_interface_flags_its_consumer_and_add_project_replaces() -> None:
    store, svc = InMemoryStore(), ProgramService(ORG)
    made = await svc.create(store, "platform", [project("p1"), project("p2")])
    link = Interface(
        id="if-1", provider_project_id="p1", consumer_project_id="p2", description="events"
    )
    await svc.set_interface(store, made.id, link)

    flags = await svc.set_interface(store, made.id, link.model_copy(update={"contract": "avro v2"}))
    await svc.add_project(store, made.id, project("p1", "final", latest_version=2))
    await svc.add_project(store, made.id, project("p0", "planned"))

    assert flags == [("p2", "interface if-1 (events) changed")]
    got = await svc.get(store, made.id)
    assert got is not None
    assert [(p.project_id, p.status) for p in got.projects] == [
        ("p1", "final"),
        ("p2", "impacted"),
        ("p0", "planned"),
    ]
    assert await svc.mark_impacted(store, made.id, ["unknown"]) == []


def test_design_prompt_lists_shared_decisions_with_how_to_deviate() -> None:
    shared = SharedDecision(
        id="authentication", record=identity("Cloud Identity"), owner_project_id="p0"
    )

    text = shared_section([shared, "plain note"])

    assert "authentication: Cloud Identity (owned by project p0" in text
    assert "controls_deviated `shared:authentication`" in text and "- plain note" in text
    assert "enterprise architect must sign it off" in text and shared_section([]) == ""
