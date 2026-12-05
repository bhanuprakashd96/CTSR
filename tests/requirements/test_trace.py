from datetime import UTC, datetime

import pytest

from csa.requirements.model import Requirement, RequirementRevision
from csa.requirements.trace import TraceIndex
from csa.schemas.decision import Alternative, CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from csa.schemas.failure import (
    EdgeCase,
    FailureCategory,
    FailureMode,
    ResilienceTest,
    Threat,
)

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def req(n: int, status: str = "active") -> Requirement:
    return Requirement(
        id=f"REQ-{n:03d}",
        text=f"need {n}",
        kind="functional",
        status=status,  # type: ignore[arg-type]
        project_id="p1",
        history=[RequirementRevision(version=1, text=f"need {n}", reason="r", source="s", at=NOW)],
    )


def rec(rid: str, layer: CoverageArea | None, reqs: list[str], not_needed: bool = False):  # type: ignore[no-untyped-def]
    return DecisionRecord(
        id=rid, stage="cloud_design", layer=layer, question="q", chosen="c", provider="gcp",
        why="w", alternatives=[Alternative(name="a", why_rejected="x")] * 2, flips_when="f",
        how="h", who="o", evidence=[], requirement_ids=reqs, not_needed=not_needed,
    )  # fmt: skip


def fm(fid: str, reqs: list[str], target: str) -> FailureMode:
    return FailureMode(
        id=fid, requirement_ids=reqs, target=target, target_kind="component",
        category=FailureCategory.dependency_outage, trigger="t", likelihood="low",
        blast_radius="b", detection="d", mitigation="m", recovery="r", test="t", evidence=[],
    )  # fmt: skip


def view(vid: str, nodes: list[DiagramNode]) -> DiagramView:
    return DiagramView(
        id=vid, title=vid, kind="overview", nodes=nodes,
        edges=[DiagramEdge(src=nodes[0].id, dst=nodes[-1].id, label="l")],
    )  # fmt: skip


@pytest.fixture
def design() -> CloudDesign:
    return CloudDesign(
        cloud="gcp",
        records=[
            rec("R-db", CoverageArea.operational_db, ["REQ-001"]),
            rec("R-q", CoverageArea.messaging_eventing, ["REQ-001", "REQ-002"]),
            rec("R-obs", CoverageArea.observability, ["REQ-003"]),
            rec("R-nn", CoverageArea.cdn, ["REQ-003"], not_needed=True),
            rec("R-free", None, ["REQ-002"]),
        ],
        views=[
            view("overview", [
                DiagramNode(id="user", label="User", record_ids=[], external=True),
                DiagramNode(id="db", label="DB", record_ids=["R-db"], expands_to="data"),
                DiagramNode(id="obs", label="Obs", record_ids=["R-obs"]),
            ]),
            view("data", [
                DiagramNode(id="db", label="DB", record_ids=["R-db"]),
                DiagramNode(id="queue", label="Q", record_ids=["R-q", "R-db"]),
            ]),
        ],
        failure_modes=[fm("FM-1", ["REQ-001"], "db"), fm("FM-2", ["REQ-003"], "obs")],
        threats=[Threat(id="T-1", target="db", stride="T", description="d", mitigation="m",
                        record_ids=["R-db"])],
        edge_cases=[EdgeCase(id="EC-1", scenario="s", input_class="empty",
                             expected_behaviour="e", record_ids=["R-q"], test="t")],
        resilience_tests=[ResilienceTest(id="RT-1", kind="chaos", target="db", hypothesis="h",
                                         method="m", success_criteria="s",
                                         failure_mode_ids=["FM-1"])],
    )  # fmt: skip


@pytest.fixture
def reqs() -> list[Requirement]:
    return [req(1), req(2), req(3)]


def test_why_for_node_resolves_through_its_records(
    design: CloudDesign, reqs: list[Requirement]
) -> None:
    idx = TraceIndex.build(design, reqs)
    assert idx.why("db") == ["REQ-001"]
    assert idx.why("queue") == ["REQ-001", "REQ-002"]
    assert idx.why("R-q") == ["REQ-001", "REQ-002"]
    assert idx.why("FM-2") == ["REQ-003"]
    assert idx.why("T-1") == ["REQ-001"]
    assert idx.why("EC-1") == ["REQ-001", "REQ-002"]
    assert idx.why("RT-1") == ["REQ-001"]
    assert idx.why("user") == []
    with pytest.raises(KeyError):
        idx.why("nope")


def test_touches_lists_everything_a_requirement_reaches(
    design: CloudDesign, reqs: list[Requirement]
) -> None:
    idx = TraceIndex.build(design, reqs)
    assert idx.touches("REQ-001") == {
        "records": ["R-db", "R-q"],
        "nodes": ["db", "queue"],
        "views": ["overview", "data"],
        "failure_modes": ["FM-1"],
        "tests": ["EC-1", "RT-1"],
    }
    assert idx.touches("REQ-002")["nodes"] == ["queue"]
    assert idx.touches("REQ-002")["views"] == ["data"]
    assert idx.touches("REQ-404") == {
        "records": [], "nodes": [], "views": [], "failure_modes": [], "tests": []
    }  # fmt: skip


def test_orphan_appears_after_withdrawal(design: CloudDesign) -> None:
    live = [req(1), req(2), req(3)]
    assert TraceIndex.build(design, live).orphans() == []
    after = [req(1), req(2), req(3, "withdrawn")]
    assert TraceIndex.build(design, after).orphans() == ["FM-2", "R-obs", "obs"]


def test_orphans_treat_unregistered_ids_as_dead_and_changed_as_live(design: CloudDesign) -> None:
    only_changed = [req(1, "changed"), req(2, "changed")]
    assert TraceIndex.build(design, only_changed).orphans() == ["FM-2", "R-obs", "obs"]


def test_a_node_stays_live_while_any_of_its_records_is_live(design: CloudDesign) -> None:
    idx = TraceIndex.build(design, [req(2), req(3)])
    assert idx.orphans() == ["FM-1", "R-db", "db"]


def test_impact_returns_exact_areas_and_views(design: CloudDesign, reqs: list[Requirement]) -> None:
    idx = TraceIndex.build(design, reqs)
    assert idx.impact(["REQ-001"]) == (
        [CoverageArea.operational_db, CoverageArea.messaging_eventing],
        ["overview", "data"],
    )
    assert idx.impact(["REQ-003"]) == (
        [CoverageArea.cdn, CoverageArea.observability],
        ["overview"],
    )
    assert idx.impact(["REQ-002"]) == ([CoverageArea.messaging_eventing], ["data"])
    assert idx.impact(["REQ-002", "REQ-003"]) == (
        [CoverageArea.cdn, CoverageArea.messaging_eventing, CoverageArea.observability],
        ["overview", "data"],
    )
    assert idx.impact([]) == ([], [])


def test_records_behind_resolves_elements_to_their_records(
    design: CloudDesign, reqs: list[Requirement]
) -> None:
    idx = TraceIndex.build(design, reqs)
    assert idx.records_behind("R-q") == ["R-q"]
    assert idx.records_behind("queue") == ["R-db", "R-q"]
    assert idx.records_behind("T-1") == ["R-db"]
    assert idx.records_behind("EC-1") == ["R-q"]
    assert idx.records_behind("FM-2") == ["R-obs"]
    assert idx.records_behind("user") == []
    assert idx.records_behind("cost") == []
