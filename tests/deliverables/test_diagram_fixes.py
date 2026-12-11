from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from xml.etree import ElementTree as ET

import pytest

from csa.deliverables import diagram_views as dv
from csa.deliverables.diagram_planner import PlannedDiagram
from csa.deliverables.drawio import drawio_mismatches, to_drawio
from csa.deliverables.layout import page_defects
from csa.deliverables.minutes import _utc
from csa.deliverables.package import _description, _figure_size
from csa.review import critics
from csa.schemas.decision import CoverageArea
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import NAVIGATION_GROUP, DiagramEdge, DiagramNode, DiagramView, is_async
from csa.schemas.implementation import ApiEndpoint, EventContract
from tests.deliverables.conftest import rec


def node(nid: str, label: str = "", rids: list[str] | None = None) -> DiagramNode:
    return DiagramNode(id=nid, label=label or nid, record_ids=rids or [])


def test_an_exact_service_name_wins_and_ambiguous_names_match_nothing() -> None:
    api = rec(CoverageArea.compute_model, id="R-api", chosen="Cloud Run")
    worker = rec(CoverageArea.etl_elt, id="R-worker", chosen="Cloud Run Worker")
    assert dv.match_record("Cloud Run Worker", [api, worker]) == "R-worker"
    assert dv.match_record("Cloud Run", [api, worker]) == "R-api"
    twin = rec(CoverageArea.storage, id="R-twin", chosen="Cloud Run")
    assert dv.match_record("Cloud Run", [api, twin]) is None


def test_a_planned_sequence_keeps_only_the_interactions_of_its_records() -> None:
    hops = [
        dv.Hop(dv.CLIENT_ID, "R-orders", "POST /orders", "https", "EP-1"),
        dv.Hop("R-orders", "R-db", "insert", "sql", "EP-1"),
        dv.Hop(dv.CLIENT_ID, "R-health", "GET /health", "https", "EP-2"),
    ]
    planned = PlannedDiagram(id="seq", title="t", kind="sequence", purpose="p",
                             record_ids=["R-orders"])  # fmt: skip
    assert [h.source_id for h in dv._planned_hops(planned, hops)] == ["EP-1", "EP-1"]
    every = planned.model_copy(update={"record_ids": []})
    assert len(dv._planned_hops(every, hops)) == 3


def test_repair_never_duplicates_a_node_id() -> None:
    records = [rec(CoverageArea.compute_model, id="R1"), rec(CoverageArea.storage, id="R2")]
    design = CloudDesign(cloud="gcp", records=records)
    taken = node("rec_r2", "something else", ["R1"])
    overview = DiagramView(id="ov", title="ov", kind="overview", nodes=[taken], edges=[])
    [repaired], _ = dv.repair_views([overview], design)
    ids = [n.id for n in repaired.nodes]
    assert len(ids) == len(set(ids)) and "rec_r2_2" in ids


def _view() -> DiagramView:
    nodes = [node("api", "Cloud Run API"), node("db", "Cloud SQL")]
    edge = DiagramEdge(src="api", dst="db", label="reads orders", protocol="sql")
    return DiagramView(id="ov", title="ov", kind="overview", nodes=nodes, edges=[edge])


def test_drawio_validation_compares_labels_and_connection_counts() -> None:
    view = _view()
    xml = to_drawio([view])
    assert drawio_mismatches(xml, [view]) == []
    renamed = xml.replace("Cloud Run API", "Unapproved Oracle VM")
    assert any("labelled" in m for m in drawio_mismatches(renamed, [view]))
    relabelled = xml.replace("reads orders", "deletes orders")
    assert drawio_mismatches(relabelled, [view])
    doubled = view.model_copy(update={"edges": [*view.edges, *view.edges]})
    assert any("missing" in m for m in drawio_mismatches(xml, [doubled]))


def test_a_routed_connector_is_measured_along_its_waypoints() -> None:
    boxes = "".join(
        f'<mxCell id="n:{n}" vertex="1" parent="1" value="{n}">'
        f'<mxGeometry x="{x}" y="0" width="100" height="60"/></mxCell>'
        for n, x in (("a", 0), ("b", 200), ("c", 400))
    )
    route = '<Array as="points"><mxPoint x="50" y="150"/><mxPoint x="450" y="150"/></Array>'
    edge = (
        '<mxCell id="e" edge="1" parent="1" source="n:a" target="n:c">'
        f'<mxGeometry relative="1">{route}</mxGeometry></mxCell>'
    )
    page = ET.fromstring(
        '<diagram id="v"><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        f"{boxes}{edge}</root></mxGraphModel></diagram>"
    )
    assert not [d for d in page_defects("v", page, False) if "runs through" in d]
    straight = ET.fromstring(ET.tostring(page))
    for arr in straight.iter("Array"):
        arr.clear()
    assert [d for d in page_defects("v", straight, False) if "runs through n:b" in d]


def test_figures_fit_the_page_height_and_width() -> None:
    assert _figure_size(1139, 3297) == "height=8in"
    assert _figure_size(1335, 376) == "width=6.50in"
    assert _figure_size(480, 240) == "width=5.00in"


def test_a_view_with_an_empty_label_is_still_described() -> None:
    view = DiagramView(id="v", title="v", kind="flow", nodes=[node("n1", " ")], edges=[])
    view = view.model_copy(update={"nodes": [DiagramNode(id="n1", label="", record_ids=[])]})
    assert "n1" in _description(view)


@pytest.mark.parametrize("protocol", ["Pub/Sub", "pub-sub", "PUBSUB", "Cloud Tasks queue"])
def test_pubsub_spellings_are_async(protocol: str) -> None:
    assert is_async(DiagramEdge(src="a", dst="b", label="publish", protocol=protocol))


def test_signoff_times_are_shown_in_utc() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    assert _utc(datetime(2026, 12, 9, 10, 30, tzinfo=ist)) == datetime(
        2026, 12, 9, 5, 0, tzinfo=UTC
    )
    naive = datetime(2026, 12, 9, 10, 30)
    assert _utc(naive) == naive


async def test_missing_connection_fmea_cannot_be_overruled(monkeypatch: Any) -> None:
    gap = f"a->b: {critics.CONNECTION_GAP}"
    monkeypatch.setattr(critics, "fmea_defects", lambda _: [gap])
    [objection] = await critics.failure_mode_critic({"design": None}, None)  # type: ignore[arg-type]
    assert objection.severity == "must"


def test_tco_shows_the_horizon_in_years_not_under_usd() -> None:
    from csa.deliverables.package import _tco_md

    text = _tco_md({"build": 1000.0, "years": 3.0, "monthly_list": 10.0, "total_list": 1360.0})
    assert text.startswith("Planning horizon: 3 years.")
    assert "| Item | USD |" in text and "years" not in text.split("\n\n", 1)[1]


def test_a_navigation_node_is_neither_an_orphan_nor_a_component_needing_a_failure_mode() -> None:
    records = [rec(CoverageArea.compute_model, id="R1")]
    box = node("box", "App", ["R1"])
    portal = DiagramNode(
        id="view_flow", label="View: Flow", record_ids=["R1"], expands_to="flow",
        group=NAVIGATION_GROUP,
    )  # fmt: skip
    client = DiagramNode(id="client", label="Client", record_ids=[], external=True)
    overview = DiagramView(
        id="ov", title="ov", kind="overview", nodes=[client, box, portal],
        edges=[DiagramEdge(src="client", dst="box", label="GET /")],
    )  # fmt: skip
    flow_box = node("f1", "App", ["R1"])
    flow = DiagramView(id="flow", title="f", kind="flow", nodes=[flow_box], edges=[])
    design = CloudDesign(cloud="gcp", records=records, views=[overview, flow])
    assert not [d for d in critics.diagram_defects(design) if "view_flow" in d]
    assert not [d for d in critics.fmea_defects(design) if d.startswith("view_flow")]


def test_an_endpoint_fans_out_from_its_handler_to_each_backing_service() -> None:
    records = [
        rec(CoverageArea.waf_ddos, id="waf"),
        rec(CoverageArea.compute_model, id="app"),
        rec(CoverageArea.operational_db, id="db"),
        rec(CoverageArea.storage, id="blob"),
        rec(CoverageArea.idempotency_dedup, id="idem"),
    ]
    endpoint = ApiEndpoint(
        id="api-1", method="POST", path="/orders", auth="Entra ID", request_schema="order",
        response_schema="id", error_codes=["409"], idempotency="key", rate_limit="n/a",
        record_ids=["waf", "app", "idem", "db", "blob"], requirement_ids=["R-1"],
    )  # fmt: skip
    design = CloudDesign(cloud="azure", records=records, api_endpoints=[endpoint])
    acts = dv.interactions(design)
    assert {(h.src, h.dst) for h in acts.hops} == {
        (dv.CLIENT_ID, "waf"),
        ("waf", "app"),
        ("app", "db"),
        ("app", "blob"),
        ("waf", dv.CLIENT_ID),
    }
    assert acts.gaps == ()


def test_an_event_between_practice_records_draws_no_invented_actor() -> None:
    records = [
        rec(CoverageArea.alerting, id="alerts"),
        rec(CoverageArea.rollback, id="rollback"),
    ]
    event = EventContract(
        id="ev-1", channel="topics/rollback", producer="alerts", consumer="rollback",
        payload_schema="alert", ordering_key="none", retry_policy="3x", dlq="none",
        record_ids=["alerts", "rollback"], requirement_ids=["R-1"],
    )  # fmt: skip
    acts = dv.interactions(CloudDesign(cloud="azure", records=records, event_contracts=[event]))
    assert acts.externals == {} and acts.hops == ()


def test_an_external_label_from_a_long_participant_name_stays_within_the_limit() -> None:
    from csa.deliverables.layout import MAX_LABEL_CHARS

    name = "azure monitor action group that pages the on-call engineer through the paging tool"
    node = dv._external_node("ext:monitor", name)
    assert len(node.label) <= MAX_LABEL_CHARS
    assert node.label.endswith("\n(no decision record)")


def test_a_connector_that_skips_a_box_is_routed_around_it() -> None:
    from csa.deliverables.layout import clear_route

    a, b, c = (0.0, 0.0, 190.0, 74.0), (270.0, 0.0, 190.0, 74.0), (540.0, 0.0, 190.0, 74.0)
    assert clear_route(a, b, [c]) == []
    points = clear_route(a, c, [b])
    assert points
    nodes = [dv.DiagramNode(id=i, label=i, record_ids=[]) for i in "abc"]
    view = DiagramView(
        id="v", title="v", kind="flow", nodes=nodes,
        edges=[DiagramEdge(src="a", dst="b", label="1"), DiagramEdge(src="b", dst="c", label="2"),
               DiagramEdge(src="a", dst="c", label="3")],
    )  # fmt: skip
    page = ET.fromstring(to_drawio([view])).find("diagram")
    assert page is not None
    assert not [d for d in page_defects("v", page, False) if "runs through" in d]


def test_the_drawn_page_is_never_more_tangled_than_the_stated_order() -> None:
    from csa.deliverables.drawio import _page
    from csa.deliverables.layout import tangle

    nodes = [dv.DiagramNode(id=f"n{i}", label=f"n{i}", record_ids=[], group=f"g{i % 3}")
             for i in range(9)]  # fmt: skip
    edges = [DiagramEdge(src=f"n{i}", dst=f"n{(i * 4 + 1) % 9}", label=str(i)) for i in range(9)]
    view = DiagramView(id="v", title="v", kind="flow", nodes=nodes, edges=edges)
    page = ET.fromstring(to_drawio([view])).find("diagram")
    assert page is not None
    assert tangle(page) <= tangle(_page(view, None))


def test_a_connector_boxed_in_on_both_axes_takes_three_bends_through_free_channels() -> None:
    from csa.deliverables.layout import _segments, _shrunk, _through, clear_route

    def box(col: int, row: int) -> tuple[float, float, float, float]:
        return col * 270.0, row * 126.0, 190.0, 74.0

    grid = [(c, r) for c in range(3) for r in range(3)]
    others = [box(*c) for c in grid if c not in ((0, 0), (2, 2))]
    points = clear_route(box(0, 0), box(2, 2), others)
    assert len(points) == 3
    path = _segments([(95.0, 37.0), *points, (635.0, 289.0)])
    assert not any(_through(seg, _shrunk(o)) for seg in path for o in others)


def test_zones_and_members_are_reordered_until_a_tangled_overview_is_readable() -> None:
    from pathlib import Path

    from csa.deliverables.drawio import _add_page
    from csa.deliverables.layout import tangle
    from csa.schemas.diagram import DiagramView

    fixture = Path(__file__).parent / "fixtures" / "tangled_overview.json"
    view = DiagramView.model_validate_json(fixture.read_text())
    mxfile = ET.Element("mxfile")
    _add_page(mxfile, view)
    page = mxfile[0]
    assert tangle(page) == (0, 0)
    zones = [c.get("value") for c in page.iter("mxCell") if c.get("id", "").startswith("zone:")]
    assert zones[0] == "External Actors"
