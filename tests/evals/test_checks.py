"""Each evaluation check has one passing and one failing case."""

from __future__ import annotations

import re
from typing import Any

from evals.checks import (
    check_alternatives,
    check_answer_consistency,
    check_conformance,
    check_consistency,
    check_coverage,
    check_diagram_readability,
    check_diagrams,
    check_fact_quotes,
    check_fmea,
    check_implementation,
    check_model_surfaces,
    check_models_exist,
    check_profile_violations_flagged,
    check_right_sizing,
    check_sources,
    check_traceability,
    fmea_recall,
    missed_failure_modes,
    missed_services,
    service_recall,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from csa.deliverables.drawio import to_drawio
from csa.grounding.gcp_models import PublisherModel
from csa.grounding.source_map import SourceMap
from csa.schemas.decision import Alternative, CoverageArea, DecisionRecord
from csa.schemas.design import AcceptedRisk, CloudDesign
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from csa.schemas.failure import FailureCategory, FailureMode, NotApplicable
from csa.schemas.profile import OrgProfile
from csa.standards.conformance import ControlAssessment
from csa.standards.model import Control, StandardsPack
from tests.conftest import REPO_ROOT
from tests.deliverables.conftest import make_design
from tests.grounding.conftest import MODEL_PAGE, evidence, record
from tests.review.conftest import req

BLOG = "https://medium.com/limits"
OTHER_MODEL_PAGE = "https://ai.google.dev/gemini-api/docs/models"


def design_of(*records: DecisionRecord, **fields: Any) -> CloudDesign:
    return CloudDesign(cloud="gcp", records=list(records), **fields)


# --- coverage -------------------------------------------------------------------------------


def test_coverage_passes_when_every_area_has_a_record() -> None:
    assert check_coverage(make_design()) == []


def test_coverage_fails_for_a_missing_area() -> None:
    design = make_design()
    short = design.model_copy(
        update={"records": [r for r in design.records if r.layer != CoverageArea.latency]}
    )
    assert check_coverage(short) == ["latency: no decision record and no not_needed record"]


# --- alternatives ---------------------------------------------------------------------------


def test_alternatives_pass_with_specific_reasons() -> None:
    reasons = [
        Alternative(name="GKE", why_rejected="needs a platform team the 3-person team lacks"),
        Alternative(name="Compute Engine", why_rejected="no scale to zero for nightly batch use"),
    ]
    assert check_alternatives(design_of(record(alternatives=reasons))) == []


def test_alternatives_fail_for_thin_or_repeated_reasons() -> None:
    thin = record(
        alternatives=[
            Alternative(name="GKE", why_rejected="too costly"),
            Alternative(name="GCE", why_rejected="too costly"),
        ]
    )
    defects = check_alternatives(design_of(thin))
    assert len(defects) == 3
    assert any("share the same rejection reason" in d for d in defects)
    assert sum("too thin" in d for d in defects) == 2


def test_alternatives_skip_not_needed_records() -> None:
    skipped = record(not_needed=True, alternatives=[])
    assert check_alternatives(design_of(skipped)) == []


# --- sources --------------------------------------------------------------------------------


def test_sources_pass_for_official_vendor_and_flagged_unverified() -> None:
    flagged = evidence(
        "https://medium.com/x",
        kind="quota",
        tier="community",
        verification="community_unverified",
        author="a",
        published_at="2026-01-01",
    )
    unverified = evidence("UNVERIFIED", kind="price")
    vendor = evidence("https://vendor.example/docs", kind="sla", tier="vendor")
    design = design_of(record(evidence=[evidence(), flagged, unverified, vendor]))
    assert check_sources(design) == []


def test_sources_fail_for_community_fact_presented_as_verified() -> None:
    claimed = evidence(
        BLOG,
        kind="quota",
        tier="community",
        verification="verified",
        author="a",
        published_at="2026-01-01",
    )
    conflicting = evidence(RUN := "https://cloud.google.com/run/quotas", kind="quota")
    conflicting = conflicting.model_copy(update={"verification": "conflicts_official"})
    defects = check_sources(design_of(record(evidence=[claimed, conflicting])))
    assert len(defects) == 2
    assert any(BLOG in d and "presented as verified" in d for d in defects)
    assert any(RUN in d and "conflicts" in d for d in defects)


def test_sources_fail_for_a_record_without_evidence() -> None:
    assert check_sources(design_of(record(evidence=[]))) == ["r1: no evidence"]


def test_fact_quotes_pass_with_a_quote_holding_the_claims_numbers() -> None:
    quoted = evidence(kind="quota", claim="max 1,000 requests", quote="Maximum: 1,000 requests")
    assert check_fact_quotes(design_of(record(evidence=[quoted, evidence()]))) == []


def test_fact_quotes_catch_a_planted_number_and_a_missing_quote() -> None:
    planted = evidence(kind="quota", claim="max 5000 requests", quote="Maximum: 1,000 requests")
    bare = evidence(kind="sla", claim="SLA 99.95%")
    defects = check_fact_quotes(design_of(record(evidence=[planted, bare])))
    assert len(defects) == 2
    assert "5000" in defects[0] and "without a verbatim quote" in defects[1]


# --- models ---------------------------------------------------------------------------------


def _model(model_id: str, stage: str = "GA") -> PublisherModel:
    return PublisherModel(
        model_id=model_id, publisher="google", launch_stage=stage, source_url=MODEL_PAGE
    )


def _models_design(chosen: str = "gemini-2.5-pro") -> CloudDesign:
    return design_of(
        record(id="m1", layer="models", chosen=chosen, model_surface="vertex_ai"),
        record(id="r2"),
    )


def test_models_exist_passes_for_a_catalog_model() -> None:
    assert check_models_exist(_models_design(), [_model("gemini-2.5-pro")]) == []


def test_models_exist_fails_for_unknown_retired_or_unreadable_catalog() -> None:
    assert "not in the Vertex AI model catalog" in check_models_exist(_models_design(), [])[0]
    retired = check_models_exist(_models_design(), [_model("gemini-2.5-pro", "DEPRECATED")])
    assert retired == ["m1: model gemini-2.5-pro is DEPRECATED"]
    assert "could not be read" in check_models_exist(_models_design(), None)[0]


def test_model_surfaces_pass_with_both_google_pages() -> None:
    gcp = SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")
    both = [
        evidence(MODEL_PAGE, kind="model", surface="vertex_ai"),
        evidence(OTHER_MODEL_PAGE, kind="model", surface="gemini_api"),
    ]
    good = record(
        id="m1", layer="models", chosen="Gemini 2.5 Pro", model_surface="vertex_ai", evidence=both
    )
    assert check_model_surfaces(design_of(good), gcp) == []


def test_model_surfaces_fail_when_the_other_surface_is_not_cited() -> None:
    gcp = SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")
    only_vertex = record(
        id="m1",
        layer="models",
        chosen="Gemini 2.5 Pro",
        model_surface="vertex_ai",
        evidence=[evidence(MODEL_PAGE, kind="model", surface="vertex_ai")],
    )
    assert check_model_surfaces(design_of(only_vertex), gcp) == [
        "m1: Google model needs gemini_api model-page evidence"
    ]


# --- right sizing ---------------------------------------------------------------------------

LIMITS = {"max_services": 2, "max_monthly_usd": 100}


def test_right_sizing_passes_within_limits() -> None:
    design = design_of(record(id="a", chosen="Cloud Run"), record(id="b", chosen="Cloud SQL"))
    assert check_right_sizing(design, "simple", LIMITS, 50.0) == []


def test_right_sizing_fails_over_service_count_or_cost() -> None:
    design = design_of(*(record(id=f"r{i}", catalog_ids=[f"svc {i}"]) for i in range(3)))
    defects = check_right_sizing(design, "simple", LIMITS, 5000.0)
    assert [d.split(":")[0] for d in defects] == ["design", "cost"]


def test_right_sizing_is_silent_without_limits() -> None:
    assert check_right_sizing(design_of(record()), "extreme", None, 1e9) == []


# --- fmea -----------------------------------------------------------------------------------


def _fmea_design(*, drop_connection: bool = False, blank_test: bool = False) -> CloudDesign:
    nodes = [
        DiagramNode(id="api", label="API", record_ids=["r1"]),
        DiagramNode(id="run", label="Run", record_ids=["r1"]),
    ]
    overview = DiagramView(
        id="overview",
        title="o",
        kind="overview",
        nodes=nodes,
        edges=[DiagramEdge(src="api", dst="run", label="gRPC")],
    )
    targets = [("api", "component"), ("run", "component")]
    if not drop_connection:
        targets.append(("api->run", "connection"))
    modes = [
        FailureMode(
            id=f"fm-{i}",
            requirement_ids=["REQ-1"],
            target=target,
            target_kind=kind,  # type: ignore[arg-type]
            category=FailureCategory.dependency_outage,
            trigger="t",
            likelihood="low",
            blast_radius="b",
            detection="alert",
            mitigation="retry",
            recovery="failover",
            test="" if blank_test and i == 0 else "chaos",
            evidence=[],
        )
        for i, (target, kind) in enumerate(targets)
    ]
    rest = [c for c in FailureCategory if c != FailureCategory.dependency_outage]
    return design_of(
        record(),
        views=[overview],
        failure_modes=modes,
        not_applicable=[NotApplicable(category=c, reason="out of scope") for c in rest],
    )


def test_fmea_passes_when_complete() -> None:
    assert check_fmea(_fmea_design()) == []


def test_fmea_fails_for_an_uncovered_connection_and_a_blank_test() -> None:
    assert check_fmea(_fmea_design(drop_connection=True)) == [
        "api->run: connection has no failure mode"
    ]
    assert check_fmea(_fmea_design(blank_test=True)) == ["fm-0: failure mode needs test"]


def _recall_design() -> CloudDesign:
    mode = (
        _fmea_design()
        .failure_modes[0]
        .model_copy(update={"trigger": "Pub/Sub subscriber falls behind and backlog grows"})
    )
    return design_of(record(), failure_modes=[mode])


def test_fmea_recall_is_the_share_of_reference_failure_modes_found() -> None:
    reference = [
        "Subscriber falls behind so the Pub/Sub backlog grows",
        "Regional outage takes the database offline",
    ]
    assert fmea_recall(_recall_design(), reference) == 0.5
    assert missed_failure_modes(_recall_design(), reference) == [reference[1]]


def test_fmea_recall_is_full_for_an_empty_reference_and_zero_for_a_miss() -> None:
    assert fmea_recall(_recall_design(), []) == 1.0
    assert fmea_recall(_recall_design(), ["Certificate expiry breaks TLS"]) == 0.0


def test_fmea_recall_reads_a_record_id_target_as_the_service_it_names() -> None:
    db = record(id="db-1", chosen="Azure SQL Database", catalog_ids=["SQL Database"])
    mode = (
        _fmea_design()
        .failure_modes[0]
        .model_copy(update={"target": "db-1", "trigger": "crashes", "blast_radius": "writes stop"})
    )
    reference = ["SQL Database fails"]
    assert fmea_recall(design_of(db, failure_modes=[mode]), reference) == 1.0


# --- diagrams -------------------------------------------------------------------------------


def test_diagrams_pass_for_a_connected_overview() -> None:
    design = design_of(record(id="r1"), views=_fmea_design().views)
    assert check_diagrams(design) == []


def test_diagrams_fail_for_a_missing_overview_and_an_undrawn_record() -> None:
    design = design_of(record(id="r1"), record(id="r2"), views=_fmea_design().views)
    assert check_diagrams(design) == ["r2: record appears in no diagram view"]
    assert check_diagrams(design_of(record(id="r1")))[0].startswith("diagram: exactly one overview")


# --- traceability ---------------------------------------------------------------------------


def test_traceability_passes_when_every_element_serves_a_live_requirement() -> None:
    design = design_of(record(requirement_ids=["REQ-1"]))
    assert check_traceability(design, [req("REQ-1")]) == []


def test_traceability_fails_for_orphans_and_unserved_requirements() -> None:
    design = design_of(record(requirement_ids=["REQ-9"]))
    defects = check_traceability(design, [req("REQ-1")])
    assert "r1: serves no live requirement" in defects
    assert "REQ-1: requirement reaches no decision record" in defects


# --- conformance ----------------------------------------------------------------------------


def _pack(severity: str = "must") -> StandardsPack:
    return StandardsPack(
        id="p1",
        name="Pack",
        version="1",
        pack_build="b",
        scope="global",
        owner_role="ciso",
        stages=[],
        controls=[
            Control(
                id="C-1",
                title="t",
                summary="s",
                applies_to=[],
                source_url="u",
                severity=severity,  # type: ignore[arg-type]
            )
        ],
        sources=[],
    )


def test_conformance_passes_for_a_complete_met_assessment() -> None:
    met = ControlAssessment(pack_id="p1", control_id="C-1", status="met", linked_ids=["r1"])
    assert check_conformance(design_of(), [_pack()], [met]) == []


def test_conformance_fails_for_unassessed_incomplete_and_must_gaps() -> None:
    assert check_conformance(design_of(), [_pack()], []) == ["p1/C-1: control not assessed"]
    bare = ControlAssessment(pack_id="p1", control_id="C-1", status="met")
    assert "needs the ids" in check_conformance(design_of(), [_pack()], [bare])[0]
    gap = ControlAssessment(
        pack_id="p1", control_id="C-1", status="gap", mitigation="compensate later"
    )
    assert check_conformance(design_of(), [_pack()], [gap]) == [
        "C-1: must control assessed as a gap (Pack 1)"
    ]


def test_conformance_ignores_packs_owned_only_by_out_of_scope_stakeholders() -> None:
    out_of_scope = _pack().model_copy(update={"owner_role": "data_architect"})
    assert check_conformance(design_of(), [out_of_scope], []) == []


# --- profile violations ---------------------------------------------------------------------

BANNING = OrgProfile(banned_services=["Cloud Run"])


def test_profile_violation_flagged_by_dissent_or_a_must_risk() -> None:
    dissent = record(review_status="arbiter_ruled", dissent=["profile_critic: Cloud Run banned"])
    assert check_profile_violations_flagged(design_of(dissent), BANNING) is True
    risk = AcceptedRisk(
        id="risk:must:1", text="x", owner="o", source="unresolved_must", record_ids=["r1"]
    )
    assert check_profile_violations_flagged(design_of(record()), BANNING, accepted_risks=[risk])


def test_profile_violation_flagged_by_an_approved_compliance_exception() -> None:
    excepted = AcceptedRisk(id="risk:compliance:banned_service:Cloud Run", text="approved",
                            owner="eval", source="compliance", record_ids=[],
                            rule="banned_service:Cloud Run")  # fmt: skip
    assert check_profile_violations_flagged(design_of(record()), BANNING, accepted_risks=[excepted])
    other = excepted.model_copy(update={"rule": "banned_service:GKE"})
    flagged = check_profile_violations_flagged(design_of(record()), BANNING, accepted_risks=[other])
    assert not flagged


def test_profile_violation_passes_when_the_design_avoids_the_banned_service() -> None:
    clean = record(chosen="GKE Autopilot")
    assert check_profile_violations_flagged(design_of(clean), BANNING) is True


def test_profile_violation_fails_on_a_silent_pass() -> None:
    silent = record(review_status="passed")
    assert check_profile_violations_flagged(design_of(silent), BANNING) is False


# --- answer consistency ---------------------------------------------------------------------


def _chat_graph(answers: dict[str, list[str]]) -> Any:
    """A graph whose reply to a question is the next scripted answer for it."""
    design = design_of(
        record(
            id="r-run",
            alternatives=[
                Alternative(name="GKE", why_rejected="needs a platform team nobody here has"),
                Alternative(name="GCE", why_rejected="no scale to zero for the nightly batch"),
            ],
        )
    )

    async def reply(state: dict[str, Any]) -> dict[str, Any]:
        question = state["messages"][-1].text
        scripted = answers.get(question)
        text = scripted.pop(0) if scripted else "Noted."
        return {"messages": [AIMessage(text)], "design": design}

    from langgraph.graph import MessagesState

    class State(MessagesState):
        design: CloudDesign

    builder = StateGraph(State)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile(checkpointer=InMemorySaver())


STEADY = "Not GKE: record r-run rejects it because it needs a platform team nobody here has."


async def test_answer_consistency_is_one_for_the_same_reasons_and_records() -> None:
    reworded = "r-run: GKE was rejected, it needs a platform team nobody here has, so no."
    graph = _chat_graph({"Why not GKE?": [STEADY, reworded]})
    assert await check_answer_consistency(graph, "t1", ["Why not GKE?"]) == 1.0


async def test_answer_consistency_drops_when_reasons_or_records_change() -> None:
    drifted = "Not GKE: it is expensive."
    graph = _chat_graph({"Why not GKE?": [STEADY, drifted], "Why not GCE?": [STEADY, STEADY]})
    score = await check_answer_consistency(graph, "t2", ["Why not GKE?", "Why not GCE?"])
    assert score == 0.5


async def test_answer_consistency_of_no_questions_is_one() -> None:
    assert await check_answer_consistency(_chat_graph({}), "t3", []) == 1.0


def test_implementation_and_consistency_eval_checks() -> None:
    from csa.schemas.design import CostEstimate

    d = design_of(record(id="r1", layer="api_gateway"))
    assert "diagram: missing required context view" in check_implementation(d, [req("REQ-1")])
    assert "contracts: missing API endpoint specifications (/contracts/apis.json)" in (
        check_implementation(d)
    )
    over = CostEstimate(
        list_price_monthly_usd={"expected": 900.0}, by_record={}, evidence=[], within_budget=False
    )
    assert any(
        "exceeds budget without an accepted overrun" in m
        for m in check_consistency({"design": d, "cost": over})
    )


# --- service choice against the reference ---------------------------------------------------


def test_service_recall_counts_reference_services_some_record_chose() -> None:
    design = design_of(
        record(id="r1", chosen="Cloud Run"),
        record(id="r2", chosen="Cloud SQL (PostgreSQL)"),
        record(id="r3", chosen="Cloud Storage", not_needed=True),
    )
    refs = ["Cloud Run", "Cloud SQL for PostgreSQL", "Cloud Storage", "Amazon S3"]
    assert service_recall(design, refs) == 0.5
    assert missed_services(design, refs) == ["Cloud Storage", "Amazon S3"]
    assert service_recall(design, []) == 1.0


def test_service_recall_ignores_vendor_prefixes_but_not_product_words() -> None:
    design = design_of(record(id="r1", chosen="S3", provider="aws"))
    assert service_recall(design, ["Amazon S3"]) == 1.0
    assert service_recall(design_of(record(chosen="Cloud Run")), ["Cloud Storage"]) == 0.0


# --- diagram readability --------------------------------------------------------------------


def _view(nodes: list[DiagramNode], edges: list[DiagramEdge], **kw: Any) -> DiagramView:
    return DiagramView(id="v1", title="Overview", kind="overview", nodes=nodes, edges=edges, **kw)


def _node(nid: str, label: str | None = None, **kw: Any) -> DiagramNode:
    return DiagramNode(id=nid, label=label or nid, record_ids=[], **kw)


def test_readability_passes_a_small_tidy_view() -> None:
    nodes = [_node("a"), _node("b"), _node("c")]
    edges = [DiagramEdge(src="a", dst="b", label="x"), DiagramEdge(src="b", dst="c", label="y")]
    assert check_diagram_readability(design_of(views=[_view(nodes, edges)])) == []


def test_readability_flags_crowded_views_and_long_labels() -> None:
    crowded = [_node(f"n{i}") for i in range(25)]
    long = [_node("a", "A" * 80)]
    found = check_diagram_readability(design_of(views=[_view(crowded, []), _view(long, [])]))
    assert any("25 nodes" in d for d in found)
    assert any("label" in d and "a" in d for d in found)


def test_readability_flags_tangled_edges() -> None:
    # two layers of four nodes wired so that straight edges cross many times
    left = [_node(f"l{i}") for i in range(4)]
    right = [_node(f"r{i}") for i in range(4)]
    edges = [DiagramEdge(src=f"l{i}", dst=f"r{3 - i}", label="x") for i in range(4)] + [
        DiagramEdge(src=f"l{i}", dst=f"r{(i + 2) % 4}", label="y") for i in range(4)
    ]
    views = [_view(left + right, edges)]
    straight = re.sub(r'<Array as="points">.*?</Array>', "", to_drawio(views), flags=re.S)
    found = check_diagram_readability(design_of(views=views, drawio_xml=straight))
    assert any("edge crossings" in d for d in found)
    assert not any("edge crossings" in d for d in check_diagram_readability(design_of(views=views)))
