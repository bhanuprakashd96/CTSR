from __future__ import annotations

import pytest
from langgraph.store.memory import InMemoryStore

from csa.review.stakeholders import (
    AGENT_STAKEHOLDERS,
    DEVILS_ADVOCATE,
    RACI,
    RaisedObjection,
    StakeholderOutput,
    active_stakeholders,
    human_stakeholder,
    records_json,
    stakeholder,
    stakeholder_review,
)
from csa.schemas.cloud import Cloud
from csa.schemas.design import CostEstimate
from csa.schemas.profile import OrgProfile
from csa.standards.conformance import ControlAssessment
from csa.standards.model import Control, StandardsPack
from tests.review.conftest import (
    MakeCtx,
    ReviewRunner,
    design,
    human_objection,
    in_graph,
    rec,
)
from tests.stages.conftest import BRIEF

ROSTER = [
    "business_sponsor", "enterprise_architect", "solution_architect", "arbiter", "ciso",
    "compliance_dpo", "finops", "sre", "platform_devops", "data_architect", "ai_ml_lead",
    "responsible_ai", "engineering_lead", "qa_lead", "procurement", "ux_advocate",
    "project_manager",
]  # fmt: skip


def test_roster_is_seventeen_agents_plus_the_runtime_human_seat() -> None:
    assert [s.key for s in AGENT_STAKEHOLDERS] == ROSTER
    assert not any(s.is_human for s in AGENT_STAKEHOLDERS)
    human = human_stakeholder(OrgProfile(external_stakeholder_title="Client CTO"))
    assert (human.key, human.title, human.is_human, human.signs_off) == (
        "external_human",
        "Client CTO",
        True,
        ("final",),
    )
    assert stakeholder("sre").title.startswith("SRE")


def test_raci_accountability_matches_the_spec() -> None:
    assert RACI["framing"].a == ("business_sponsor",)
    assert "business_sponsor" in RACI["ideation"].a
    assert "enterprise_architect" in RACI["ideation"].a
    assert RACI["feasibility"].a == ("enterprise_architect",)
    assert RACI["fmea"].a == ("sre",)
    assert RACI["threat_model"].a == ("ciso",)
    assert RACI["review_board"].a == ("arbiter",)
    assert {k for raci in RACI.values() for k in (*raci.r, *raci.a, *raci.c)} <= set(ROSTER)


def test_ai_lead_is_inactive_without_ai_scope() -> None:
    plain = design(rec("r1"), rec("m1", "models", not_needed=True, alternatives=[]))
    active, notes = active_stakeholders(plain, BRIEF)
    keys = [s.key for s in active]
    assert "ai_ml_lead" not in keys and "procurement" not in keys
    assert "business_sponsor" in keys and "arbiter" in keys
    assert any(n.startswith("ai_ml_lead: not applicable, because") for n in notes)
    ai = design(rec("m1", "models", chosen="gemini-2.5-pro", model_surface="vertex_ai"))
    assert "ai_ml_lead" in [s.key for s in active_stakeholders(ai, BRIEF)[0]]
    oss = design(rec("r1", provider="oss", vendor="Redis Ltd", chosen="Redis OSS"))
    assert "procurement" in [s.key for s in active_stakeholders(oss, None)[0]]


def ciso_pack() -> StandardsPack:
    control = Control(id="PR.AA", title="Identity", summary="manage identities", applies_to=[],
                      source_url="https://www.nist.gov/csf")  # fmt: skip
    return StandardsPack(id="nist", name="NIST CSF", version="2.0", pack_build="seed",
                         scope="global", owner_role="ciso", stages=[], controls=[control],
                         sources=[])  # fmt: skip


async def test_stakeholder_review_builds_objections_and_keeps_owned_assessments(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    output = StakeholderOutput(
        objections=[RaisedObjection(record_id="r1", text="No VPC-SC perimeter")],
        assessments=[
            ControlAssessment(pack_id="nist", control_id="PR.AA", status="met", linked_ids=["r1"]),
            ControlAssessment(pack_id="other", control_id="X", status="met", linked_ids=["r1"]),
        ],
    )
    runner = ReviewRunner({"ciso": [output]})
    ctx = make_ctx(runner, library_for=lambda *_: [ciso_pack()])
    objections, assessments = await in_graph(
        store,
        lambda st: stakeholder_review(stakeholder("ciso"), st, ctx),
        human_objections=[human_objection()],
        cost=CostEstimate(list_price_monthly_usd={"expected": 120.0}, by_record={}, evidence=[]),
    )
    assert [(o.raised_by, o.record_id, o.text, o.severity) for o in objections] == [
        ("ciso", "r1", "No VPC-SC perimeter", "should")
    ]
    assert objections[0].id.startswith("ciso:")
    assert [(a.pack_id, a.control_id) for a in assessments] == [("nist", "PR.AA")]
    role, system, user = runner.calls[0]
    assert role == "ciso" and "CISO" in system
    assert "PR.AA" in user and "Cloud Run cold starts are unacceptable" in user
    assert "Cost estimate" in user


async def test_devils_advocate_argues_with_its_own_role(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner(
        {"devils_advocate": [StakeholderOutput(objections=[RaisedObjection(record_id="r1",
                                                                            text="GKE wins")])]}
    )  # fmt: skip
    ctx = make_ctx(runner)
    objections, assessments = await in_graph(
        store, lambda st: stakeholder_review(DEVILS_ADVOCATE, st, ctx)
    )
    assert [o.raised_by for o in objections] == ["devils_advocate"] and assessments == []
    assert "strongest rejected alternative" in runner.calls[0][1]


def pack_of(pack_id: str, control_id: str) -> StandardsPack:
    return StandardsPack(
        id=pack_id, name=pack_id, version="current", pack_build="seed", scope="global",
        owner_role="solution_architect", stages=[], sources=[],
        controls=[Control(id=control_id, title="t", summary="s", applies_to=[],
                          source_url="https://docs.aws.amazon.com/x")],
    )  # fmt: skip


@pytest.mark.parametrize(
    ("cloud", "pack_id", "control_id"),
    [
        ("aws", "aws-well-architected", "awaf:rel-1"),
        ("azure", "azure-well-architected", "azwaf:rel-1"),
    ],
)
async def test_solution_architect_reviews_against_the_cloud_framework(
    make_ctx: MakeCtx, store: InMemoryStore, cloud: Cloud, pack_id: str, control_id: str
) -> None:
    waf = [
        pack_of("google-well-architected", "gwaf:rel-1"),
        pack_of("aws-well-architected", "awaf:rel-1"),
        pack_of("azure-well-architected", "azwaf:rel-1"),
    ]
    output = StakeholderOutput(
        assessments=[
            ControlAssessment(pack_id=p.id, control_id=p.controls[0].id, status="met",
                              linked_ids=["r1"])
            for p in waf
        ]
    )  # fmt: skip
    runner = ReviewRunner({"solution_architect": [output]})
    ctx = make_ctx(runner, library_for=lambda *_: waf)
    _, assessments = await in_graph(
        store, lambda st: stakeholder_review(stakeholder("solution_architect"), st, ctx),
        cloud=cloud,
    )  # fmt: skip
    assert [a.pack_id for a in assessments] == [pack_id]
    assert f"{pack_id}/{control_id}" in runner.calls[0][2]
    assert all(
        other not in runner.calls[0][2]
        for other in ("google-well-architected", *(p.id for p in waf if p.id != pack_id))
    )


def test_records_json_gives_a_scoped_seat_full_detail_only_on_its_groups() -> None:
    import json

    d = design(rec("db1", layer="operational_db", why="fits OLTP"), rec("c1", why="serverless"))
    scoped = {r["id"]: r for r in json.loads(records_json(d, stakeholder("data_architect")))}
    assert scoped["db1"]["why"] == "fits OLTP"
    assert scoped["c1"] == {"id": "c1", "layer": "compute_model", "chosen": scoped["c1"]["chosen"]}
    full = {r["id"]: r for r in json.loads(records_json(d, stakeholder("ciso")))}
    assert full["c1"]["why"] == "serverless"
    assert json.loads(records_json(d)) == list(full.values())
