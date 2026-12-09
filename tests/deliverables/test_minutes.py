from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from csa.deliverables.minutes import write_minutes
from csa.graph.state import DesignState
from csa.schemas.decision import CoverageArea
from csa.schemas.design import AcceptedRisk, CloudDesign, SignOff
from csa.schemas.manifest import Objection, Ruling
from csa.schemas.profile import OrgProfile
from tests.stages.conftest import BRIEF, stage_record

RUN = "cloud_design-run"
SQL = "cloud_design-sql"


def obj(oid: str, raised_by: str, text: str, record_id: str | None = RUN, **kw: Any) -> Objection:
    return Objection(id=oid, raised_by=raised_by, record_id=record_id, text=text, evidence=[], **kw)


def state(**over: Any) -> DesignState:
    d = CloudDesign(
        cloud="gcp",
        records=[
            stage_record(
                "cloud_design", id=RUN, layer=CoverageArea.compute_model,
                review_status="arbiter_ruled", dissent=["ciso: Cloud Run lacks VPC-SC"],
            ),
            stage_record("cloud_design", id=SQL, layer=CoverageArea.operational_db,
                         review_status="passed"),
        ],
    )  # fmt: skip
    base: dict[str, Any] = {
        "design": d,
        "brief": BRIEF,
        "profile": OrgProfile(),
        "objections": [
            obj("o1", "ciso", "Cloud Run lacks VPC-SC"),
            obj("o2", "finops", "Cloud SQL HA doubles cost", SQL),
            obj("human:1", "external_human", "Cold starts are unacceptable", is_human=True),
        ],
        "rulings": [
            Ruling(objection_id="o1", outcome="overruled", reasoning="Ingress controls suffice",
                   dissent=["ciso: still prefers a perimeter"]),
            Ruling(objection_id="o2", outcome="revise", reasoning="Use a regional instance"),
        ],
        "pending_rebuttals": [
            Ruling(objection_id="human:1", outcome="upheld", reasoning="min instances fix it",
                   rebuttal="Set min instances to 1"),
        ],
        "signoffs": [
            SignOff(stakeholder="ciso", stage="threat_model", status="withheld",
                    objection_ids=["o1"], at=datetime(2026, 1, 1, tzinfo=UTC)),
            SignOff(stakeholder="sre", stage="fmea", status="signed", objection_ids=[],
                    at=datetime(2026, 1, 1, tzinfo=UTC)),
        ],
        "accepted_risks": [
            AcceptedRisk(id="risk:budget:250.00", text="Overrun accepted", owner="cfo",
                         source="budget", record_ids=[]),
            AcceptedRisk(id="risk:standards:nist:PR.1", text="nist/PR.1 gap", owner="",
                         source="standards", record_ids=[]),
        ],
        "debate_round": 2,
    }  # fmt: skip
    return {**base, **over}  # type: ignore[return-value]


def section(text: str, heading: str) -> str:
    after = text.split(f"## {heading}\n", 1)[1]
    return after.split("\n## ", 1)[0]


def test_minutes_have_every_section() -> None:
    text = write_minutes(state())
    for heading in ("Attendees", "Agenda", "Discussion", "Decisions", "Dissent", "Actions"):
        assert f"## {heading}\n" in text


def test_attendees_name_stakeholders_critics_and_the_human_seat() -> None:
    attendees = section(write_minutes(state()), "Attendees")
    assert "CISO" in attendees and "FinOps" in attendees
    assert OrgProfile().external_stakeholder_title in attendees


def test_discussion_records_every_objection_and_ruling_verbatim() -> None:
    discussion = section(write_minutes(state()), "Discussion")
    for needle in (
        "Cloud Run lacks VPC-SC", "overruled", "Ingress controls suffice",
        "Cloud SQL HA doubles cost", "revise", "Use a regional instance",
        "Cold starts are unacceptable", "Set min instances to 1",
    ):  # fmt: skip
        assert needle in discussion


def test_dissent_lists_record_and_ruling_dissent() -> None:
    dissent = section(write_minutes(state()), "Dissent")
    assert RUN in dissent
    assert "ciso: Cloud Run lacks VPC-SC" in dissent
    assert "ciso: still prefers a perimeter" in dissent


def test_decisions_list_each_record_with_its_review_status() -> None:
    decisions = section(write_minutes(state()), "Decisions")
    assert f"{RUN}" in decisions and "arbiter_ruled" in decisions
    assert f"{SQL}" in decisions and "passed" in decisions


def test_every_action_has_an_owner() -> None:
    actions = [
        line for line in section(write_minutes(state()), "Actions").splitlines() if line.strip()
    ]
    assert len(actions) >= 4
    assert all(" (owner: " in line and not line.endswith("(owner: )") for line in actions)
    joined = "\n".join(actions)
    assert "owner: cfo" in joined and "owner: ciso" in joined
    assert "nist/PR.1 gap" in joined


def test_empty_review_still_renders_and_says_so() -> None:
    clean = CloudDesign(cloud="gcp", records=[stage_record("cloud_design", id=RUN)])
    text = write_minutes({"design": clean, "brief": BRIEF, "profile": OrgProfile()})
    assert "No objections were raised." in section(text, "Discussion")
    assert "No dissent recorded." in section(text, "Dissent")
    assert "No open actions." in section(text, "Actions")


def test_state_is_not_mutated() -> None:
    s = state()
    before = {k: list(v) if isinstance(v, list) else v for k, v in s.items()}
    write_minutes(s)
    assert {k: list(v) if isinstance(v, list) else v for k, v in s.items()} == before


def test_open_human_objections_and_their_pending_rebuttals_are_minuted() -> None:
    open_one = obj("human:2", "external_human", "Egress costs are <unbounded>", is_human=True)
    text = write_minutes(state(objections=[], rulings=[], human_objections=[open_one]))

    discussion = section(text, "Discussion")
    assert "human:2" in discussion and "\\<unbounded\\>" in discussion
    assert "No objections were raised." not in discussion
    assert "Respond to human:2" in section(text, "Actions")


def test_sign_offs_keep_stage_status_and_time() -> None:
    signoffs = section(write_minutes(state()), "Sign-offs")

    assert (
        "withheld at stage threat_model on 2026-01-01 00:00 UTC (open objections: o1)" in signoffs
    )
    assert "signed at stage fmea on 2026-01-01 00:00 UTC" in signoffs
