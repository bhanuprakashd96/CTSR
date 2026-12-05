from datetime import UTC, datetime
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from csa.graph.routing import STAGES, cloud_note, next_stage, start_stage_for
from csa.graph.state import (
    ConstraintDelta,
    DesignState,
    Reset,
    append_or_reset,
    effective_profile,
    refine_reset,
)
from csa.schemas.decision import Alternative, DecisionRecord
from csa.schemas.design import AcceptedRisk, CloudDesign, ExceptionApproval, SignOff
from csa.schemas.profile import OrgProfile

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def delta(kind: str) -> ConstraintDelta:
    return ConstraintDelta(kind=kind, changes={})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("question", None),
        ("component_challenge", None),
        ("component_override", "cloud_design"),
        ("continue_after_buy", "feasibility"),
        ("requirement_change", "framing"),
        ("start_next_project", "framing"),
    ],
)
def test_start_stage_for_plain_kinds(kind: str, expected: str | None) -> None:
    assert start_stage_for(kind) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("delta_kind", "expected"),
    [
        ("regions_residency", "framing"),
        ("compliance", "framing"),
        ("budget", "cloud_design"),
        ("banned_services", "cloud_design"),
        ("preferred_services", "cloud_design"),
        ("banned_licenses", "cloud_design"),
        ("sla_rto_rpo", "cloud_design"),
        ("team_skills", "cloud_design"),
        ("other", "cloud_design"),
    ],
)
def test_start_stage_for_constraint_change(delta_kind: str, expected: str) -> None:
    assert start_stage_for("constraint_change", delta(delta_kind)) == expected


def test_start_stage_for_rejects_unroutable_input() -> None:
    with pytest.raises(ValueError, match="ConstraintDelta"):
        start_stage_for("constraint_change")
    with pytest.raises(ValueError, match="fork"):
        start_stage_for("fork")


def test_next_stage_follows_canonical_order() -> None:
    walked = [STAGES[0]]
    while walked[-1] != "composer":
        walked.append(next_stage(walked[-1], {}))
    assert tuple(walked) == STAGES
    assert STAGES.index("planning") + 1 == STAGES.index("composer")


def test_next_stage_skips_to_composer_after_buy_or_dont_build() -> None:
    assert next_stage("ideation", {"stop_after_ideation": True}) == "composer"
    assert next_stage("ideation", {"stop_after_ideation": False}) == "feasibility"
    assert next_stage("framing", {"stop_after_ideation": True}) == "ideation"


def test_next_stage_rejects_terminal_and_unknown() -> None:
    with pytest.raises(ValueError, match="composer"):
        next_stage("composer", {})
    with pytest.raises(ValueError, match="nope"):
        next_stage("nope", {})


def test_cloud_note_cases() -> None:
    assert cloud_note(["gcp"]) is None
    assert "no cloud" in (cloud_note([]) or "").lower()
    assert cloud_note(["aws"]) is None
    both = cloud_note(["gcp", "azure"]) or ""
    assert "azure" in both.lower() and "gcp design" in both.lower()


def test_append_or_reset_appends_and_resets() -> None:
    assert append_or_reset(["a"], ["b"]) == ["a", "b"]
    assert append_or_reset(None, ["b"]) == ["b"]
    assert append_or_reset(["a", "b"], Reset(["c"])) == ["c"]
    assert append_or_reset(["a"], Reset([])) == []


async def test_append_reducers_accumulate_across_nodes() -> None:
    def note(text: str) -> Any:
        return lambda state: {"stage_notes": [text], "open_questions": [text]}

    g = StateGraph(DesignState)
    g.add_node("a", note("a"))
    g.add_node("b", note("b"))
    g.add_node("fresh", lambda state: {"stage_notes": Reset(["fresh"])})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", "fresh")
    g.add_edge("fresh", END)
    out = await g.compile().ainvoke({"stage_notes": ["start"]})
    assert out["stage_notes"] == ["fresh"]
    assert out["open_questions"] == ["a", "b"]


def test_effective_profile_applies_overrides() -> None:
    profile = OrgProfile(budget_monthly_usd=100.0, approved_regions=["us-central1"])
    state: DesignState = {"profile": profile, "profile_overrides": {"budget_monthly_usd": 500.0}}
    eff = effective_profile(state)
    assert eff.budget_monthly_usd == 500.0 and eff.approved_regions == ["us-central1"]
    assert profile.budget_monthly_usd == 100.0
    assert effective_profile({"profile": profile}) == profile


def test_effective_profile_rejects_unknown_override() -> None:
    with pytest.raises(ValueError):
        effective_profile({"profile": OrgProfile(), "profile_overrides": {"bogus": 1}})


def record(rid: str) -> DecisionRecord:
    return DecisionRecord(
        id=rid, stage="cloud_design", layer=None, question="q", chosen="c", provider="gcp",
        why="w", alternatives=[Alternative(name="x", why_rejected="r")] * 2, flips_when="f",
        how="h", who="w", evidence=[], requirement_ids=["R1"], review_status="passed",
        dissent=["someone disagreed"],
    )  # fmt: skip


def risk(rid: str, source: str, rule: str | None = None) -> AcceptedRisk:
    return AcceptedRisk(
        id=rid,
        text="t",
        owner="o",
        source=source,
        record_ids=[],
        rule=rule,  # type: ignore[arg-type]
    )


def test_refine_reset_clears_review_state_and_rebuilds_risks() -> None:
    exception = ExceptionApproval(id="e1", rule="region-eu", approver="ciso", reason="r", at=NOW)
    external_signoff = SignOff(
        stakeholder="external_human", stage="external_review", status="signed",
        objection_ids=[], at=NOW,
    )  # fmt: skip
    state: dict[str, Any] = {
        "objections": [object()],
        "rulings": [object()],
        "assessments": [object()],
        "signoffs": [external_signoff],
        "human_objections": [object()],
        "pending_rebuttals": [object()],
        "board_settled": True,
        "debate_round": 3,
        "external_round": 2,
        "budget_conflict": {"x": 1},
        "budget_decision": {"y": 2},
        "error": "boom",
        "stop_after_ideation": True,
        "clarification_round": 2,
        "stage_notes": ["n"],
        "open_questions": ["q"],
        "exceptions": [exception],
        "accepted_risks": [
            risk("kept", "compliance", "region-eu"),
            risk("stale-compliance", "compliance", "pci-dss"),
            risk("budget", "budget"),
            risk("signoff", "signoff_withheld"),
            risk("human", "human_open"),
        ],
        "design": CloudDesign(cloud="gcp", records=[record("r1"), record("r2")]),
    }
    out = refine_reset(state)  # type: ignore[arg-type]

    for key in ("objections", "rulings", "assessments", "signoffs", "human_objections",
                "pending_rebuttals"):  # fmt: skip
        assert out[key] == [], key
    assert out["board_settled"] is False
    assert (out["debate_round"], out["external_round"], out["clarification_round"]) == (0, 0, 0)
    assert out["budget_conflict"] is None and out["budget_decision"] is None
    assert out["error"] is None and out["stop_after_ideation"] is False
    assert out["stage_notes"] == Reset([]) and out["open_questions"] == Reset([])
    kept = out["accepted_risks"]
    assert isinstance(kept, Reset) and [r.id for r in kept.items] == ["kept"]
    assert all(r.review_status == "pending" and r.dissent == [] for r in out["design"].records)
    assert state["design"].records[0].review_status == "passed"
    assert "exceptions" not in out


def test_refine_reset_without_design_or_exceptions() -> None:
    out = refine_reset({"accepted_risks": [risk("c", "compliance", "r")]})
    assert out["accepted_risks"] == Reset([])
    assert "design" not in out


def test_refine_reset_resets_approach_and_feasibility_records() -> None:
    out = refine_reset(
        {"approach_record": record("a"), "feasibility_records": [record("f1"), record("f2")]}
    )
    assert out["approach_record"].review_status == "pending"
    assert [r.review_status for r in out["feasibility_records"]] == ["pending", "pending"]


def test_refine_keeps_the_design_cloud() -> None:
    assert start_stage_for("constraint_change", delta("budget")) == "cloud_design"
    assert start_stage_for("component_override") == "cloud_design"
    assert "cloud" not in refine_reset({"cloud": "aws"})  # type: ignore[arg-type]
