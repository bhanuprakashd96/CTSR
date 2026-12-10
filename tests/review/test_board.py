from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.graph.state import DesignState
from csa.review.board import (
    ArbiterOutput,
    IndependentFinding,
    IndependentReviewOutput,
    arbiter_rebut,
    arbiter_rule,
    signoffs_for,
)
from csa.review.critics import make_objection
from csa.review.external import final_blockers
from csa.review.stakeholders import RaisedObjection, StakeholderOutput
from csa.schemas.design import AcceptedRisk, ExceptionApproval
from csa.schemas.manifest import Objection, Ruling
from tests.review.conftest import (
    NOW,
    MakeCtx,
    ReviewRunner,
    Trail,
    base_state,
    cfg,
    design,
    human_objection,
    pause,
    rec,
    review_graph,
)

BANNED = make_objection(
    "profile_critic",
    "banned_service:Cloud SQL: Cloud SQL is banned by the organisation profile",
    record_id="r1",
    severity="must",
)
WEAK = make_objection("failure_mode_critic", "db: component has no failure mode", target="db")
BUDGET = AcceptedRisk(id="risk:budget", text="over", owner="cfo", source="budget", record_ids=[])
COMPLIANCE = AcceptedRisk(id="risk:compliance:x", text="ok", owner="cto", source="compliance",
                          record_ids=[], rule="x")  # fmt: skip


def critic(*objections: Objection, calls: list[DesignState] | None = None) -> Any:
    async def fixed_critic(state: DesignState, ctx: Any) -> list[Objection]:
        if calls is not None:
            calls.append(state)
        return list(objections)

    return fixed_critic


def rule(*pairs: tuple[Objection, str]) -> ArbiterOutput:
    return ArbiterOutput(
        rulings=[Ruling(objection_id=o.id, outcome=out, reasoning="r") for o, out in pairs]
    )  # type: ignore[arg-type]


async def settle(ctx: Any, store: InMemoryStore, **state: Any) -> tuple[dict[str, Any], Trail]:
    trail = Trail()
    graph = review_graph(ctx, store, trail)
    await graph.ainvoke(base_state(**state), cfg())
    return dict((await graph.aget_state(cfg())).values), trail


async def test_banned_service_cannot_be_overruled_and_blocks_final(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner({"arbiter": [rule((BANNED, "overruled"))]})
    ctx = make_ctx(runner, critics=[critic(BANNED)])
    values, trail = await settle(ctx, store, debate_round=3)
    assert [r.outcome for r in values["rulings"]] == ["revise"]
    assert trail.reached == []  # at the round limit: no re-run
    [must] = [r for r in values["accepted_risks"] if r.source == "unresolved_must"]
    assert must.blocking and must.rule == "banned_service:Cloud SQL"
    assert BANNED.text in must.text and must.record_ids == ["r1"]
    record = values["design"].record("r1")
    assert record.review_status == "arbiter_ruled"
    assert record.dissent == [f"profile_critic: {BANNED.text}"]
    assert any("banned_service:Cloud SQL" in b for b in final_blockers(values))
    exc = ExceptionApproval(id="e", rule="banned_service:Cloud SQL", approver="CTO", reason="ok",
                            at=NOW)  # fmt: skip
    covered = {**values, "exceptions": [exc]}
    assert not any("banned_service" in b for b in final_blockers(covered))


async def test_arbiter_rule_fills_missing_rulings_and_never_overrules_human(
    make_ctx: MakeCtx,
) -> None:
    human = human_objection()
    runner = ReviewRunner({"arbiter": [rule((human, "overruled"), (WEAK, "overruled"))]})
    rulings = await arbiter_rule([human, WEAK, BANNED], base_state(), make_ctx(runner))
    assert [(r.objection_id, r.outcome) for r in rulings] == [
        (human.id, "upheld"), (WEAK.id, "overruled"), (BANNED.id, "revise"),
    ]  # fmt: skip
    assert "cannot be overruled" in runner.calls[0][1] + runner.calls[0][2]
    assert await arbiter_rule([], base_state(), make_ctx(runner)) == []
    assert await arbiter_rebut([], base_state(), make_ctx(runner)) == []
    assert len(runner.calls) == 1


async def test_debate_round_increments_and_board_ends_at_limit_keeping_dissent(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    revise = rec("r1")
    objection = make_objection("devils_advocate", "GKE Autopilot is the stronger pick",
                               record_id="r1")  # fmt: skip
    runner = ReviewRunner({"arbiter": [rule((objection, "revise"))] * 4})
    ctx = make_ctx(runner, critics=[critic(objection)])
    seen: list[tuple[int, Any]] = []
    trail = Trail()

    def redesign(state: DesignState) -> dict[str, Any]:
        seen.append((state["debate_round"], state["rerun_areas"]))
        return {"design": design(revise)}

    graph = review_graph(ctx, store, trail, redesign=redesign)
    await graph.ainvoke(base_state(), cfg())
    values = (await graph.aget_state(cfg())).values
    assert seen == [(1, ["compute_model"]), (2, ["compute_model"]), (3, ["compute_model"])]
    assert runner.roles().count("arbiter") == 4
    assert values["debate_round"] == 3 and values["board_settled"]
    assert values["design"].record("r1").review_status == "arbiter_ruled"
    assert values["design"].record("r1").dissent == [f"devils_advocate: {objection.text}"]


async def test_withheld_signoff_becomes_risk_quoting_the_objection(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    sre = StakeholderOutput(objections=[RaisedObjection(record_id="r1", text="No SLO on r1")])
    ctx = make_ctx(ReviewRunner({"sre": [sre]}))
    values, _ = await settle(ctx, store)
    status = {(s.stakeholder, s.stage): s.status for s in values["signoffs"]}
    assert status[("sre", "fmea")] == "withheld"
    assert status[("business_sponsor", "framing")] == "signed"
    assert status[("enterprise_architect", "feasibility")] == "signed"
    [risk] = [r for r in values["accepted_risks"] if r.source == "signoff_withheld"]
    assert '"No SLO on r1"' in risk.text and risk.owner == "sre" and risk.record_ids == ["r1"]
    assert values["design"].record("r1").review_status == "arbiter_ruled"


async def test_two_settlements_keep_one_copy_of_review_risks_and_other_risks(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    sre = StakeholderOutput(objections=[RaisedObjection(record_id="r1", text="No SLO on r1")])
    ctx = make_ctx(ReviewRunner({"sre": [sre] * 8}), critics=[critic(BANNED)])
    trail = Trail()
    graph = review_graph(ctx, store, trail)
    start = base_state(accepted_risks=[BUDGET, COMPLIANCE], debate_round=3)
    assert pause(await graph.ainvoke(start, cfg()))["type"] == "external_stakeholder_review"
    await graph.ainvoke(
        Command(resume={"decision": "object", "items": [{"record_id": "r1", "text": "too slow"}]}),
        cfg(),
    )
    after = await graph.ainvoke(
        Command(resume={"decision": "reject_rebuttal", "ids": ["human:1"]}),
        cfg(),
    )
    # one human-driven re-run, then the board's fresh debate re-runs the must objection 3 times
    assert trail.reached == ["cloud_design"] * 4
    assert pause(after)["open"][0]["id"] == "human:1"
    risks = (await graph.aget_state(cfg())).values["accepted_risks"]
    ids = [r.id for r in risks]
    assert len(ids) == len(set(ids))
    assert {r.source for r in risks} == {"budget", "compliance", "signoff_withheld",
                                         "unresolved_must"}  # fmt: skip
    assert sum(r.source == "unresolved_must" for r in risks) == 1


async def test_every_critic_in_ctx_is_invoked_and_inapplicable_ones_return_nothing(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    seen_a: list[DesignState] = []
    seen_b: list[DesignState] = []
    ctx = make_ctx(critics=[critic(calls=seen_a), critic(WEAK, calls=seen_b)])
    values, _ = await settle(ctx, store)
    assert len(seen_a) == len(seen_b) == 1
    assert "assessments" in seen_a[0]
    assert [o.id for o in values["objections"]] == [WEAK.id]


async def test_board_includes_open_human_objections_without_ruling_them(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    imported = human_objection(
        "human:7", raised_by="imported:minutes.md", text="Data must stay in EU"
    )
    runner = ReviewRunner()
    values, _ = await settle(make_ctx(runner), store, human_objections=[imported])
    assert [o.id for o in values["objections"]] == ["human:7"]
    assert values["rulings"] == []
    stakeholder_prompts = [u for role, _, u in runner.calls if role == "business_sponsor"]
    assert "Data must stay in EU" in stakeholder_prompts[0]
    assert "arbiter" in runner.roles()  # the rebuttal, from external_rebut


def test_signoffs_follow_raci_and_overruled_objections_do_not_withhold() -> None:
    sre = make_objection("sre", "No SLO", record_id="r1")
    fm = make_objection("failure_mode_critic", "F1: failure mode needs detection", target="F1")
    state: DesignState = base_state(objections=[sre, fm])  # type: ignore[assignment]
    open_ = signoffs_for(
        state,
        [
            Ruling(objection_id=sre.id, outcome="upheld", reasoning="r"),
            Ruling(objection_id=fm.id, outcome="overruled", reasoning="r"),
        ],
    )
    by = {(s.stakeholder, s.stage): s for s in open_}
    assert by[("sre", "fmea")].status == "withheld"
    assert by[("sre", "fmea")].objection_ids == [sre.id]
    assert by[("ciso", "threat_model")].status == "signed"
    assert by[("business_sponsor", "framing")].status == "signed"
    assert all(s.stakeholder != "external_human" for s in open_)
    both_overruled = [
        Ruling(objection_id=o.id, outcome="overruled", reasoning="r") for o in (sre, fm)
    ]
    assert {s.status for s in signoffs_for(state, both_overruled)} == {"signed"}


def test_final_blockers_need_the_human_signoff_even_when_external_review_is_off() -> None:
    unsigned = "the external stakeholder has not signed the design"
    assert final_blockers({"external_review": True}) == [unsigned]
    assert final_blockers({"external_review": False}) == [unsigned]
    open_ = AcceptedRisk(id="risk:h", text="use AlloyDB", owner="client", source="human_open",
                         record_ids=[])  # fmt: skip
    off: Any = {"external_review": False, "accepted_risks": [open_]}
    assert final_blockers(off) == [unsigned, "open human objection: use AlloyDB"]


async def test_independent_reviewer_runs_when_model_override_configured(
    make_ctx: MakeCtx, store: InMemoryStore, s: Any
) -> None:
    from dataclasses import replace

    finding = IndependentFinding(
        record_id="r1",
        text="ADR claims $3k budget fit despite $23k projection",
        blocking=True,
    )
    runner = ReviewRunner(
        {"independent_reviewer": [IndependentReviewOutput(findings=[finding])]}
    )
    models = s.models.model_copy(
        update={"overrides": {"independent_reviewer": "anthropic:claude-sonnet"}}
    )
    custom = s.model_copy(update={"models": models})
    ctx = replace(make_ctx(runner), settings=custom)
    values, _ = await settle(ctx, store, debate_round=3)
    assert "independent_reviewer" in runner.roles()
    assert any(
        o.raised_by == "independent_reviewer" and o.severity == "must"
        for o in values["objections"]
    )
    assert any("independent_reviewer" in b for b in final_blockers(values))


async def test_the_board_runs_the_fact_checker_and_its_findings_withhold_the_ea_signoff(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    from csa.review.fact_check import ClaimVerdict, FactCheckOutput
    from tests.grounding.conftest import evidence

    quoted = evidence("https://cloud.google.com/run/quotas", "quota", claim="max 1000",
                      quote="Maximum 1,000")  # fmt: skip
    wrong = FactCheckOutput(verdicts=[ClaimVerdict(id="r1#0", verdict="contradicted", reason="")])
    runner = ReviewRunner({"fact_checker": [wrong]})
    ctx = make_ctx(runner, critics=[])
    values, _ = await settle(
        ctx, store, debate_round=3, design=design(rec("r1", evidence=[quoted]))
    )
    [found] = [o for o in values["objections"] if o.raised_by == "fact_checker"]
    assert found.severity == "must" and "contradicted" in found.text
    withheld = [s for s in values["signoffs"] if s.stakeholder == "enterprise_architect"]
    assert withheld and all(found.id in s.objection_ids for s in withheld)


async def test_synthesis_board_rules_seats_and_claims_in_one_call(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    from dataclasses import replace

    from csa.review.board import BoardOutput, RuledObjection, SeatReview
    from csa.review.fact_check import ClaimVerdict
    from csa.standards.conformance import ControlAssessment
    from tests.grounding.conftest import evidence

    quoted = evidence("https://cloud.google.com/run/quotas", "quota", claim="max 1000",
                      quote="Maximum 1,000")  # fmt: skip
    seat = RuledObjection(text="GKE Autopilot is the stronger pick", record_id="r1",
                          ruling="overruled", reasoning="cost")  # fmt: skip
    out = BoardOutput(
        seats=[
            SeatReview(seat="devils_advocate", objections=[seat], assessments=[
                ControlAssessment(pack_id="not-owned", control_id="C1", status="met")]),
            SeatReview(seat="no_such_seat", objections=[seat]),
        ],
        verdicts=[ClaimVerdict(id="r1#0", verdict="contradicted", reason="")],
    )  # fmt: skip
    runner = ReviewRunner({"arbiter": [out]})
    base = make_ctx(runner, critics=[])
    synth = base.settings.design.model_copy(update={"pipeline": "synthesis"})
    ctx = replace(base, settings=base.settings.model_copy(update={"design": synth}))
    values, _ = await settle(
        ctx, store, debate_round=3, design=design(rec("r1", evidence=[quoted]))
    )
    assert runner.roles() == ["arbiter"]
    by = {o.raised_by: o for o in values["objections"]}
    assert set(by) == {"devils_advocate", "fact_checker"}
    assert by["fact_checker"].severity == "must"
    outcomes = {r.objection_id: r.outcome for r in values["rulings"]}
    assert outcomes == {by["devils_advocate"].id: "overruled", by["fact_checker"].id: "revise"}
    assert values["assessments"] == []
