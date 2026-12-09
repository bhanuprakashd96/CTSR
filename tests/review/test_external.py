from __future__ import annotations

from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.deliverables.minutes import write_minutes
from csa.review.board import Rebuttal, RebuttalOutput, objection_areas
from csa.review.external import final_blockers
from csa.schemas.decision import CoverageArea
from csa.schemas.design import SignOff
from csa.schemas.diagram import DiagramNode, DiagramView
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

OBJECT = {"decision": "object", "items": [{"record_id": "r1", "text": "Cold starts hurt us"}]}


def rebut(text: str, revised: str = "") -> RebuttalOutput:
    return RebuttalOutput(
        rebuttals=[Rebuttal(objection_id="human:1", rebuttal=text, reasoning="r", revised=revised)]
    )


class Flow:
    def __init__(self, make_ctx: MakeCtx, store: InMemoryStore, runner: ReviewRunner) -> None:
        self.runner = runner
        self.trail = Trail()
        self.graph = review_graph(make_ctx(runner), store, self.trail)

    async def start(self, **state: Any) -> dict[str, Any]:
        return dict(await self.graph.ainvoke(base_state(**state), cfg()))

    async def resume(self, value: Any) -> dict[str, Any]:
        return dict(await self.graph.ainvoke(Command(resume=value), cfg()))

    async def values(self) -> dict[str, Any]:
        return dict((await self.graph.aget_state(cfg())).values)


async def test_human_sees_rebuttal_before_any_rerun(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner({"arbiter": [rebut("min-instances=1 removes cold starts")]})
    flow = Flow(make_ctx, store, runner)
    first = pause(await flow.start())
    assert first["type"] == "external_stakeholder_review"
    assert first["open"] == [] and first["rebuttals"] == []
    assert first["title"] == "Client stakeholder" and "r1" in first["summary"]
    board_calls = len(runner.calls)
    shown = pause(await flow.resume(OBJECT))
    assert shown["open"][0]["text"] == "Cold starts hurt us"
    assert shown["rebuttals"][0]["rebuttal"] == "min-instances=1 removes cold starts"
    assert flow.trail.reached == []
    assert runner.roles()[board_calls:] == [
        "arbiter"
    ]  # only the rebuttal; the board did not re-run
    [objection] = (await flow.values())["human_objections"]
    assert objection.is_human and objection.raised_by == "external_human"


async def test_accept_rebuttal_closes_objection(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start()
    await flow.resume(OBJECT)
    await flow.resume({"decision": "accept_rebuttal", "ids": ["human:1"]})
    values = await flow.values()
    assert flow.trail.reached == ["planning"]
    assert values["human_objections"] == [] and values["pending_rebuttals"] == []


async def test_reject_rebuttal_reruns_design_then_board_then_returns_to_human(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner(
        {"arbiter": [rebut("first"), rebut("second", revised="r1 now keeps one warm instance")]}
    )
    flow = Flow(make_ctx, store, runner)
    await flow.start()
    await flow.resume(OBJECT)
    calls_before = len(runner.calls)
    again = pause(await flow.resume({"decision": "reject_rebuttal", "ids": ["human:1"]}))
    assert flow.trail.reached == ["cloud_design"]
    assert "business_sponsor" in runner.roles()[calls_before:]  # the board ran again
    assert again["open"][0]["id"] == "human:1"
    rebuttal = again["rebuttals"][0]["rebuttal"]
    assert rebuttal.startswith("second") and "r1 now keeps one warm instance" in rebuttal
    arbiter_prompt = [u for role, _, u in runner.calls if role == "arbiter"][-1]
    assert "what was revised" in arbiter_prompt
    values = await flow.values()
    assert values["external_round"] == 1 and values["board_settled"]
    assert values["debate_round"] == 0


async def test_reject_rebuttal_resets_debate_round_and_board_settled(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    seen: list[tuple[int, bool, list[str]]] = []
    runner = ReviewRunner()
    trail = Trail()

    def redesign(state: Any) -> dict[str, Any]:
        seen.append((state["debate_round"], state["board_settled"], state["rerun_areas"]))
        return {}

    graph = review_graph(make_ctx(runner), store, trail, redesign=redesign)
    await graph.ainvoke(base_state(debate_round=2), cfg())
    await graph.ainvoke(Command(resume=OBJECT), cfg())
    await graph.ainvoke(Command(resume={"decision": "reject_rebuttal", "ids": ["human:1"]}), cfg())
    assert seen == [(0, False, ["compute_model"])]


async def test_rejection_loop_ends_at_max_external_rounds_with_human_open(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start()
    await flow.resume(OBJECT)
    for _ in range(3):
        pause(await flow.resume({"decision": "reject_rebuttal", "ids": ["human:1"]}))
    await flow.resume({"decision": "reject_rebuttal", "ids": ["human:1"]})
    values = await flow.values()
    assert flow.trail.reached == ["cloud_design"] * 3 + ["planning"]
    assert values["external_round"] == 3
    assert values["design"].record("r1").review_status == "human_open"
    [risk] = [r for r in values["accepted_risks"] if r.source == "human_open"]
    assert '"Cold starts hurt us"' in risk.text and risk.owner == "Client stakeholder"
    assert all(s.stakeholder != "external_human" for s in values["signoffs"])
    blockers = final_blockers(values)
    assert any("not signed" in b for b in blockers)
    assert any("Cold starts hurt us" in b for b in blockers)


async def test_approve_closes_all_and_appends_human_signoff(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start()
    await flow.resume(OBJECT)
    agent_signoffs = (await flow.values())["signoffs"]
    assert agent_signoffs
    calls = len(flow.runner.calls)
    await flow.resume({"decision": "approve"})
    values = await flow.values()
    assert len(flow.runner.calls) == calls  # the external review node never calls a model
    assert values["human_objections"] == [] and values["pending_rebuttals"] == []
    assert values["signoffs"][: len(agent_signoffs)] == agent_signoffs
    last = values["signoffs"][-1]
    assert (last.stakeholder, last.stage, last.status) == ("external_human", "final", "signed")
    assert flow.trail.reached == ["planning"]
    assert final_blockers(values) == []


async def test_dismiss_removes_objections_and_continues_when_none_remain(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    two = [human_objection("human:1"), human_objection("human:2", text="EU only")]
    flow = Flow(make_ctx, store, ReviewRunner())
    first = pause(await flow.start(human_objections=two))
    assert [o["id"] for o in first["open"]] == ["human:1", "human:2"]
    assert len(first["rebuttals"]) == 2
    left = pause(await flow.resume({"decision": "dismiss", "ids": ["human:1"]}))
    assert [o["id"] for o in left["open"]] == ["human:2"]
    await flow.resume({"decision": "dismiss", "ids": ["human:2"]})
    assert flow.trail.reached == ["planning"]
    assert (await flow.values())["human_objections"] == []


async def test_imported_concern_reaches_board_and_human_and_survives_reruns_until_dismissed(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    imported = human_objection("human:1", raised_by="imported:minutes.md", text="EU data only")
    runner = ReviewRunner()
    flow = Flow(make_ctx, store, runner)
    shown = pause(await flow.start(human_objections=[imported]))
    assert shown["open"][0]["raised_by"] == "imported:minutes.md"
    assert any("EU data only" in u for role, _, u in runner.calls if role == "ciso")
    again = pause(await flow.resume({"decision": "reject_rebuttal", "ids": ["human:1"]}))
    assert again["open"][0]["text"] == "EU data only"
    await flow.resume({"decision": "dismiss", "ids": ["human:1"]})
    assert (await flow.values())["human_objections"] == []


async def test_external_review_off_with_nothing_open_goes_straight_to_planning(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    assert "__interrupt__" not in await flow.start(external_review=False)
    assert flow.trail.reached == ["planning"]
    assert (await flow.values())["accepted_risks"] == []


async def test_external_review_off_goes_to_planning_and_marks_open_objections(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    result = await flow.start(external_review=False, human_objections=[human_objection()])
    assert "__interrupt__" not in result
    values = await flow.values()
    assert flow.trail.reached == ["planning"]
    assert [r.source for r in values["accepted_risks"] if r.source == "human_open"] == [
        "human_open"
    ]


async def test_invalid_or_unknown_resume_reinterrupts_with_error(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start()
    bad = pause(await flow.resume({"decision": "object", "items": []}))
    assert "error" in bad
    for bad_payload in (
        {"decision": "object", "items": [{"record_id": "r1", "text": " "}]},
        {"decision": "object", "items": [{"text": "no subject"}]},
        {"decision": "dismiss"},
    ):
        assert "error" in pause(await flow.resume(bad_payload))
    unknown = pause(await flow.resume({"decision": "dismiss", "ids": ["human:404"]}))
    assert "human:404" in unknown["error"]
    await flow.resume({"decision": "approve"})
    assert flow.trail.reached == ["planning"]


def test_objection_areas_map_records_targets_and_fall_back_to_all() -> None:
    db = DiagramNode(id="db", label="db", record_ids=["r2"])
    views = [DiagramView(id="ov", title="ov", kind="overview", nodes=[db], edges=[])]
    d = design(rec("r1"), rec("r2", "operational_db"), views=views)
    state = base_state(design=d)
    assert objection_areas([human_objection(record_id="r1")], state) == ["compute_model"]
    node = human_objection(record_id=None, target="db")
    assert objection_areas([node], state) == ["operational_db"]
    cost = human_objection(record_id=None, target="cost")
    assert objection_areas([cost], state) == [a.value for a in CoverageArea]
    assert objection_areas([cost], state, rerun_all=False) == []
    assert objection_areas([cost, node], state, rerun_all=False) == ["operational_db"]


def test_final_blockers_need_signed_human_and_no_open_risks() -> None:
    signed = SignOff(stakeholder="external_human", stage="final", status="signed",
                     objection_ids=[], at=NOW)  # fmt: skip
    assert final_blockers(base_state(signoffs=[signed])) == []
    assert final_blockers(base_state()) == ["the external stakeholder has not signed the design"]


async def test_minutes_keep_human_objection_and_rebuttal_after_each_closing_decision(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    for closing in ({"decision": "accept_rebuttal", "ids": ["human:1"]},
                    {"decision": "dismiss", "ids": ["human:1"]},
                    {"decision": "approve"}):  # fmt: skip
        runner = ReviewRunner({"arbiter": [rebut("min-instances=1 removes cold starts")]})
        flow = Flow(make_ctx, InMemoryStore(), runner)
        await flow.start()
        await flow.resume(OBJECT)
        await flow.resume(closing)
        values = await flow.values()
        assert values["human_objections"] == [] and values["pending_rebuttals"] == []
        minutes = write_minutes(values)
        assert '"Cold starts hurt us"' in minutes, closing
        assert "Rebuttal: min-instances=1 removes cold starts" in minutes, closing
        assert "human:1" not in minutes.split("## Actions")[1], closing


async def test_minutes_keep_a_dismissed_objection_through_a_later_board_rerun(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    two = [human_objection("human:1", text="EU only"), human_objection("human:2")]
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start(human_objections=two)
    await flow.resume({"decision": "dismiss", "ids": ["human:1"]})
    await flow.resume({"decision": "reject_rebuttal", "ids": ["human:2"]})
    await flow.resume({"decision": "dismiss", "ids": ["human:2"]})
    minutes = write_minutes(await flow.values())
    assert '"EU only"' in minutes and "Cloud Run cold starts are unacceptable" in minutes
    actions = minutes.split("## Actions")[1]
    assert "human:1" not in actions and "human:2" not in actions


async def test_new_objection_never_reuses_a_closed_objection_id(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    two = [human_objection("human:1"), human_objection("human:2", text="EU only")]
    flow = Flow(make_ctx, store, ReviewRunner())
    await flow.start(human_objections=two)
    await flow.resume({"decision": "dismiss", "ids": ["human:2"]})
    shown = pause(await flow.resume(OBJECT))
    assert [o["id"] for o in shown["open"]] == ["human:1", "human:3"]
