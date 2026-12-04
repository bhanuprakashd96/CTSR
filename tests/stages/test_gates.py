from collections.abc import Callable
from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.context import RunContext
from csa.memory.store import NS
from csa.requirements.intake import IntakeAssessment
from csa.schemas.profile import OrgProfile
from csa.stages.intake import PROFILE_KEY
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import build_graph, cfg, framed, framing_calls, human, pause

MakeCtx = Callable[..., RunContext]
CONFLICT = "gdpr:art5: personal data is processed outside the EU"
SPLIT = {
    "fits_one_design": False,
    "proposed_projects": [{"name": "ingest"}, {"name": "portal"}],
    "interfaces": [{"from": "ingest", "to": "portal"}],
}
EXCEPTION = {
    "decision": "approved_exception",
    "rule": "gdpr:art5",
    "approver": "ciso",
    "reason": "covered by SCCs",
}


async def test_oversized_requirement_routes_to_decomposition_gate(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(scope_over=SPLIT)]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()

    paused = await graph.ainvoke(human("Build the whole platform"), config)

    value = pause(paused)
    assert value["type"] == "decomposition_proposal"
    assert value["projects"] == SPLIT["proposed_projects"]
    assert value["interfaces"] == SPLIT["interfaces"]

    edited = [{"name": "ingest"}]
    done = await graph.ainvoke(Command(resume={"decision": "edit", "projects": edited}), config)

    assert done["approved_decomposition"]["projects"] == edited
    assert done["approved_decomposition"]["interfaces"] == SPLIT["interfaces"]
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_decomposition_approve_keeps_proposal_and_reject_continues_as_one(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    # Thread b's first run is compared with thread a's requirements: unrelated, so no pause.
    runner = FakeAgentRunner(
        {"framing": [framed(scope_over=SPLIT)] * 2, "requirements_analyst": [IntakeAssessment()]}
    )
    graph = build_graph(make_ctx(runner), store)

    await graph.ainvoke(human("Big"), cfg("a"))
    approved = await graph.ainvoke(Command(resume={"decision": "approve"}), cfg("a"))
    await graph.ainvoke(human("Big"), cfg("b"))
    rejected = await graph.ainvoke(Command(resume={"decision": "reject"}), cfg("b"))

    assert approved["approved_decomposition"]["projects"] == SPLIT["proposed_projects"]
    assert rejected["approved_decomposition"] == {
        "decision": "reject",
        "projects": [],
        "interfaces": [],
    }
    assert rejected["stage_notes"][-1] == "reached:ideation"


async def test_compliance_block_pauses_and_exception_is_recorded(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(conflicts=[CONFLICT])]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()

    paused = await graph.ainvoke(human("Process EU data in the US"), config)

    value = pause(paused)
    assert value["type"] == "compliance_conflict" and value["origin"] == "framing"
    assert value["violations"] == [CONFLICT]

    done = await graph.ainvoke(Command(resume=EXCEPTION), config)

    (exception,) = done["exceptions"]
    assert (exception.rule, exception.approver, exception.reason) == (
        "gdpr:art5",
        "ciso",
        "covered by SCCs",
    )
    (risk,) = done["accepted_risks"]
    assert (risk.source, risk.rule, risk.owner) == ("compliance", "gdpr:art5", "ciso")
    assert done["compliance_block"] is None
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_approved_exception_is_not_blocked_again_when_framing_reruns(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(conflicts=[CONFLICT])] * 2})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Process EU data in the US"), config)
    await graph.ainvoke(Command(resume=EXCEPTION), config)

    again = await graph.ainvoke(human("Same requirement, one more detail"), config)

    assert framing_calls(runner) == 2
    assert again["stage_notes"][-1] == "reached:ideation"
    assert len(again["exceptions"]) == 1


async def test_banned_named_product_blocks_framing(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    profile = OrgProfile(banned_services=["Cloud Datastore"])
    await store.aput(NS.profile("default"), PROFILE_KEY, profile.model_dump(mode="json"))
    runner = FakeAgentRunner(
        {"framing": [framed(brief_over={"named_products": ["cloud datastore"]})]}
    )
    graph = build_graph(make_ctx(runner), store)

    paused = await graph.ainvoke(human("Use Cloud Datastore"), cfg())

    value = pause(paused)
    assert value["type"] == "compliance_conflict"
    assert value["violations"][0].startswith("banned_service:Cloud Datastore: ")


async def test_compliance_stop_ends_incomplete(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    runner = FakeAgentRunner({"framing": [framed(conflicts=[CONFLICT])]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Process EU data in the US"), config)

    done = await graph.ainvoke(Command(resume={"decision": "stop"}), config)

    assert done["error"] == "stopped at compliance gate" and done["status"] == "incomplete"
    assert done["compliance_block"] is None
    assert done["stage_notes"][-1] == "reached:composer"


async def test_compliance_change_requirement_goes_back_to_framing(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(conflicts=[CONFLICT]), framed()]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Process EU data in the US"), config)

    done = await graph.ainvoke(
        Command(
            resume={"decision": "change_requirement", "requirement": "Process EU data in the EU"}
        ),
        config,
    )

    assert framing_calls(runner) == 2
    assert done["requirement"] == "Process EU data in the EU"
    assert "Process EU data in the EU" in runner.calls[1][2]
    assert done["compliance_block"] is None
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_design_origin_exception_continues_at_cost_review(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({})), store, entry="compliance_gate")
    config = cfg()
    block = {"origin": "design", "violations": ["gdpr:art5: region us-central1 is not approved"]}

    paused = await graph.ainvoke({"compliance_block": block}, config)
    assert pause(paused)["origin"] == "design"
    done = await graph.ainvoke(Command(resume=EXCEPTION), config)

    assert done["stage_notes"] == ["reached:cost_review"]
    assert done["exceptions"][0].rule == "gdpr:art5"


async def test_exception_can_cover_several_rules(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({})), store, entry="compliance_gate")
    config = cfg()
    block = {"origin": "design", "violations": ["a:1: x", "b:2: y"]}
    await graph.ainvoke({"compliance_block": block}, config)

    resume = {**EXCEPTION, "rule": None, "rules": ["a:1", "b:2"]}
    done = await graph.ainvoke(Command(resume=resume), config)

    assert [e.rule for e in done["exceptions"]] == ["a:1", "b:2"]
    assert [r.rule for r in done["accepted_risks"]] == ["a:1", "b:2"]


async def test_invalid_resume_payload_reinterrupts_with_error(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(scope_over=SPLIT)]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Big"), config)

    bad = await graph.ainvoke(Command(resume={"decision": "maybe"}), config)

    value = pause(bad)
    assert value["type"] == "decomposition_proposal"
    assert "decision" in value["error"]

    edit_without_projects = await graph.ainvoke(Command(resume={"decision": "edit"}), config)
    assert "projects" in pause(edit_without_projects)["error"]

    done = await graph.ainvoke(Command(resume={"decision": "approve"}), config)
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_invalid_missing_facts_and_compliance_payloads_reinterrupt(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner(
        {"framing": [framed(brief_over={"missing_critical": ["Budget?"]}, conflicts=[CONFLICT])]}
    )
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Build it"), config)

    blank = await graph.ainvoke(Command(resume="   "), config)
    assert pause(blank)["type"] == "missing_facts" and pause(blank)["error"]
    assert framing_calls(runner) == 1


async def test_compliance_gate_rejects_incomplete_decisions(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({})), store, entry="compliance_gate")
    config = cfg()
    await graph.ainvoke({"compliance_block": {"origin": "design", "violations": []}}, config)

    bad: Any = {"decision": "approved_exception", "approver": "ciso", "reason": "r"}
    result = await graph.ainvoke(Command(resume=bad), config)

    assert "rule" in pause(result)["error"]
    result = await graph.ainvoke(Command(resume={"decision": "change_requirement"}), config)
    assert "requirement" in pause(result)["error"]


async def test_review_gate_pauses_only_when_stage_listed(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner(
        {"framing": [framed()] * 2, "requirements_analyst": [IntakeAssessment()]}
    )
    graph = build_graph(make_ctx(runner), store, gate_stages=("framing",))

    passed = await graph.ainvoke(human("Build it"), cfg("a"))
    assert passed["stage_notes"][-1] == "reached:ideation"

    paused = await graph.ainvoke(human("Build it", review_gates=["framing"]), cfg("b"))
    assert pause(paused) == {"type": "review_gate", "stage": "framing"}

    bad = await graph.ainvoke(Command(resume={"decision": "stop"}), cfg("b"))
    assert pause(bad)["error"]
    done = await graph.ainvoke(Command(resume={"decision": "continue"}), cfg("b"))
    assert done["stage_notes"][-1] == "reached:ideation"
