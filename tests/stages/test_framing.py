from collections.abc import Callable
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.context import RunContext
from csa.graph.routing import cloud_note
from csa.memory.store import NS
from csa.requirements.registry import RequirementRegistry
from csa.schemas.profile import OrgProfile
from csa.stages.intake import PROFILE_KEY
from csa.standards.model import StandardsPack
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import (
    build_graph,
    cfg,
    framed,
    framing_calls,
    human,
    pause,
)
from tests.standards.conftest import control, pack

MakeCtx = Callable[..., RunContext]
MISSING = {"missing_critical": ["Is personal data involved?"]}


async def test_missing_facts_pause_does_not_rerun_framing_until_answered(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over=MISSING), framed()]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()

    paused = await graph.ainvoke(human("Build a video generator"), config)

    assert pause(paused) == {
        "type": "missing_facts",
        "questions": ["Is personal data involved?"],
    }
    assert framing_calls(runner) == 1

    done = await graph.ainvoke(Command(resume="No personal data"), config)

    assert framing_calls(runner) == 2
    assert "No personal data" in done["requirement"]
    assert done["requirement"].startswith("Build a video generator")
    assert done["clarification_round"] == 1
    assert done["stage_notes"][-1] == "reached:ideation"


async def test_aws_named_note_emitted_at_framing(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over={"named_clouds": ["aws", "gcp"]})]})
    graph = build_graph(make_ctx(runner), store)

    result = await graph.ainvoke(human("Build it on AWS"), cfg())

    assert cloud_note(["aws", "gcp"]) in result["stage_notes"]


async def test_framing_picks_the_named_cloud(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over={"named_clouds": ["aws"]})]})
    graph = build_graph(make_ctx(runner), store)

    result = await graph.ainvoke(human("Build it on AWS"), cfg())

    assert result["cloud"] == "aws"
    assert cloud_note(["aws"]) is None


async def test_cloud_note_not_duplicated_when_framing_reruns(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    named = {"named_clouds": ["aws", "gcp"]}
    runner = FakeAgentRunner(
        {"framing": [framed(brief_over={**named, **MISSING}), framed(brief_over=named)]}
    )
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Build it on AWS"), config)

    result = await graph.ainvoke(Command(resume="no"), config)

    assert result["stage_notes"].count(cloud_note(["aws", "gcp"])) == 1


async def test_named_product_captured_in_brief(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    runner = FakeAgentRunner(
        {"framing": [framed(brief_over={"named_products": ["omni-flash-1.2"]})]}
    )
    graph = build_graph(make_ctx(runner), store)

    result = await graph.ainvoke(human("Generate video using omni-flash-1.2"), cfg())

    _, system, user, _, tools = runner.calls[0]
    assert "using omni-flash-1.2" in user
    assert "named_products" in system and "official page" in system
    assert tools == ["load_skill"]
    assert result["brief"].named_products == ["omni-flash-1.2"]


async def test_framing_prompt_carries_skill_and_profile(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    profile = OrgProfile(approved_regions=["europe-west4"])
    await store.aput(NS.profile("default"), PROFILE_KEY, profile.model_dump(mode="json"))
    runner = FakeAgentRunner({"framing": [framed()]})
    graph = build_graph(make_ctx(runner), store)

    await graph.ainvoke(human("Build it"), cfg())

    _, system, user, _, _ = runner.calls[0]
    assert "requirement-elicitation" in system
    assert "europe-west4" in user


async def test_past_design_summaries_in_framing_prompt(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    await store.aput(
        NS.design_summaries("default"),
        "p0:1",
        {"project_id": "p0", "summary": "Earlier video pipeline on Cloud Run with Pub/Sub"},
    )
    runner = FakeAgentRunner({"framing": [framed()]})
    graph = build_graph(make_ctx(runner), store)

    await graph.ainvoke(human("Build a video pipeline"), cfg())

    user = runner.calls[0][2]
    assert "Earlier video pipeline on Cloud Run with Pub/Sub" in user
    assert "never a template" in user


async def test_clarification_capped_then_gaps_become_assumptions(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over=MISSING)] * 2})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    result = await graph.ainvoke(human("Build it"), config)
    assert pause(result)["type"] == "missing_facts"

    result = await graph.ainvoke(Command(resume="still not sure"), config)

    assert framing_calls(runner) == 2  # smart mode allows one clarification round
    assert result["clarification_round"] == 1
    assert result["brief"].missing_critical == []
    assert critical_texts(result) == ["Is personal data involved?"]
    assert result["stage_notes"][-1] == "reached:ideation"


def critical_texts(result: dict[str, object]) -> list[str]:
    brief = result["brief"]
    return [a.text for a in brief.assumptions if a.critical]  # type: ignore[attr-defined]


async def test_requirements_registered_once_after_gates_even_when_framing_reruns(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over=MISSING), framed()]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()

    await graph.ainvoke(human("Build it"), config)
    assert await RequirementRegistry("default").list(store) == []

    done = await graph.ainvoke(Command(resume="none"), config)
    registered = await RequirementRegistry("default").list(store)
    assert [r.text for r in registered] == [
        "Generate a video from a prompt",
        "latency: p95 under 60s",
    ]
    assert [r.kind for r in registered] == ["functional", "non_functional"]
    assert registered[0].project_id == done["project_id"]
    assert done["requirements"] == registered

    replay = build_graph(make_ctx(FakeAgentRunner({"framing": [framed()]})), store)
    await replay.ainvoke(human("Build it", project_id=done["project_id"], run_seq=0), config)
    assert len(await RequirementRegistry("default").list(store)) == 2


async def test_requirements_registered_on_a_new_turn_get_new_ids_only_for_new_text(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner(
        {"framing": [framed(), framed(brief_over={"functional": ["Add captions"]})]}
    )
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Build it"), config)
    await graph.ainvoke(human("Add captions"), config)

    registered = await RequirementRegistry("default").list(store)

    assert [r.id for r in registered] == ["REQ-001", "REQ-002", "REQ-003"]


@pytest.mark.parametrize(
    ("state", "expected"),
    [({}, ["twelve-factor"]), ({"cloud": "aws"}, ["aws-well-architected", "twelve-factor"])],
)
async def test_framing_gets_only_cloud_agnostic_packs_until_the_cloud_is_set(
    make_ctx: MakeCtx,
    store: InMemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any],
    expected: list[str],
) -> None:
    seen: list[list[str]] = []

    def spy(library: list[StandardsPack], **_: Any) -> str:
        seen.append([p.id for p in library])
        return ""

    monkeypatch.setattr("csa.stages.framing.guardrails_for", spy)
    library = [
        pack(i, [control(f"{i}:1")], owner_role="solution_architect")
        for i in ("google-well-architected", "aws-well-architected", "twelve-factor")
    ]
    runner = FakeAgentRunner({"framing": [framed()]})
    graph = build_graph(make_ctx(runner, library_for=lambda *_: library), store)

    await graph.ainvoke(human("Build it", **state), cfg())

    assert seen == [expected]


async def test_requirement_specs_populate_priority_acceptance_and_verification(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    from csa.schemas.brief import RequirementSpec

    specs = [
        RequirementSpec(
            text="Generate a video from a prompt",
            kind="functional",
            priority="must",
            acceptance_criteria="Returns 15s 1080p MP4 with brand report",
            verification_method="e2e",
        )
    ]
    runner = FakeAgentRunner({"framing": [framed(brief_over={"requirement_specs": specs})]})
    graph = build_graph(make_ctx(runner), store)
    done = await graph.ainvoke(human("Build it"), cfg("specs"))
    by_text = {r.text: r for r in done["requirements"]}
    fn_req = by_text["Generate a video from a prompt"]
    assert fn_req.priority == "must"
    assert fn_req.acceptance_criteria == "Returns 15s 1080p MP4 with brand report"
    assert fn_req.verification_method == "e2e"
    nfr_req = by_text["latency: p95 under 60s"]
    assert nfr_req.verification_method == "load"


async def test_framing_after_a_clarification_reuses_its_brief_without_research_tools(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(brief_over=MISSING), framed()]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Build it"), config)

    await graph.ainvoke(Command(resume="no personal data"), config)

    _, _, first_user, _, first_tools = runner.calls[0]
    _, _, rerun_user, _, rerun_tools = runner.calls[1]
    assert first_tools == ["load_skill"] and rerun_tools == []
    assert "Clarification: no personal data" in rerun_user
    assert "## Previous brief" in rerun_user and "Is personal data involved?" in rerun_user
    assert "## Previous brief" not in first_user


async def test_a_reframe_not_caused_by_a_clarification_researches_again(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    from functools import partial

    from langgraph.graph import END, START, StateGraph

    from csa.graph.state import DesignState
    from csa.stages.framing import framing_node

    runner = FakeAgentRunner({"framing": [framed()]})
    graph = StateGraph(DesignState)
    graph.add_node("framing", partial(framing_node, ctx=make_ctx(runner)))
    for name in ("ask_missing_facts", "decomposition_gate", "compliance_gate",
                 "register_requirements"):  # fmt: skip
        graph.add_node(name, lambda _s: {})
        graph.add_edge(name, END)
    graph.add_edge(START, "framing")
    state = {"org_id": "default", "project_id": "p1", "requirement": "Build it",
             "profile": OrgProfile(), "clarification_round": 1,
             "brief": framed(brief_over=MISSING).brief}  # fmt: skip

    await graph.compile(store=store).ainvoke(state)

    _, _, user, _, tools = runner.calls[0]
    assert tools == ["load_skill"] and "## Previous brief" not in user


async def test_an_empty_brief_registers_the_request_itself_as_the_requirement(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    empty = {"functional": [], "non_functional": {}}
    runner = FakeAgentRunner({"framing": [framed(brief_over=empty)]})
    done = await build_graph(make_ctx(runner), store).ainvoke(human("Build it"), cfg())
    [only] = done["requirements"]
    assert (only.text, only.kind) == ("Build it", "functional")
    assert await RequirementRegistry("default").list(store) == [only]
