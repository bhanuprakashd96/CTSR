from collections.abc import Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from csa.context import RunContext
from csa.memory.store import NS
from csa.schemas.profile import OrgProfile
from csa.stages.intake import PROFILE_KEY
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import build_graph, cfg, framed, framing_calls, human

MakeCtx = Callable[..., RunContext]


async def test_project_id_created_once_and_reused_on_later_turns(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed(), framed()]})
    graph = build_graph(make_ctx(runner), store, saver=InMemorySaver())
    config = cfg()

    first = await graph.ainvoke(human("Build a video generator"), config)
    second = await graph.ainvoke(human("Actually, also add captions"), config)

    assert first["project_id"] and second["project_id"] == first["project_id"]
    assert (first["run_seq"], second["run_seq"]) == (1, 2)
    assert second["requirement"] == "Actually, also add captions"
    assert framing_calls(runner) == 2


async def test_existing_package_routes_to_refine_and_keeps_requirement(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = FakeAgentRunner({"framing": [framed()]})
    graph = build_graph(make_ctx(runner), store)
    config = cfg()
    await graph.ainvoke(human("Build a video generator"), config)

    result = await graph.ainvoke(human("Halve the budget", package_path="out/p1"), config)

    assert framing_calls(runner) == 1
    assert result["stage_notes"][-1] == "reached:refine"
    assert result["requirement"] == "Build a video generator"


async def test_intake_sets_identity_profile_and_review_defaults(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    profile = OrgProfile(approved_regions=["europe-west4"])
    await store.aput(NS.profile("default"), PROFILE_KEY, profile.model_dump(mode="json"))
    runner = FakeAgentRunner({"framing": [framed()]})
    graph = build_graph(make_ctx(runner), store)

    result = await graph.ainvoke(human("Build it"), cfg(user_id="alice"))

    assert (result["org_id"], result["user_id"]) == ("default", "alice")
    assert result["profile"] == profile
    assert result["external_review"] is True and result["review_gates"] == []


async def test_intake_without_profile_or_user_uses_defaults(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({"framing": [framed()]})), store)

    result = await graph.ainvoke(human("Build it"), cfg())

    assert result["user_id"] == "local" and result["profile"] == OrgProfile()


async def test_intake_keeps_review_settings_already_in_state(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({"framing": [framed()]})), store)

    result = await graph.ainvoke(
        human("Build it", external_review=False, review_gates=["framing"]), cfg()
    )

    assert result["external_review"] is False and result["review_gates"] == ["framing"]
