from __future__ import annotations

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.review.board import Rebuttal, RebuttalOutput
from tests.review.conftest import (
    MakeCtx,
    ReviewRunner,
    Trail,
    base_state,
    cfg,
    human_objection,
    pause,
    review_graph,
)

IMPORTED = human_objection(
    "imported:ab12cd34", raised_by="CISO", text="Cold starts break the login SLA"
)


async def test_imported_objection_is_rebutted_each_round_and_never_overruled(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner(
        {
            "arbiter": [
                RebuttalOutput(
                    rebuttals=[
                        Rebuttal(
                            objection_id=IMPORTED.id,
                            outcome="upheld",
                            rebuttal="min-instances=1 removes cold starts",
                            reasoning="r",
                        )
                    ]
                ),
            ]
        }
    )
    graph = review_graph(make_ctx(runner), store, Trail())

    shown = pause(await graph.ainvoke(base_state(human_objections=[IMPORTED]), cfg()))

    assert [o["id"] for o in shown["open"]] == [IMPORTED.id]
    assert shown["rebuttals"][0]["rebuttal"] == "min-instances=1 removes cold starts"
    arbiter_prompts = [u for role, _, u in runner.calls if role == "arbiter"]
    assert "raised_by" in arbiter_prompts[-1] and '"CISO"' in arbiter_prompts[-1]
    stakeholder_prompts = [u for role, _, u in runner.calls if role == "sre"]
    assert f"{IMPORTED.id} (CISO) on r1" in stakeholder_prompts[0]


async def test_imported_objection_stays_open_until_the_human_decides(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    graph = review_graph(make_ctx(ReviewRunner()), store, Trail())
    await graph.ainvoke(base_state(human_objections=[IMPORTED]), cfg())

    again = pause(
        await graph.ainvoke(Command(resume={"decision": "dismiss", "ids": ["nope"]}), cfg())
    )
    assert [o["id"] for o in again["open"]] == [IMPORTED.id]

    await graph.ainvoke(Command(resume={"decision": "dismiss", "ids": [IMPORTED.id]}), cfg())
    values = (await graph.aget_state(cfg())).values
    assert values["human_objections"] == [] and values["closed_human_objections"] == [IMPORTED]
