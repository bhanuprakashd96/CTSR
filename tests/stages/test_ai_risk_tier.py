"""Framing's AI risk tier: a prohibited use stops at the compliance gate before any design call;
a high-risk use switches the EU AI Act high-risk controls on and is registered as a fact."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.context import RunContext
from csa.requirements.registry import RequirementRegistry
from csa.schemas.profile import OrgProfile
from csa.stages.framing import HIGH_RISK_REGIME, PROHIBITED_RULE, _risk_tier_overrides
from tests.fakes import FakeAgentRunner
from tests.stages.conftest import brief, build_graph, cfg, framed, human, pause

MakeCtx = Callable[..., RunContext]


async def test_prohibited_use_reaches_the_compliance_gate_before_design(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    tier = {"ai_risk_tier": "prohibited", "ai_risk_reason": "social scoring of citizens"}
    runner = FakeAgentRunner({"framing": [framed(brief_over=tier)]})
    graph = build_graph(make_ctx(runner), store)

    value = pause(await graph.ainvoke(human("Score citizens' behaviour"), cfg()))

    assert value["type"] == "compliance_conflict"
    assert value["violations"] == [
        f"{PROHIBITED_RULE}: prohibited AI practice: social scoring of citizens"
    ]
    assert [c[0] for c in runner.calls] == ["framing"]


async def test_high_risk_use_adds_the_regime_and_registers_the_tier(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    tier = {"ai_risk_tier": "high", "ai_risk_reason": "screens job applicants"}
    runner = FakeAgentRunner({"framing": [framed(brief_over=tier)]})
    graph = build_graph(make_ctx(runner), store)

    result = await graph.ainvoke(human("Rank job applicants"), cfg())

    assert result["profile_overrides"]["compliance"] == [HIGH_RISK_REGIME]
    texts = [r.text for r in await RequirementRegistry("default").list(store)]
    assert "ai_risk_tier: high: screens job applicants" in texts


async def test_no_ai_leaves_the_profile_alone(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    graph = build_graph(make_ctx(FakeAgentRunner({"framing": [framed()]})), store)

    result = await graph.ainvoke(human("Build it"), cfg())

    assert not result.get("profile_overrides")
    texts = [r.text for r in await RequirementRegistry("default").list(store)]
    assert not any(t.startswith("ai_risk_tier") for t in texts)


def test_a_lower_tier_on_reframe_takes_the_regime_out_again() -> None:
    state: Any = {"profile": OrgProfile(), "profile_overrides": {"compliance": [HIGH_RISK_REGIME]}}
    assert _risk_tier_overrides(brief(ai_risk_tier="minimal"), state) == {"compliance": []}
    assert _risk_tier_overrides(brief(ai_risk_tier="high"), state) is None
    listed: Any = {"profile": OrgProfile(compliance=[HIGH_RISK_REGIME])}
    assert _risk_tier_overrides(brief(ai_risk_tier="none"), listed) is None
