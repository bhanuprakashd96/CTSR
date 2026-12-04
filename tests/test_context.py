import dataclasses

import pytest
from langchain.agents.middleware import AgentMiddleware

from csa.config import Settings
from csa.context import RunContext, build_context
from csa.program.service import shared_decisions_for
from csa.runtime.budget import CallBudget
from csa.runtime.runner import LangChainAgentRunner
from tests.fakes import FakeAgentRunner


def make(s: Settings) -> RunContext:
    return RunContext(
        settings=s,
        runner=FakeAgentRunner({}),
        budget=CallBudget(s),
        tools={},
        design_agent_factory=None,
        library_for=None,
        skills=None,
        prompts=None,
        source_maps=None,
    )


def test_defaults_and_immutability(s: Settings) -> None:
    ctx = make(s)
    assert ctx.shared_decisions_for is shared_decisions_for
    assert ctx.programs is None and ctx.critics == []
    assert make(s).critics is not ctx.critics
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.programs = object()  # type: ignore[misc]


def test_build_context_binds_middleware_factory_to_the_finished_ctx(s: Settings) -> None:
    seen: list[tuple[str, RunContext]] = []

    def middleware_for(role: str, ctx: RunContext) -> list[AgentMiddleware]:
        seen.append((role, ctx))
        return []

    ctx = build_context(s, middleware_for=middleware_for, tools={"t": 1})
    assert isinstance(ctx.runner, LangChainAgentRunner)
    assert ctx.runner._middleware_factory("framing") == []
    assert seen == [("framing", ctx)]
    assert ctx.tools == {"t": 1} and ctx.skills is None and ctx.settings is s


def test_build_context_overrides_runner_and_budget(s: Settings) -> None:
    runner, budget = FakeAgentRunner({}), CallBudget(s)
    ctx = build_context(s, runner=runner, budget=budget, critics=[print])
    assert ctx.runner is runner and ctx.budget is budget and ctx.critics == [print]


def test_build_context_rejects_unknown_fields(s: Settings) -> None:
    with pytest.raises(TypeError):
        build_context(s, store=object())
