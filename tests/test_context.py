import dataclasses

import pytest

from csa.config import Settings
from csa.context import RunContext
from csa.runtime.budget import CallBudget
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
    assert ctx.shared_decisions_for("store", "project") == []
    assert ctx.programs is None and ctx.critics == []
    assert make(s).critics is not ctx.critics
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.programs = object()  # type: ignore[misc]
