"""RunContext: the dependency bundle every graph node is bound to. Holds no store; nodes read
it at call time with `langgraph.config.get_store()`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from csa.config import Settings
from csa.runtime.budget import CallBudget
from csa.runtime.runner import AgentRunner


def _no_shared_decisions(*_args: Any, **_kwargs: Any) -> list[Any]:
    return []


@dataclass(frozen=True)
class RunContext:
    settings: Settings
    runner: AgentRunner
    budget: CallBudget
    tools: Any
    design_agent_factory: Any
    library_for: Any
    skills: Any
    prompts: Any
    source_maps: Any
    critics: list[Callable[..., Any]] = field(default_factory=list)
    shared_decisions_for: Callable[..., Any] = _no_shared_decisions
    programs: Any | None = None
