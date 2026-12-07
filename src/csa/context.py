"""RunContext: the dependency bundle every graph node is bound to. Holds no store; nodes read
it at call time with `langgraph.config.get_store()`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware

from csa.config import Settings
from csa.program.service import shared_decisions_for
from csa.runtime.budget import CallBudget
from csa.runtime.runner import AgentRunner, LangChainAgentRunner
from csa.schemas.cloud import Cloud

if TYPE_CHECKING:
    from csa.grounding.tools import GroundingTools


@dataclass(frozen=True)
class RunContext:
    settings: Settings
    runner: AgentRunner
    budget: CallBudget
    tools: Mapping[Cloud, GroundingTools]
    design_agent_factory: Any
    library_for: Any
    skills: Any
    prompts: Any
    source_maps: Any
    critics: list[Callable[..., Any]] = field(default_factory=list)
    shared_decisions_for: Callable[..., Any] = shared_decisions_for
    programs: Any | None = None
    docs_map: Any | None = None
    drawio_mcp_tools: tuple[Any, ...] = ()


_UNWIRED = dict.fromkeys(
    ("tools", "design_agent_factory", "library_for", "skills", "prompts", "source_maps")
)


def _no_middleware(_role: str, _ctx: RunContext) -> list[AgentMiddleware]:
    return []


def build_context(
    settings: Settings,
    *,
    runner: AgentRunner | None = None,
    budget: CallBudget | None = None,
    middleware_for: Callable[[str, RunContext], list[AgentMiddleware]] = _no_middleware,
    **fields: Any,
) -> RunContext:
    """Assemble a RunContext. The default runner's middleware factory is late-bound: it closes
    over the finished context, so hooks can read the context that owns the runner. `runner`,
    `budget` and any other RunContext field (`design_agent_factory`, `tools`, ...) are overrides
    for tests."""
    built: list[RunContext] = []
    resolved_runner = runner or LangChainAgentRunner(
        settings, lambda role: middleware_for(role, built[0])
    )
    ctx = RunContext(
        settings=settings,
        runner=resolved_runner,
        budget=budget or CallBudget(settings),
        **{**_UNWIRED, **fields},
    )
    built.append(ctx)
    return ctx
