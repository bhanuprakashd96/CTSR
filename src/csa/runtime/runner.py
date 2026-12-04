"""The agent runner seam: one structured-output agent run per call."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.structured_output import StructuredOutputError, ToolStrategy
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from csa.config import Settings, model_for
from csa.hooks.validation import OutputInvalid
from csa.runtime.attempts import AllModelsFailed, AttemptBudgetMiddleware, build_model

__all__ = ["AgentRunner", "AllModelsFailed", "LangChainAgentRunner", "MalformedModelOutput"]

T = TypeVar("T", bound=BaseModel)

REVISION_PROMPT = (
    "Your previous answer did not match the required output schema: {detail}. "
    "Return a corrected answer that matches the schema exactly."
)


class _NoStructuredResponse(Exception):
    """The agent finished without producing a structured response."""


_SCHEMA_FAILURES = (StructuredOutputError, ValidationError, _NoStructuredResponse, OutputInvalid)


class MalformedModelOutput(Exception):
    """The model's output still failed schema validation after one revision."""

    def __init__(self, role: str, detail: str) -> None:
        super().__init__(f"malformed output for role {role!r}: {detail}")
        self.role = role
        self.detail = detail


class AgentRunner(Protocol):
    async def run(
        self,
        role: str,
        *,
        system: str,
        user: str,
        schema: type[T],
        tools: Sequence[BaseTool] = (),
        messages: list[AnyMessage] | None = None,
        tier: Literal["reasoning", "fast"] = "reasoning",
    ) -> T: ...


class LangChainAgentRunner:
    """Runs a `create_agent` loop per call. The caller's runnable config (thread_id, org_id,
    project_id, run_seq, role) is inherited, so middleware reads it with `get_config()`."""

    def __init__(
        self,
        settings: Settings,
        middleware_factory: Callable[[str], list[AgentMiddleware]],
    ) -> None:
        self._settings = settings
        self._middleware_factory = middleware_factory

    async def run(
        self,
        role: str,
        *,
        system: str,
        user: str,
        schema: type[T],
        tools: Sequence[BaseTool] = (),
        messages: list[AnyMessage] | None = None,
        tier: Literal["reasoning", "fast"] = "reasoning",
    ) -> T:
        agent = create_agent(
            model=build_model(self._settings, model_for(self._settings, role, tier)),
            tools=list(tools),
            system_prompt=system,
            # No in-loop schema retries: the single revision below is the only one.
            response_format=ToolStrategy(schema, handle_errors=False),
            middleware=[
                AttemptBudgetMiddleware(self._settings, tier),
                *self._middleware_factory(role),
            ],
        )
        conversation: list[AnyMessage] = [*(messages or []), HumanMessage(user)]
        try:
            return await self._invoke(agent, conversation, schema)
        except _SCHEMA_FAILURES as first:
            conversation.append(HumanMessage(REVISION_PROMPT.format(detail=first)))
            try:
                return await self._invoke(agent, conversation, schema)
            except _SCHEMA_FAILURES as second:
                raise MalformedModelOutput(role, str(second)) from second

    @staticmethod
    async def _invoke(agent: object, conversation: list[AnyMessage], schema: type[T]) -> T:
        result = await agent.ainvoke({"messages": conversation})  # type: ignore[attr-defined]
        output = result.get("structured_response")
        if not isinstance(output, schema):
            raise _NoStructuredResponse("no structured response was produced")
        return output
