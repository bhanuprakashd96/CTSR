"""The agent runner seam: one structured-output agent run per call."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.agents.structured_output import (
    ProviderStrategy,
    ResponseFormat,
    StructuredOutputError,
    ToolStrategy,
)
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from csa.config import Settings, model_for
from csa.hooks.validation import OutputInvalid
from csa.runtime.attempts import AllModelsFailed, AttemptBudgetMiddleware, build_model

__all__ = ["AgentRunner", "AllModelsFailed", "LangChainAgentRunner", "MalformedModelOutput"]

T = TypeVar("T", bound=BaseModel)

FINAL_ANSWER_PROMPT = "Give your final answer now, in the required output format."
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
        model = build_model(self._settings, model_for(self._settings, role, tier))

        def agent(
            agent_tools: Sequence[BaseTool], response_format: ResponseFormat[T] | None
        ) -> Any:
            return create_agent(
                model=model,
                tools=list(agent_tools),
                system_prompt=system,
                response_format=response_format,
                middleware=[
                    AttemptBudgetMiddleware(self._settings, tier, role=role),
                    *self._middleware_factory(role),
                    RepairOutputCall(schema),
                ],
            )

        conversation: list[AnyMessage] = [*(messages or []), HumanMessage(user)]
        if self._settings.models.structured_output == "provider":
            # the provider enforces the schema only on a call without tools: gather first
            if tools:
                gathered = await agent(tools, None).ainvoke({"messages": conversation})
                conversation = [*gathered["messages"], HumanMessage(FINAL_ANSWER_PROMPT)]
            answer = agent((), ProviderStrategy(schema, strict=True))
        else:
            # No in-loop schema retries: the single revision below is the only one.
            answer = agent(tools, ToolStrategy(schema, handle_errors=False))
        try:
            return await self._invoke(answer, conversation, schema)
        except _SCHEMA_FAILURES as first:
            conversation.append(HumanMessage(REVISION_PROMPT.format(detail=first)))
            try:
                return await self._invoke(answer, conversation, schema)
            except _SCHEMA_FAILURES as second:
                raise MalformedModelOutput(role, str(second)) from second

    @staticmethod
    async def _invoke(agent: object, conversation: list[AnyMessage], schema: type[T]) -> T:
        result = await agent.ainvoke({"messages": conversation})  # type: ignore[attr-defined]
        output = result.get("structured_response")
        if not isinstance(output, schema):
            raise _NoStructuredResponse("no structured response was produced")
        return output


class RepairOutputCall(AgentMiddleware):
    """Recovers an output call that LangChain could not parse only because characters follow a
    complete JSON object (an extra closing brace): the leading object is validated against the
    schema and returned as the structured response, without asking the model again."""

    def __init__(self, schema: type[BaseModel]) -> None:
        super().__init__()
        self._schema = schema

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        response = await handler(request)
        if response.structured_response is not None:
            return response
        for message in response.result:
            recovered = self._recover(message)
            if recovered is not None:
                return recovered
        return response

    def _recover(self, message: BaseMessage) -> ModelResponse[Any] | None:
        if not isinstance(message, AIMessage):
            return None
        name = self._schema.__name__
        for bad in message.invalid_tool_calls:
            data = _leading_object(bad.get("args")) if bad.get("name") == name else None
            if data is None:
                continue
            try:
                parsed = self._schema.model_validate(data)
            except ValidationError:
                continue
            call_id = bad.get("id") or name
            call = {"name": name, "args": data, "id": call_id, "type": "tool_call"}
            fixed = message.model_copy(update={"tool_calls": [call], "invalid_tool_calls": []})
            done = ToolMessage(f"Returning structured response: {parsed}", tool_call_id=call_id)
            return ModelResponse(result=[fixed, done], structured_response=parsed)
        return None


def _leading_object(raw: str | None) -> dict[str, Any] | None:
    try:
        data, _ = json.JSONDecoder().raw_decode(raw or "")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
