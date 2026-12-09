"""The agent runner seam: one structured-output agent run per call."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.agents.structured_output import (
    MultipleStructuredOutputsError,
    ProviderStrategy,
    ResponseFormat,
    StructuredOutputError,
    ToolStrategy,
)
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from csa.config import Settings, model_for
from csa.hooks.validation import OutputInvalid
from csa.runtime.attempts import (
    AllModelsFailed,
    AttemptBudgetMiddleware,
    build_model,
    emit_activity,
)

__all__ = ["AgentRunner", "AllModelsFailed", "LangChainAgentRunner", "MalformedModelOutput"]

T = TypeVar("T", bound=BaseModel)

FINAL_ANSWER_PROMPT = "Give your final answer now, in the required output format."
REVISION_PROMPT = (
    "Your previous answer did not match the required output schema: {detail}. "
    "Call the required output schema tool directly with complete, non-empty values for every "
    "required field (including `why`, `alternatives`, `flips_when`, `how`, `who`, `evidence`, "
    "`requirement_ids` on any decision record) matching the schema."
)
REJECTED_PROMPT = (
    "\n\nYour rejected answer is below. Fix only what the error names and keep everything else "
    "as it is:\n{rejected}"
)
ONCE_PROMPT = " Call the output schema tool exactly once, with one complete answer."
REJECTED_MAX_CHARS = 12000


def _rejected_answer(err: BaseException) -> str:
    """The output-tool arguments the model sent, as JSON, when the error carries its message;
    otherwise empty. Over `REJECTED_MAX_CHARS` the answer is left out rather than cut, since a
    truncated answer invites a truncated repair."""
    message = getattr(err, "ai_message", None)
    if not isinstance(message, AIMessage):
        return ""
    calls: list[Any] = [tc.get("args") for tc in message.tool_calls]
    calls += [bad.get("args") for bad in message.invalid_tool_calls]
    if not calls:
        return ""
    text = json.dumps(calls[0] if len(calls) == 1 else calls, default=str)
    return text if len(text) <= REJECTED_MAX_CHARS else ""


def revision_prompt(err: BaseException) -> str:
    """The revision request: the cleaned error, the rejected answer to repair in place, and for
    several answers in one turn, a request for exactly one."""
    text = REVISION_PROMPT.format(detail=_clean_schema_error(err))
    if isinstance(err, MultipleStructuredOutputsError):
        text += ONCE_PROMPT
    rejected = _rejected_answer(err)
    return text + REJECTED_PROMPT.format(rejected=rejected) if rejected else text


def _clean_schema_error(err: BaseException) -> str:
    """Strip Pydantic `input_value=...` payloads from revision prompts to save tokens and avoid
    re-seeding empty/malformed model stubs."""
    return re.sub(
        r",?\s*input_value=.*?(?=(?:,\s*input_type=|\n|$|For further information))",
        "",
        str(err),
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
        model = build_model(
            self._settings, model_for(self._settings, role, tier), role=role, tier=tier
        )

        def agent(
            agent_tools: Sequence[BaseTool],
            response_format: ResponseFormat[T] | None,
            agent_model: Any = model,
            agent_fallbacks: tuple[str, ...] | None = None,
        ) -> Any:
            return create_agent(
                model=agent_model,
                tools=list(agent_tools),
                system_prompt=system,
                response_format=response_format,
                middleware=[
                    AttemptBudgetMiddleware(
                        self._settings, tier, role=role, fallbacks=agent_fallbacks
                    ),
                    *self._middleware_factory(role),
                    RepairOutputCall(schema),
                    # innermost, so it marks the request exactly as sent; no-op off Anthropic
                    AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
                ],
            )

        from csa.observability import tracing_callbacks

        callbacks = tracing_callbacks(self._settings)
        invoke_kwargs: dict[str, Any] = {"config": {"callbacks": callbacks}} if callbacks else {}
        conversation: list[AnyMessage] = [*(messages or []), HumanMessage(user)]
        if self._settings.models.structured_output == "provider":
            # the provider enforces the schema only on a call without tools: gather first
            if tools:
                gathered = await agent(tools, None).ainvoke(
                    {"messages": conversation}, **invoke_kwargs
                )
                conversation = [*gathered["messages"], HumanMessage(FINAL_ANSWER_PROMPT)]
            answer = agent((), ProviderStrategy(schema, strict=True))
        else:
            # No in-loop schema retries: the revision loop below is the only one.
            answer = agent(tools, ToolStrategy(schema, handle_errors=False))
        try:
            return await self._invoke(answer, conversation, schema, invoke_kwargs)
        except _SCHEMA_FAILURES as first:
            revisions = self._settings.resilience.max_schema_revisions
            if revisions <= 0:
                raise MalformedModelOutput(role, str(first)) from first
            fallbacks = tuple(self._settings.models.fallbacks.get(tier, ()))
            fmt = (
                ProviderStrategy(schema, strict=True)
                if self._settings.models.structured_output == "provider"
                else ToolStrategy(schema, handle_errors=False)
            )
            last_err: Exception = first
            for attempt_idx in range(revisions):
                fb_idx = attempt_idx % len(fallbacks) if fallbacks else None
                fb_id = fallbacks[fb_idx] if fb_idx is not None else None
                remaining = fallbacks[fb_idx + 1 :] if fb_idx is not None else None
                emit_activity(
                    role,
                    "fallback",
                    f"{type(last_err).__name__} — schema revision via {fb_id or 'primary'}",
                )
                retry_model = (
                    build_model(self._settings, fb_id, role=role, tier=tier)
                    if fb_id is not None
                    else model
                )
                retry_agent = (
                    agent((), fmt, agent_model=retry_model, agent_fallbacks=remaining)
                    if (self._settings.models.structured_output != "provider" and tools)
                    or fb_id is not None
                    else answer
                )
                conversation.append(HumanMessage(revision_prompt(last_err)))
                try:
                    return await self._invoke(retry_agent, conversation, schema, invoke_kwargs)
                except _SCHEMA_FAILURES as err:
                    last_err = err
            raise MalformedModelOutput(role, str(last_err)) from last_err

    @staticmethod
    async def _invoke(
        agent: object,
        conversation: list[AnyMessage],
        schema: type[T],
        invoke_kwargs: dict[str, Any] | None = None,
    ) -> T:
        result = await agent.ainvoke(  # type: ignore[attr-defined]
            {"messages": conversation}, **(invoke_kwargs or {})
        )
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
        try:
            response = await handler(request)
        except MultipleStructuredOutputsError as err:
            recovered = self._recover(err.ai_message)
            if recovered is not None:
                return recovered
            raise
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
        matching = [tc for tc in message.tool_calls if tc.get("name") == name]
        if len(matching) > 1:
            recovered = self._recover_multiple(message, matching, name)
            if recovered is not None:
                return recovered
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
        if not message.tool_calls and isinstance(message.content, str):
            data = _json_from_content(message.content)
            if data is not None:
                try:
                    parsed = self._schema.model_validate(data)
                except ValidationError:
                    return None
                call = {"name": name, "args": data, "id": name, "type": "tool_call"}
                fixed = message.model_copy(update={"tool_calls": [call], "invalid_tool_calls": []})
                done = ToolMessage(f"Returning structured response: {parsed}", tool_call_id=name)
                return ModelResponse(result=[fixed, done], structured_response=parsed)
        return None

    def _recover_multiple(
        self, message: AIMessage, matching: list[Any], name: str
    ) -> ModelResponse[Any] | None:
        """Collapse multiple tool calls to the target schema (e.g. split objections/assessments)
        into one validated call so ToolStrategy does not raise MultipleStructuredOutputsError."""
        merged: dict[str, Any] = {}
        for tc in matching:
            args = tc.get("args")
            if not isinstance(args, dict):
                continue
            for k, v in args.items():
                if k in merged and isinstance(merged[k], list) and isinstance(v, list):
                    merged[k] = [*merged[k], *v]
                elif k not in merged or (not merged[k] and v):
                    merged[k] = v
        candidates = [merged, *(tc.get("args") for tc in reversed(matching))]
        for data in candidates:
            if not isinstance(data, dict):
                continue
            try:
                parsed = self._schema.model_validate(data)
            except ValidationError:
                continue
            call_id = matching[0].get("id") or name
            call = {"name": name, "args": data, "id": call_id, "type": "tool_call"}
            fixed = message.model_copy(update={"tool_calls": [call], "invalid_tool_calls": []})
            done = ToolMessage(f"Returning structured response: {parsed}", tool_call_id=call_id)
            return ModelResponse(result=[fixed, done], structured_response=parsed)
        return None


def _json_from_content(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    if start < 0:
        return None
    return _leading_object(text[start:])


def _leading_object(raw: str | None) -> dict[str, Any] | None:
    try:
        data, _ = json.JSONDecoder().raw_decode(raw or "")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
