"""Pre-tool controls: least-privilege tool policy and the run-scoped call/spend budget."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.config import get_store
from langgraph.types import Command

from csa.runtime.attempts import run_identity
from csa.runtime.budget import TOKEN_KINDS, CallBudget

OFFICIAL_FETCH_TOOL = "fetch_official_page"
CACHE_RATE_MULTIPLIERS = {"cache_read": 0.1, "cache_write": 1.25}
COST_FIELD = "cost_usd"
# Deep Agent tools a design agent writes its decisions with (and the lead delegates with).
WORKSPACE_TOOLS = frozenset(
    {"write_todos", "ls", "read_file", "write_file", "edit_file", "glob", "grep", "task"}
)
WRAP_UP_NOTICE = (
    "Your research budget for this task is used up: do not research further. Finish now with "
    "the evidence you already have, writing your answer or output files."
)


def _tool_name(tool: Any) -> str | None:
    name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
    return name if isinstance(name, str) else None


def host_allowed(url: str, hosts: frozenset[str]) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith(f".{h}") for h in hosts)


def _denied(request: ToolCallRequest, reason: str) -> ToolMessage:
    return ToolMessage(
        content=reason,
        tool_call_id=request.tool_call["id"],
        name=request.tool_call["name"],
        status="error",
    )


class ToolPolicyMiddleware(AgentMiddleware):
    """Deny by default: the model is shown only the role's tools, and any other call, or an
    official-page fetch off the official/vendor host list, returns a tool error without running."""

    def __init__(self, role: str, allowed: set[str], official_hosts: frozenset[str]) -> None:
        super().__init__()
        self._role = role
        self._allowed = frozenset(allowed)
        self._hosts = frozenset(h.lower() for h in official_hosts)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        visible = [t for t in request.tools if _tool_name(t) in self._allowed]
        return await handler(request.override(tools=visible))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        if name not in self._allowed:
            return _denied(request, f"Tool {name!r} is not permitted for role {self._role!r}.")
        if name == "task" and request.tool_call["args"].get("subagent_type") == "general-purpose":
            return _denied(
                request,
                "Subagent 'general-purpose' is disabled; invoke the exact named coverage-group "
                "specialist from 'Specialists to run' instead.",
            )
        if name == OFFICIAL_FETCH_TOOL:
            url = str(request.tool_call["args"].get("url", ""))
            if not host_allowed(url, self._hosts):
                return _denied(
                    request,
                    f"{name} only reads official or vendor sources; {url!r} is not on the "
                    "allowed host list.",
                )
        return await handler(request)


class ToolTurnLimitMiddleware(AgentMiddleware):
    """Bounds an agent's tool loop. After `max_turns` turns that used a research tool the model
    is shown only the workspace tools it needs to write its answer; after `max_total_turns`
    (defaults to 2 x `max_turns`) tool turns of any kind it is shown no tools. Calls to a
    hidden tool are dropped from the reply, so the loop ends by `max_total_turns` even when
    the model ignores what it was shown. The forced output tool is never hidden."""

    def __init__(self, max_turns: int, max_total_turns: int | None = None) -> None:
        super().__init__()
        self._max_turns = max_turns
        self._max_total = 2 * max_turns if max_total_turns is None else max_total_turns

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if not request.tools:
            return await handler(request)
        turns = [
            m.tool_calls for m in request.messages if isinstance(m, AIMessage) and m.tool_calls
        ]
        research = sum(1 for calls in turns if any(c["name"] not in WORKSPACE_TOOLS for c in calls))
        if research < self._max_turns and len(turns) < self._max_total:
            return await handler(request)
        keep = (
            []
            if len(turns) >= self._max_total
            else [t for t in request.tools if _tool_name(t) in WORKSPACE_TOOLS]
        )
        hidden = {_tool_name(t) for t in request.tools} - {_tool_name(t) for t in keep}
        sys_text = request.system_message.text if request.system_message else ""
        notice = f"{sys_text}\n\n{WRAP_UP_NOTICE}" if sys_text else WRAP_UP_NOTICE
        response = await handler(
            request.override(tools=keep, system_message=SystemMessage(content=notice))
        )
        result = [_without_calls(m, hidden) for m in response.result]
        return ModelResponse(result=result, structured_response=response.structured_response)


def _without_calls(message: Any, hidden: set[str | None]) -> Any:
    if not isinstance(message, AIMessage) or not message.tool_calls:
        return message
    calls = [c for c in message.tool_calls if c["name"] not in hidden]
    return (
        message if calls == message.tool_calls else message.model_copy(update={"tool_calls": calls})
    )


class BudgetMiddleware(AgentMiddleware):
    """Charges the run budget: one call per model request, the model's token usage priced at
    `usd_per_mtok` (`input`/`output`), and the `cost_usd` a paid tool reports in its result
    artifact. Cached results are never charged again."""

    def __init__(
        self,
        budget: CallBudget,
        role: str | None = None,
        usd_per_mtok: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self._budget = budget
        self._role = role
        self._usd_per_mtok = dict(usd_per_mtok or {})

    def _rate(self, kind: str) -> float:
        """USD per MTok; cache rates default to Anthropic's multiples of the input rate."""
        if kind in self._usd_per_mtok:
            return self._usd_per_mtok[kind]
        return self._usd_per_mtok.get("input", 0.0) * CACHE_RATE_MULTIPLIERS.get(kind, 1.0)

    def _model_usage(self, response: ModelResponse[Any]) -> tuple[float, dict[str, int]]:
        """Price and token counts of the reply. `input_tokens` includes cached input, so the
        cache reads and writes are taken out and priced at their own rates."""
        tokens = dict.fromkeys(TOKEN_KINDS, 0)
        for message in response.result:
            usage = getattr(message, "usage_metadata", None) or {}
            details = usage.get("input_token_details") or {}
            # DeepSeek-compatible APIs report cache hits only in the raw usage
            raw = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
            tokens["input"] += usage.get("input_tokens", 0)
            tokens["output"] += usage.get("output_tokens", 0)
            tokens["cache_read"] += details.get("cache_read") or raw.get(
                "prompt_cache_hit_tokens", 0
            )
            tokens["cache_write"] += details.get("cache_creation", 0)
        uncached = tokens["input"] - tokens["cache_read"] - tokens["cache_write"]
        priced = {**tokens, "input": max(uncached, 0)}
        usd = sum(n * self._rate(kind) for kind, n in priced.items()) / 1_000_000
        return usd, tokens

    async def _charge(
        self, usd: float, calls: int, tokens: Mapping[str, int] | None = None
    ) -> None:
        ident = run_identity()
        await self._budget.charge(
            get_store(),
            ident.org_id,
            ident.thread_id,
            ident.run_seq,
            self._role or ident.role,
            usd,
            calls,
            tokens,
        )

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        await self._charge(0.0, 1)
        response = await handler(request)
        usd, tokens = self._model_usage(response)
        if usd > 0 or any(tokens.values()):
            await self._charge(usd, 0, tokens)
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        result = await handler(request)
        if isinstance(result, ToolMessage) and not result.additional_kwargs.get("cache_hit"):
            artifact = result.artifact
            cost = artifact.get(COST_FIELD) if isinstance(artifact, dict) else None
            if isinstance(cost, int | float) and cost > 0:
                await self._charge(float(cost), 0)
        return result
