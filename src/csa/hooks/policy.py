"""Pre-tool controls: least-privilege tool policy and the run-scoped call/spend budget."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.types import Command

from csa.runtime.attempts import run_identity
from csa.runtime.budget import CallBudget

OFFICIAL_FETCH_TOOL = "fetch_official_page"
COST_FIELD = "cost_usd"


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
        if name == OFFICIAL_FETCH_TOOL:
            url = str(request.tool_call["args"].get("url", ""))
            if not host_allowed(url, self._hosts):
                return _denied(
                    request,
                    f"{name} only reads official or vendor sources; {url!r} is not on the "
                    "allowed host list.",
                )
        return await handler(request)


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

    def _model_usd(self, response: ModelResponse[Any]) -> float:
        usd = 0.0
        for message in response.result:
            usage = getattr(message, "usage_metadata", None) or {}
            for kind, field in (("input", "input_tokens"), ("output", "output_tokens")):
                usd += usage.get(field, 0) * self._usd_per_mtok.get(kind, 0.0) / 1_000_000
        return usd

    async def _charge(self, usd: float, calls: int) -> None:
        ident = run_identity()
        await self._budget.charge(
            get_store(),
            ident.org_id,
            ident.thread_id,
            ident.run_seq,
            self._role or ident.role,
            usd,
            calls,
        )

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        await self._charge(0.0, 1)
        response = await handler(request)
        usd = self._model_usd(response)
        if usd > 0:
            await self._charge(usd, 0)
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
