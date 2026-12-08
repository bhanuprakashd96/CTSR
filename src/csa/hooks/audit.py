"""Append-only audit trail: agent start/end and both sides of every tool call."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.types import Command

from csa.hooks.page_query import PAGE_QUERY_KEY
from csa.memory.store import NS
from csa.runtime.attempts import emit_activity, run_identity


def _tool_summary(name: str, args: dict[str, Any]) -> str:
    target = (
        args.get("url") or args.get("query") or args.get("service") or args.get("project") or ""
    )
    if isinstance(target, str) and target:
        short = target if len(target) <= 80 else f"{target[:77]}..."
        return f"{name}: {short}"
    return f"Running {name}"


class AuditMiddleware(AgentMiddleware):
    """Writes one store record per event under `NS.audit(org_id, thread_id)`. Each key starts
    with a zero-padded nanosecond timestamp, so keys sort in event order."""

    def __init__(self, role: str | None = None) -> None:
        super().__init__()
        self._role = role

    async def _record(self, event: str, **details: Any) -> None:
        ident = run_identity()
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "event": event,
            "role": self._role or ident.role,
            "project_id": ident.project_id,
            "run_seq": ident.run_seq,
            **details,
        }
        key = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
        await get_store().aput(NS.audit(ident.org_id, ident.thread_id), key, entry, index=False)

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        await self._record("agent_start")
        return None

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        await self._record("agent_end")
        return None

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        args = json.loads(json.dumps(request.tool_call["args"], default=str))
        role = self._role or run_identity().role
        emit_activity(role, "tool", _tool_summary(name, args))
        await self._record("tool_start", tool=name, args=args)
        try:
            result = await handler(request)
        except Exception as e:
            await self._record("tool_end", tool=name, status="exception", error=type(e).__name__)
            raise
        if isinstance(result, ToolMessage):
            tagged = result.additional_kwargs.get(PAGE_QUERY_KEY)
            await self._record(
                "tool_end",
                tool=name,
                status=result.status,
                chars=len(str(result.text)),
                **({PAGE_QUERY_KEY: tagged} if tagged else {}),
            )
        else:
            await self._record("tool_end", tool=name, status="command")
        return result
