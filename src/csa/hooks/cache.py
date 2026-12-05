"""Tool-result cache for read-only grounding tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.types import Command

from csa.cloud.profiles import PROFILES
from csa.hooks.evidence import EVIDENCE_KEY, Clock, record_evidence, utcnow

TOOL_KINDS = {
    "fetch_official_page": "docs",
    "web_search": "community",
    "fetch_community_page": "community",
    **{p.docs_tool: "docs" for p in PROFILES.values()},
    **{p.price_tool: "price" for p in PROFILES.values()},
    **{p.model_tool: "model" for p in PROFILES.values()},
}


class ToolCacheMiddleware(AgentMiddleware):
    """Caches results of the read-only tools in `TOOL_KINDS` under `("cache", tool)`, keyed by
    the sha256 of the arguments and expiring per kind via `ttl_s`. A hit keeps the original
    evidence stamp (including `retrieved_at`) and is re-recorded in the project's ledger."""

    def __init__(self, ttl_s: Mapping[str, int], clock: Clock = utcnow) -> None:
        super().__init__()
        self._ttl_s = dict(ttl_s)
        self._clock = clock

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        ttl = self._ttl_s.get(TOOL_KINDS.get(name, ""))
        if ttl is None:
            return await handler(request)
        digest = hashlib.sha256(
            json.dumps(request.tool_call["args"], sort_keys=True, default=str).encode()
        ).hexdigest()
        store = get_store()
        item = await store.aget(("cache", name), digest)
        if item is not None:
            age = self._clock() - datetime.fromisoformat(item.value["stored_at"])
            if age.total_seconds() <= ttl:
                stamp = item.value["evidence"]
                await record_evidence(stamp)
                return ToolMessage(
                    content=item.value["content"],
                    tool_call_id=request.tool_call["id"],
                    name=name,
                    additional_kwargs={EVIDENCE_KEY: stamp, "cache_hit": True},
                )
        result = await handler(request)
        if isinstance(result, ToolMessage) and result.status != "error":
            await store.aput(
                ("cache", name),
                digest,
                {
                    "content": result.content,
                    "evidence": result.additional_kwargs.get(EVIDENCE_KEY, []),
                    "stored_at": self._clock().isoformat(),
                },
            )
        return result
