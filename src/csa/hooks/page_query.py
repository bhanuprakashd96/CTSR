"""Page-fetch query guard: every page fetch carries a query, so it returns passages, not pages."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from urllib.parse import urlsplit

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

PAGE_TOOLS = frozenset({"fetch_official_page", "fetch_community_page"})
PAGE_QUERY_KEY = "page_query"
MIN_QUERY_CHARS = 3
TASK_QUERY_CHARS = 300
_PATH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]+")


def _usable(query: Any) -> bool:
    return isinstance(query, str) and len(query.strip()) >= MIN_QUERY_CHARS


def infer_query(messages: Sequence[Any], url: str) -> str:
    """The query a page fetch most likely serves: the agent's latest search query, else the
    opening of its task, else the words of the URL path."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            for call in reversed(message.tool_calls):
                query = call["args"].get("query")
                if call["name"] not in PAGE_TOOLS and _usable(query):
                    return str(query).strip()
    task = next((m.text for m in messages if isinstance(m, HumanMessage) and m.text.strip()), "")
    if task.strip():
        return task.strip()[:TASK_QUERY_CHARS]
    return " ".join(_PATH_WORD.findall(urlsplit(url).path)) or url


def _matched(content: Any) -> bool:
    try:
        data = json.loads(content) if isinstance(content, str) else None
    except ValueError:
        return False
    return isinstance(data, dict) and bool(data.get("passages"))


class PageQueryMiddleware(AgentMiddleware):
    """Pre-tool: a page fetch without a usable `query` gets one from `infer_query` before it is
    validated, cached or run, so no fetch returns a whole page because the model left the query
    out. Post-tool: the result is tagged under `page_query` with the query used, whether it was
    inferred and whether passages matched, for the audit trail."""

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if call["name"] not in PAGE_TOOLS:
            return await handler(request)
        query, inferred = call["args"].get("query"), False
        if not _usable(query):
            state = request.state if isinstance(request.state, dict) else {}
            query = infer_query(state.get("messages", []), str(call["args"].get("url", "")))
            inferred = True
            request = request.override(tool_call={**call, "args": {**call["args"], "query": query}})
        result = await handler(request)
        if not isinstance(result, ToolMessage) or result.status == "error":
            return result
        tag = {"query": query, "inferred": inferred, "matched": _matched(result.content)}
        return result.model_copy(
            update={"additional_kwargs": {**result.additional_kwargs, PAGE_QUERY_KEY: tag}}
        )
