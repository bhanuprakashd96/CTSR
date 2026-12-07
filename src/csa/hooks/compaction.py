"""Outbound context compaction middleware: trims stale bulky ToolMessages per model request."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AnyMessage, ToolMessage

COMPACTED_PREFIX = "[compacted"


def _preview(text: str, limit: int = 240) -> str:
    single = " ".join(text.split())
    return f"{single[:limit]}..." if len(single) > limit else single


def compact_message_content(name: str, text: str, *, max_chars: int) -> str:
    """Compact an older ToolMessage body to a short traceable summary without losing the tool
    name, status hint, or opening context."""
    if len(text) <= max_chars or text.startswith(COMPACTED_PREFIX):
        return text
    hint = ""
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                keys = ", ".join(list(parsed)[:6])
                hint = f" keys=[{keys}]"
            elif isinstance(parsed, list):
                hint = f" items={len(parsed)}"
        except ValueError:
            pass
    return f"{COMPACTED_PREFIX} {name} output ({len(text)} chars{hint}): {_preview(text)}"


def compact_messages(
    messages: list[AnyMessage],
    *,
    keep_recent_tools: int = 4,
    compact_after_chars: int = 1200,
) -> list[AnyMessage]:
    """Return a compacted copy of `messages` where all but the newest `keep_recent_tools`
    oversized ToolMessages are shortened to compact breadcrumbs."""
    if compact_after_chars <= 0:
        return messages
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(tool_indices) <= keep_recent_tools:
        return messages
    keep = set(tool_indices[-keep_recent_tools:] if keep_recent_tools > 0 else [])
    changed = False
    out: list[AnyMessage] = []
    for idx, msg in enumerate(messages):
        if isinstance(msg, ToolMessage) and idx not in keep and isinstance(msg.content, str):
            compacted = compact_message_content(
                msg.name or "tool", msg.content, max_chars=compact_after_chars
            )
            if compacted != msg.content:
                out.append(msg.model_copy(update={"content": compacted}))
                changed = True
                continue
        out.append(msg)
    return out if changed else messages


class ContextCompactionMiddleware(AgentMiddleware):
    """Shrinks stale ToolMessages in `request.messages` before sending to the model, cutting
    multi-turn input tokens by avoiding repeated transmission of old web/file payloads."""

    def __init__(self, *, keep_recent_tools: int = 4, compact_after_chars: int = 1200) -> None:
        super().__init__()
        self._keep_recent_tools = keep_recent_tools
        self._compact_after_chars = compact_after_chars

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        compacted = compact_messages(
            list(request.messages),
            keep_recent_tools=self._keep_recent_tools,
            compact_after_chars=self._compact_after_chars,
        )
        if compacted is request.messages:
            return await handler(request)
        return await handler(request.override(messages=compacted))
