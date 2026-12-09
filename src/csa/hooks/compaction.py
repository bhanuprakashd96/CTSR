"""Outbound context compaction middleware: trims stale bulky ToolMessages, and optionally the
bulky arguments of older tool calls, per model request, and hides unused tools."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage

from csa.config import Cache

COMPACTED_PREFIX = "[compacted"
MAX_REREAD_CHARS = 400


def _preview(text: str, limit: int = 240) -> str:
    single = " ".join(text.split())
    return f"{single[:limit]}..." if len(single) > limit else single


def compact_message_content(
    name: str, text: str, *, max_chars: int, reread: str | None = None
) -> str:
    """Compact an older ToolMessage body to a short traceable summary without losing the tool
    name, status hint, or opening context. `reread` is the call that fetches it again."""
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
    again = f" Call {reread} to read it again." if reread else ""
    return f"{COMPACTED_PREFIX} {name} output ({len(text)} chars{hint}): {_preview(text)}{again}"


def _reread(call: ToolCall | None) -> str | None:
    """The tool call as `name({args})`, when short enough to repeat; research tools serve the
    repeat from the tool cache."""
    if call is None:
        return None
    text = f"{call['name']}({json.dumps(call['args'], sort_keys=True, default=str)})"
    return text if len(text) <= MAX_REREAD_CHARS else None


def _compact_args(message: AIMessage, max_chars: int) -> AIMessage:
    """`message` with every string argument of its tool calls longer than `max_chars`
    replaced by a note: the file it wrote, or the task it sent, keeps the full text."""
    calls = [
        {
            **call,
            "args": {
                k: f"{COMPACTED_PREFIX} {len(v)} chars; the file or task it was sent to keeps it]"
                if isinstance(v, str) and len(v) > max_chars
                else v
                for k, v in call["args"].items()
            },
        }
        for call in message.tool_calls
    ]
    if calls == message.tool_calls:
        return message
    return message.model_copy(update={"tool_calls": calls})


def _text(content: Any) -> str:
    """A ToolMessage body as text: the string itself, or its text blocks joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b if isinstance(b, str) else str(b.get("text", "")) if isinstance(b, dict) else ""
            for b in content
        )
    return str(content)


def compact_messages(
    messages: list[AnyMessage],
    *,
    keep_recent_tools: int = 4,
    compact_after_chars: int = 1200,
    batch: int = 1,
    compact_args: bool = False,
) -> list[AnyMessage]:
    """Return a compacted copy of `messages` where oversized ToolMessages older than the newest
    `keep_recent_tools` are shortened to compact breadcrumbs, oldest first, `batch` at a time.
    Each breadcrumb names the call that reads it again. With `compact_args`, oversized string
    arguments of the tool calls before the last compacted result are shortened too.
    Compacting whole batches keeps each request's history a prefix of the next one between
    batches, so a provider prompt cache keeps hitting; `batch=1` compacts every one at once."""
    if compact_after_chars <= 0:
        return messages
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    older = tool_indices[:-keep_recent_tools] if keep_recent_tools > 0 else tool_indices
    due = [
        i
        for i in older
        if len(text := _text(messages[i].content)) > compact_after_chars
        and not text.startswith(COMPACTED_PREFIX)
    ]
    due = due[: len(due) // max(batch, 1) * max(batch, 1)]
    if not due:
        return messages
    calls = {
        c["id"]: c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls if c["id"]
    }
    out = list(messages)
    for i in due:
        msg = messages[i]
        text = compact_message_content(
            msg.name or "tool",
            _text(msg.content),
            max_chars=compact_after_chars,
            reread=_reread(calls.get(getattr(msg, "tool_call_id", ""))),
        )
        out[i] = msg.model_copy(update={"content": text})
    if compact_args:
        for j in range(due[-1]):
            prior = out[j]
            if isinstance(prior, AIMessage):
                out[j] = _compact_args(prior, compact_after_chars)
    return out


def _tool_name(tool: Any) -> str:
    return str(tool.get("name", "")) if isinstance(tool, dict) else str(getattr(tool, "name", ""))


class ContextCompactionMiddleware(AgentMiddleware):
    """Shrinks stale ToolMessages in `request.messages` before sending to the model, cutting
    multi-turn input tokens by avoiding repeated transmission of old web/file payloads, and
    leaves `hidden_tools` out of the tools the model is offered."""

    def __init__(
        self,
        *,
        keep_recent_tools: int = 4,
        compact_after_chars: int = 1200,
        batch: int = 1,
        compact_args: bool = False,
        hidden_tools: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__()
        self._keep_recent_tools = keep_recent_tools
        self._compact_after_chars = compact_after_chars
        self._batch = batch
        self._compact_args = compact_args
        self._hidden_tools = hidden_tools

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        compacted = compact_messages(
            request.messages,
            keep_recent_tools=self._keep_recent_tools,
            compact_after_chars=self._compact_after_chars,
            batch=self._batch,
            compact_args=self._compact_args,
        )
        tools = [t for t in request.tools if _tool_name(t) not in self._hidden_tools]
        if compacted is request.messages and len(tools) == len(request.tools):
            return await handler(request)
        return await handler(request.override(messages=compacted, tools=tools))


def compaction_for(cache: Cache) -> ContextCompactionMiddleware:
    """The compaction middleware the `cache` settings describe."""
    return ContextCompactionMiddleware(
        keep_recent_tools=cache.compact_keep_recent_tools,
        compact_after_chars=cache.compact_message_chars,
        batch=cache.compact_batch,
        compact_args=cache.compact_tool_args,
        hidden_tools=frozenset(cache.hidden_tools),
    )
