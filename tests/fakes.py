"""Shared test doubles: scripted agent runner, design agent and chat model."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import BaseModel


class FakeAgentRunner:
    """AgentRunner double. `script` maps role -> queue of outputs; an Exception in the queue is
    raised. Every call is recorded as (role, system, user, schema, tool_names)."""

    def __init__(self, script: dict[str, list[BaseModel | Exception]]) -> None:
        self._script = {role: list(items) for role, items in script.items()}
        self.calls: list[tuple[str, str, str, type[BaseModel], list[str]]] = []

    async def run(
        self,
        role: str,
        *,
        system: str,
        user: str,
        schema: type[Any],
        tools: Sequence[BaseTool] = (),
        messages: list[AnyMessage] | None = None,
        tier: str = "reasoning",
    ) -> Any:
        self.calls.append((role, system, user, schema, [t.name for t in tools]))
        queue = self._script.get(role)
        if not queue:
            raise AssertionError(f"FakeAgentRunner: no scripted output left for role {role!r}")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeDesignAgent:
    """Deep Agent double: `ainvoke` returns the canned virtual files."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = dict(files)
        self.inputs: list[Any] = []

    async def ainvoke(self, input: Any, config: Any = None, **_: Any) -> dict[str, Any]:
        self.inputs.append(input)
        return {"messages": [], "files": dict(self.files)}


class ScriptedChatModel(BaseChatModel):
    """Chat model that replays `script` one entry per model request (an Exception entry is
    raised); `requests` counts every transport call."""

    script: list[Any]
    requests: int = 0
    last_prompt: str = ""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> ScriptedChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        self.requests += 1
        self.last_prompt = str(messages[-1].content) if messages else ""
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return ChatResult(generations=[ChatGeneration(message=item)])


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class FakeEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: texts sharing words are close (no numpy needed)."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for word in text.lower().split():
            vec[zlib.crc32(word.encode()) % self.dims] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]
