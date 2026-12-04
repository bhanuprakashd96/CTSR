from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from tests.fakes import ScriptedChatModel

DONE = AIMessage(content="done")
PAGE = "https://cloud.google.com/run/docs"


def config(project_id: str = "p1", thread_id: str = "t1", role: str = "ciso") -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": thread_id,
            "org_id": "default",
            "project_id": project_id,
            "run_seq": 1,
            "role": role,
        }
    }


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


class Calls:
    """Counts real executions of the stub tools."""

    def __init__(self) -> None:
        self.fetch = 0
        self.write = 0


@pytest.fixture
def calls() -> Calls:
    return Calls()


@pytest.fixture
def tools(calls: Calls) -> list[BaseTool]:
    @tool
    def fetch_official_page(url: str) -> str:
        """Fetch an official page."""
        calls.fetch += 1
        return f"page body of {url}"

    @tool
    def write_file(path: str, content: str) -> str:
        """Write a file."""
        calls.write += 1
        return "written"

    @tool(response_format="content_and_artifact")
    def gcp_price_lookup(sku: str) -> tuple[str, dict[str, float]]:
        """Look up a price (paid)."""
        return f'{{"source_url": "{PAGE}", "sku": "{sku}"}}', {"cost_usd": 0.05}

    return [fetch_official_page, write_file, gcp_price_lookup]


@pytest.fixture
def store() -> BaseStore:
    return InMemoryStore()


@pytest.fixture
def clock() -> Clock:
    return Clock()


async def run_agent(
    store: BaseStore,
    tools: list[BaseTool],
    middleware: list[AgentMiddleware],
    script: list[AIMessage],
    cfg: dict[str, Any] | None = None,
) -> list[Any]:
    agent = create_agent(
        model=ScriptedChatModel(script=list(script)),
        tools=tools,
        middleware=middleware,
        store=store,
    )
    out = await agent.ainvoke({"messages": [HumanMessage("go")]}, config=cfg or config())
    return list(out["messages"])


def tool_messages(messages: list[Any]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


async def values(store: BaseStore, *namespace: str) -> list[dict[str, Any]]:
    return [i.value for i in await store.asearch(namespace, limit=100)]
