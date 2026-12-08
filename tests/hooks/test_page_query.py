from __future__ import annotations

import json
from typing import Any

from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore

from csa.grounding.tools import PageQuery
from csa.hooks.page_query import PAGE_QUERY_KEY, PageQueryMiddleware, infer_query
from tests.fakes import tool_call
from tests.hooks.conftest import DONE, run_agent, tool_messages

PAGE = "https://cloud.google.com/run/docs/quotas"


def _request(args: dict[str, Any], messages: list[Any], name: str = "fetch_official_page") -> Any:
    return ToolCallRequest(
        tool_call={"name": name, "args": args, "id": "c1"},
        tool=None,  # type: ignore[arg-type]
        state={"messages": messages},
        runtime=None,  # type: ignore[arg-type]
    )


def _search(query: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": query}, "id": "s1"}])


async def _run(request: Any, content: str = '{"passages": [{"offset": 0, "text": "x"}]}') -> Any:
    seen: list[dict[str, Any]] = []

    async def handler(req: Any) -> ToolMessage:
        seen.append(req.tool_call["args"])
        return ToolMessage(content=content, tool_call_id="c1", name=req.tool_call["name"])

    result = await PageQueryMiddleware().awrap_tool_call(request, handler)
    return seen[0], result


def test_infer_query_prefers_the_latest_search_then_the_task_then_the_url() -> None:
    task = HumanMessage("Design the compute layer for a RAG app")
    msgs = [task, _search("cloud run pricing"), _search("cloud run request timeout")]
    assert infer_query(msgs, PAGE) == "cloud run request timeout"
    assert infer_query([task], PAGE) == "Design the compute layer for a RAG app"
    assert infer_query([], PAGE) == "run docs quotas"


async def test_fills_a_missing_query_before_the_tool_runs_and_tags_the_result() -> None:
    args, result = await _run(_request({"url": PAGE}, [_search("cloud run request timeout")]))
    assert args == {"url": PAGE, "query": "cloud run request timeout"}
    assert result.additional_kwargs[PAGE_QUERY_KEY] == {
        "query": "cloud run request timeout",
        "inferred": True,
        "matched": True,
    }


async def test_replaces_a_too_short_query_and_keeps_a_good_one() -> None:
    args, _ = await _run(_request({"url": PAGE, "query": " "}, [_search("vpc limits")]))
    assert args["query"] == "vpc limits"
    args, result = await _run(_request({"url": PAGE, "query": "max instances"}, []))
    assert args["query"] == "max instances"
    assert result.additional_kwargs[PAGE_QUERY_KEY]["inferred"] is False


async def test_reports_a_fallback_to_page_text_as_unmatched() -> None:
    fallback = json.dumps({"text": "page head", "query_matched": False})
    _, result = await _run(_request({"url": PAGE, "query": "zzz qqq"}, []), fallback)
    assert result.additional_kwargs[PAGE_QUERY_KEY]["matched"] is False


async def test_leaves_other_tools_untouched() -> None:
    args, result = await _run(_request({"query": "q"}, [], name="web_search"), "[]")
    assert args == {"query": "q"} and PAGE_QUERY_KEY not in result.additional_kwargs


async def fetch_official_page(url: str, query: PageQuery) -> str:
    return json.dumps({"passages": [{"offset": 0, "text": f"answer for {query}"}]})


async def web_search(query: str) -> str:
    return "[]"


async def test_agent_fetch_without_a_query_passes_validation_with_the_inferred_one() -> None:
    tools = [
        StructuredTool.from_function(coroutine=f, name=f.__name__, description=f.__name__)
        for f in (web_search, fetch_official_page)
    ]
    script = [
        _search("cloud run request timeout"),
        tool_call("fetch_official_page", {"url": PAGE}, "c2"),
        DONE,
    ]
    messages = await run_agent(InMemoryStore(), tools, [PageQueryMiddleware()], script)
    [fetched] = [m for m in tool_messages(messages) if m.name == "fetch_official_page"]
    assert fetched.status != "error"
    assert "answer for cloud run request timeout" in str(fetched.content)
