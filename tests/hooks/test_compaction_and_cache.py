from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain.agents.middleware.types import ModelRequest, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from csa.config import Settings
from csa.context import build_context
from csa.hooks.cache import ToolCacheMiddleware, truncate_tool_content
from csa.hooks.compaction import COMPACTED_PREFIX, ContextCompactionMiddleware, compact_messages
from csa.runtime.stage_cache import (
    IntermediateFilesMiddleware,
    cached_run,
    load_design_files_checkpoint,
)
from tests.fakes import ScriptedChatModel


class _DummyOut(BaseModel):
    answer: str


def test_compact_messages_keeps_recent_tools_and_shrinks_older_payloads() -> None:
    big = "documentation text " * 200
    msgs = [
        HumanMessage("Design RAG app"),
        AIMessage("Fetching doc 1"),
        ToolMessage(content=big, tool_call_id="t1", name="fetch_official_page"),
        AIMessage("Fetching doc 2"),
        ToolMessage(content=big, tool_call_id="t2", name="browse_docs"),
        AIMessage("Fetching doc 3"),
        ToolMessage(content="short ok", tool_call_id="t3", name="write_file"),
        AIMessage("Fetching doc 4"),
        ToolMessage(content=big, tool_call_id="t4", name="fetch_official_page"),
    ]
    compacted = compact_messages(msgs, keep_recent_tools=2, compact_after_chars=500)
    assert compacted[2].content.startswith(COMPACTED_PREFIX)
    assert "fetch_official_page" in compacted[2].content
    # Newer 2 tool messages (t3, t4) are kept intact
    assert compacted[6].content == "short ok"
    assert compacted[8].content == big


def _loop(turns: int, big: str) -> list[Any]:
    msgs: list[Any] = [HumanMessage("start")]
    for i in range(turns):
        msgs += [
            AIMessage(f"call {i}"),
            ToolMessage(content=big, tool_call_id=f"t{i}", name="web_search"),
        ]
    return msgs


def test_batched_compaction_never_rewrites_an_earlier_prompt() -> None:
    """Each request's compacted history differs from the previous one only at its end, except
    on the turns a whole batch is compacted, so a provider prompt cache keeps hitting."""
    big = "page text " * 300
    prompts = [
        compact_messages(_loop(n, big), keep_recent_tools=2, compact_after_chars=500, batch=3)
        for n in range(1, 12)
    ]
    rewrites = 0
    for prev, cur in zip(prompts, prompts[1:], strict=False):
        if [m.content for m in cur[: len(prev)]] != [m.content for m in prev]:
            rewrites += 1
    # 11 turns, 2 kept, 9 old results compacted in batches of 3: 3 rewrites, not 9
    assert rewrites == 3
    assert sum(str(m.content).startswith(COMPACTED_PREFIX) for m in prompts[-1]) == 9


def test_batch_holds_back_compaction_until_it_is_full() -> None:
    big = "page text " * 300
    held = compact_messages(_loop(4, big), keep_recent_tools=2, compact_after_chars=500, batch=3)
    assert not any(str(m.content).startswith(COMPACTED_PREFIX) for m in held)


def test_compaction_handles_content_block_lists() -> None:
    blocks = [{"type": "text", "text": "doc " * 500}]
    msgs = [
        HumanMessage("start"),
        ToolMessage(content=blocks, tool_call_id="t1", name="fetch_official_page"),
        ToolMessage(content="ok", tool_call_id="t2", name="write_file"),
    ]
    out = compact_messages(msgs, keep_recent_tools=1, compact_after_chars=500)
    assert isinstance(out[1].content, str) and out[1].content.startswith(COMPACTED_PREFIX)


async def test_compaction_middleware_overrides_model_request_messages() -> None:
    big = "x" * 2500
    msgs = [
        HumanMessage("start"),
        ToolMessage(content=big, tool_call_id="t1", name="fetch_official_page"),
        ToolMessage(content=big, tool_call_id="t2", name="search_gcp_docs"),
    ]
    seen_len: list[int] = []

    async def handler(req: ModelRequest[Any]) -> Any:
        seen_len.extend(len(str(m.content)) for m in req.messages if isinstance(m, ToolMessage))
        return "ok"

    mw = ContextCompactionMiddleware(keep_recent_tools=1, compact_after_chars=800)
    await mw.awrap_model_call(
        ModelRequest(model=ScriptedChatModel(script=[]), messages=msgs, tools=[]),
        handler,
    )
    assert seen_len[0] < 500
    assert seen_len[1] == 2500


def test_truncate_tool_content_trims_prose_at_a_line() -> None:
    prose = "\n".join(f"line {i} about GCP quotas" for i in range(500))
    trimmed = truncate_tool_content("fetch_official_page", prose, 500)
    assert len(trimmed) < 600
    assert "truncated" in trimmed


def test_truncate_tool_content_keeps_small_json_and_trims_large_json_validly() -> None:
    small = json.dumps({"url": "https://cloud.google.com/run", "text": "short"})
    assert truncate_tool_content("fetch_official_page", small, 500) == small

    page = {"url": "https://cloud.google.com/run", "title": "Cloud Run", "text": "q " * 10_000}
    trimmed = truncate_tool_content("fetch_official_page", json.dumps(page), 2000)
    parsed = json.loads(trimmed)
    assert len(trimmed) <= 2000
    assert parsed["url"] == page["url"] and parsed["title"] == "Cloud Run"
    assert "truncated" in parsed["text"]

    hits = {"items": [{"id": i, "snippet": "s" * 40} for i in range(500)]}
    trimmed = truncate_tool_content("search_gcp_docs", json.dumps(hits), 2000)
    parsed = json.loads(trimmed)
    assert len(trimmed) <= 2000 and parsed["items"][0]["id"] == 0
    assert parsed["truncated_items"] > 0


def test_truncate_tool_content_leaves_unlisted_tools_alone() -> None:
    big = json.dumps({"items": list(range(5000))})
    assert truncate_tool_content("gcp_price_lookup", big, 100) == big


async def test_tool_cache_caches_search_and_drawio_tools_and_truncates(
    monkeypatch: Any,
) -> None:
    store = InMemoryStore()
    monkeypatch.setattr("csa.hooks.cache.get_store", lambda: store)
    monkeypatch.setattr("csa.hooks.evidence.get_store", lambda: store)
    calls = 0

    async def handler(_req: ToolCallRequest) -> ToolMessage:
        nonlocal calls
        calls += 1
        return ToolMessage(
            content="doc line\n" * 400,
            tool_call_id="c1",
            name="search_documents",
        )

    mw = ToolCacheMiddleware(
        {"docs": 3600, "diagrams": 3600},
        clock=lambda: datetime(2026, 12, 7, tzinfo=UTC),
        max_output_chars=400,
    )
    req = ToolCallRequest(
        tool_call={
            "name": "search_documents",
            "args": {"query": "Cloud Run quotas"},
            "id": "c1",
        },
        tool=None,  # type: ignore[arg-type]
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    first = await mw.awrap_tool_call(req, handler)
    second = await mw.awrap_tool_call(req, handler)
    assert calls == 1
    assert isinstance(first, ToolMessage) and len(str(first.content)) < 500
    assert isinstance(second, ToolMessage) and second.additional_kwargs.get("cache_hit") is True


async def test_cached_run_saves_checkpoint_and_intermediate_disk_file(
    s: Settings, tmp_path: Path, monkeypatch: Any
) -> None:
    settings = s.model_copy(update={"output_dir": str(tmp_path)})
    store = InMemoryStore()
    monkeypatch.setattr("csa.runtime.stage_cache._store_or_none", lambda: store)
    monkeypatch.setattr("csa.runtime.stage_cache.get_store", lambda: store, raising=False)
    ctx = build_context(settings, runner=None)

    runs = 0

    async def compute() -> _DummyOut:
        nonlocal runs
        runs += 1
        return _DummyOut(answer="Cloud Run + AlloyDB")

    out1 = await cached_run(
        ctx,
        "finops",
        unit_key="unit_a",
        project_id="proj-1",
        org_id="default",
        system="sys",
        user="usr",
        schema=_DummyOut,
        run_fn=compute,
        enable_cross_run_cache=True,
    )
    out2 = await cached_run(
        ctx,
        "finops",
        unit_key="unit_a",
        project_id="proj-1",
        org_id="default",
        system="sys",
        user="usr",
        schema=_DummyOut,
        run_fn=compute,
        enable_cross_run_cache=True,
    )
    assert runs == 1
    assert out1 == out2
    assert (tmp_path / "proj-1" / ".intermediate" / "run-0" / "unit_a.json").is_file()


async def test_intermediate_files_middleware_recovers_decisions(
    s: Settings, tmp_path: Path, monkeypatch: Any
) -> None:
    settings = s.model_copy(update={"output_dir": str(tmp_path)})
    store = InMemoryStore()
    monkeypatch.setattr("csa.runtime.stage_cache._store_or_none", lambda: store)

    mw = IntermediateFilesMiddleware(settings)
    req = ToolCallRequest(
        tool_call={
            "name": "write_file",
            "args": {"file_path": "/decisions/R-01.json", "content": '{"id":"R-01"}'},
            "id": "w1",
        },
        tool=None,  # type: ignore[arg-type]
        state={},
        runtime=None,  # type: ignore[arg-type]
    )

    async def ok_write(_r: ToolCallRequest) -> ToolMessage:
        return ToolMessage(content="ok", tool_call_id="w1", name="write_file")

    await mw.awrap_tool_call(req, ok_write)
    loaded = await load_design_files_checkpoint(
        store, org_id="default", thread_id="local", run_seq=0
    )
    assert loaded == {"/decisions/R-01.json": '{"id":"R-01"}'}
    expected = (
        tmp_path
        / "unscoped"
        / ".intermediate"
        / "run-0"
        / "design_files"
        / "decisions"
        / "R-01.json"
    )
    assert expected.is_file()


def _call(cid: str, name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": cid, "name": name, "args": args}])


def test_compacted_result_names_the_call_that_reads_it_again() -> None:
    msgs = [
        _call("t1", "fetch_official_page", url="https://cloud.google.com/run/docs"),
        ToolMessage(content="p" * 2000, tool_call_id="t1", name="fetch_official_page"),
        _call("t2", "search_gcp_docs", query="run"),
        ToolMessage(content="q" * 2000, tool_call_id="t2", name="search_gcp_docs"),
    ]
    out = compact_messages(msgs, keep_recent_tools=1, compact_after_chars=600)
    assert 'Call fetch_official_page({"url": "https://cloud.google.com/run/docs"})' in str(
        out[1].content
    )
    assert out[3].content == "q" * 2000


def test_compact_args_shortens_only_older_tool_call_arguments() -> None:
    body = "record " * 300
    msgs = [
        _call("w1", "write_file", file_path="/decisions/a.json", content=body),
        ToolMessage(content="r" * 2000, tool_call_id="w1", name="write_file"),
        _call("w2", "write_file", file_path="/decisions/b.json", content=body),
        ToolMessage(content="ok", tool_call_id="w2", name="write_file"),
    ]
    kept = compact_messages(msgs, keep_recent_tools=1, compact_after_chars=600)
    assert kept[0].tool_calls[0]["args"]["content"] == body
    out = compact_messages(msgs, keep_recent_tools=1, compact_after_chars=600, compact_args=True)
    old = out[0].tool_calls[0]["args"]
    assert old["file_path"] == "/decisions/a.json" and old["content"].startswith(COMPACTED_PREFIX)
    assert out[2].tool_calls[0]["args"]["content"] == body
    assert msgs[0].tool_calls[0]["args"]["content"] == body


async def test_compaction_middleware_hides_listed_tools() -> None:
    from langchain_core.tools import tool

    @tool
    def ls(path: str) -> str:
        """List."""
        return path

    @tool
    def read_file(path: str) -> str:
        """Read."""
        return path

    offered: list[str] = []

    async def handler(req: ModelRequest[Any]) -> Any:
        offered.extend(t.name for t in req.tools)
        return "ok"

    mw = ContextCompactionMiddleware(hidden_tools=frozenset({"ls"}))
    await mw.awrap_model_call(
        ModelRequest(
            model=ScriptedChatModel(script=[]),
            messages=[HumanMessage("go")],
            tools=[ls, read_file, {"name": "ls", "description": "", "parameters": {}}],
        ),
        handler,
    )
    assert offered == ["read_file"]
