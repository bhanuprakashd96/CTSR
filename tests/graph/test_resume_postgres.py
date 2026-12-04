"""A paused run resumes after a process restart: a new checkpointer (new connection) and a new
graph pick the thread up from Postgres. The store stays in memory (no pgvector needed)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import SecretStr

from csa.config import Settings
from csa.graph import build
from csa.memory.store import make_checkpointer
from tests.graph.conftest import SchemaRunner, Stubs, first_turn

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("CSA_POSTGRES_URI"), reason="needs CSA_POSTGRES_URI"),
]


async def test_resume_after_process_restart_from_postgres(
    settings: Settings, make_ctx: Callable[..., Any], stubs: Stubs, store: InMemoryStore
) -> None:
    uri = SecretStr(os.environ["CSA_POSTGRES_URI"])
    pg = settings.model_copy(
        update={"secrets": settings.secrets.model_copy(update={"postgres_uri": uri})}
    )
    thread = {"configurable": {"thread_id": f"resume-{os.getpid()}-{id(stubs)}"}}

    first = await make_checkpointer(pg)
    graph = build.build_graph(make_ctx(SchemaRunner(), own=pg), checkpointer=first, store=store)
    paused = await graph.ainvoke(first_turn(review_gates=["framing"]), thread)
    assert paused["__interrupt__"][0].value["stage"] == "framing"
    await first.conn.close()  # type: ignore[attr-defined]

    second = await make_checkpointer(pg)
    restarted = build.build_graph(
        make_ctx(SchemaRunner(), own=pg), checkpointer=second, store=store
    )
    try:
        assert (await restarted.aget_state(thread)).next == ("review_gate_framing",)
        done = await restarted.ainvoke(Command(resume="continue"), thread)
        assert done["status"] == "draft" and done["package_path"].endswith("/v1")
    finally:
        await second.conn.close()  # type: ignore[attr-defined]
