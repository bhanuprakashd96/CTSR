from __future__ import annotations

from typing import Any

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.graph import build
from csa.hooks.audit import AuditMiddleware
from csa.program.service import ProgramService
from csa.review.critics import CRITICS
from csa.runtime.runner import LangChainAgentRunner
from csa.schemas.profile import OrgProfile
from tests.conftest import REPO_ROOT


class NoTools:
    docs_map = None

    @classmethod
    async def create_all(cls, *_: Any, **__: Any) -> dict[str, NoTools]:
        return {"gcp": cls()}


@pytest.fixture
def production(monkeypatch: pytest.MonkeyPatch, s: Settings) -> Settings:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(build, "GroundingTools", NoTools)
    monkeypatch.setattr(build, "load_settings", lambda: s)
    return s


async def test_production_context_wires_hooks_critics_and_refine_summarisation(
    production: Settings,
) -> None:
    ctx = await build.production_context(production)
    assert isinstance(ctx.runner, LangChainAgentRunner) and isinstance(ctx.tools["gcp"], NoTools)
    assert ctx.critics == list(CRITICS)
    assert isinstance(ctx.programs, ProgramService) and ctx.programs.org_id == production.org_id
    refine = ctx.runner._middleware_factory("refine")
    framing = ctx.runner._middleware_factory("framing")
    assert isinstance(refine[0], AuditMiddleware)
    assert isinstance(refine[-1], SummarizationMiddleware)
    assert not any(isinstance(m, SummarizationMiddleware) for m in framing)
    assert await ctx.library_for(InMemoryStore(), OrgProfile(), "default")


async def test_make_graph_compiles_every_node_for_the_platform(production: Settings) -> None:
    graph = await build.make_graph()
    nodes = set(graph.get_graph().nodes)
    assert set(build.NODES) | {f"review_gate_{s}" for s in build.GATED_STAGES} <= nodes
    assert graph.checkpointer is None and graph.store is None


async def test_graph_has_cloud_design_and_no_cloud_design(production: Settings) -> None:
    nodes = set((await build.make_graph()).get_graph().nodes)
    assert "cloud_design" in nodes and "gcp_design" not in nodes


async def test_make_graph_reuses_cached_graph_for_identical_config(
    production: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build, "_GRAPH_CACHE", None)
    calls = 0
    real_ctx = build.production_context

    async def tracked_ctx(settings: Settings) -> Any:
        nonlocal calls
        calls += 1
        return await real_ctx(settings)

    monkeypatch.setattr(build, "production_context", tracked_ctx)
    g1 = await build.make_graph()
    g2 = await build.make_graph()
    assert g1 is g2 and calls == 1
