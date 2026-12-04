from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Any

import httpx
import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from csa.config import Settings
from csa.context import RunContext, build_context
from csa.graph.state import DesignState
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.prompts import PromptRegistry
from csa.schemas.brief import Assumption, RequirementBrief
from csa.schemas.decision import DecisionRecord, Evidence
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from tests.fakes import FakeAgentRunner
from tests.grounding.conftest import (
    RUN_PAGE,
    VENDORS,
    docs_tool,
    evidence,
    ledger,
    no_token,
    record,
)

LAUNCH = "https://cloud.google.com/products"
OSS_PAGE = "https://pypi.org/project/langgraph/"
BRIEF = RequirementBrief(
    goal="Answer HR questions",
    functional=["answer questions"],
    non_functional={"availability": "99.9%"},
    assumptions=[Assumption(text="one region", critical=False)],
    missing_critical=[],
    named_clouds=["gcp"],
    named_products=[],
    usage_volumes={"users": "500"},
)
Node = Callable[..., Any]
MakeCtx = Callable[[dict[str, list[BaseModel | Exception]]], tuple[RunContext, FakeAgentRunner]]


def stage_record(stage: str, **fields: Any) -> DecisionRecord:
    base: dict[str, Any] = {
        "id": f"{stage}-1",
        "stage": stage,
        "layer": None,
        "evidence": base_evidence(),
    }
    return record(**{**base, **fields})


def base_evidence() -> list[Evidence]:
    return [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage")]


def oss_evidence(claim: str = "license MIT") -> Evidence:
    return evidence(OSS_PAGE, "oss", claim=claim)


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def gcp_map() -> SourceMap:
    from tests.conftest import REPO_ROOT

    return SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")


@pytest.fixture
def make_ctx(s: Settings, gcp_map: SourceMap, http: httpx.AsyncClient) -> MakeCtx:
    def build(script: dict[str, list[BaseModel | Exception]]) -> tuple[RunContext, FakeAgentRunner]:
        runner = FakeAgentRunner(script)
        tools = GroundingTools(
            s,
            source_maps={"gcp": gcp_map},
            vendors=VENDORS,
            client=http,
            docs_tools=[docs_tool("[]")],
            token_provider=no_token,
        )
        ctx = build_context(
            s,
            runner=runner,
            tools=tools,
            skills=SkillRegistry(s),
            prompts=PromptRegistry(),
            source_maps={"gcp": gcp_map},
            library_for=lambda *_: [],
        )
        return ctx, runner

    return build


@pytest.fixture
def run_node(store: InMemoryStore) -> Callable[..., Any]:
    """Runs a node inside a one-node graph so `get_store()` works, with the evidence ledger
    holding the pages the fixtures cite."""

    async def run(node: Node, ctx: RunContext, **state: Any) -> dict[str, Any]:
        await ledger(store, RUN_PAGE, LAUNCH, OSS_PAGE)
        graph = StateGraph(DesignState)
        graph.add_node("n", partial(node, ctx=ctx))
        graph.add_edge(START, "n")
        graph.add_edge("n", END)
        initial = {
            "org_id": "default",
            "project_id": "p1",
            "profile": OrgProfile(),
            "brief": BRIEF,
            **state,
        }
        return dict(await graph.compile(store=store).ainvoke(initial))

    return run
