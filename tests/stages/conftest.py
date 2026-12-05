from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Any

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from csa.config import Settings, Skills
from csa.context import RunContext, build_context
from csa.graph.state import DesignState
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.prompts import PromptRegistry
from csa.schemas.brief import Assumption, RequirementBrief, ScopeAssessment
from csa.schemas.decision import DecisionRecord, Evidence
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from csa.stages.framing import FramingOutput, framing_node, register_requirements_node
from csa.stages.gates import (
    ask_missing_facts_node,
    compliance_gate_node,
    decomposition_gate_node,
    requirement_placement_node,
    review_gate,
)
from csa.stages.intake import intake_node
from tests.conftest import REPO_ROOT
from tests.fakes import FakeAgentRunner, FakeEmbeddings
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
MakeGroundedCtx = Callable[
    [dict[str, list[BaseModel | Exception]]], tuple[RunContext, FakeAgentRunner]
]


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


def brief(**over: Any) -> RequirementBrief:
    fields: dict[str, Any] = {
        "goal": "Generate marketing video",
        "functional": ["Generate a video from a prompt"],
        "non_functional": {"latency": "p95 under 60s"},
        "assumptions": [],
        "missing_critical": [],
        "named_clouds": [],
        "named_products": [],
        "usage_volumes": {},
    }
    return RequirementBrief(**{**fields, **over})


def scope(**over: Any) -> ScopeAssessment:
    fields: dict[str, Any] = {
        "fits_one_design": True,
        "proposed_projects": [],
        "interfaces": [],
        "rationale": "one coherent design",
    }
    return ScopeAssessment(**{**fields, **over})


def framed(
    *,
    brief_over: dict[str, Any] | None = None,
    scope_over: dict[str, Any] | None = None,
    conflicts: list[str] | None = None,
) -> FramingOutput:
    return FramingOutput(
        brief=brief(**(brief_over or {})),
        scope=scope(**(scope_over or {})),
        compliance_conflicts=conflicts or [],
    )


def critical(text: str) -> Assumption:
    return Assumption(text=text, critical=True)


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})


@pytest.fixture
def make_ctx(s: Settings) -> Callable[..., RunContext]:
    skills_cfg = Skills(
        dir=str(REPO_ROOT / "skills"),
        enterprise_dir=str(REPO_ROOT / "skills" / "enterprise"),
        assignments={"framing": ("requirement-elicitation",)},
    )
    settings = s.model_copy(update={"skills": skills_cfg})

    def make(runner: FakeAgentRunner, **fields: Any) -> RunContext:
        return build_context(
            settings,
            runner=runner,
            tools=fields.pop("tools", {}),
            library_for=fields.pop("library_for", lambda *_: []),
            skills=SkillRegistry(settings),
            prompts=PromptRegistry(),
            **fields,
        )

    return make


def _reached(name: str) -> Callable[..., Any]:
    async def node(state: DesignState) -> dict[str, Any]:
        return {"stage_notes": [f"reached:{name}"]}

    return node


def build_graph(
    ctx: RunContext,
    store: InMemoryStore,
    *,
    entry: str = "intake",
    gate_stages: tuple[str, ...] = (),
    saver: InMemorySaver | None = None,
) -> Any:
    """The nodes under test wired like the real graph; downstream stages are stubs that record
    that they were reached."""
    graph = StateGraph(DesignState)
    real: dict[str, Callable[..., Any]] = {
        "intake": intake_node,
        "framing": framing_node,
        "ask_missing_facts": ask_missing_facts_node,
        "decomposition_gate": decomposition_gate_node,
        "compliance_gate": compliance_gate_node,
        "register_requirements": register_requirements_node,
        "requirement_placement": requirement_placement_node,
    }
    for name, fn in real.items():
        graph.add_node(name, partial(fn, ctx=ctx))
    for stage in gate_stages:
        graph.add_node(f"review_gate_{stage}", partial(review_gate(stage), ctx=ctx))
    stubs = ("ideation", "refine", "composer", "cost_review")
    for name in stubs:
        graph.add_node(name, _reached(name))
    graph.add_edge(START, entry)
    after_register = [f"review_gate_{s}" for s in gate_stages] + ["ideation"]
    graph.add_edge("register_requirements", after_register[0])
    for here, there in zip(after_register, after_register[1:], strict=False):
        graph.add_edge(here, there)
    for name in stubs:
        graph.add_edge(name, END)
    return graph.compile(checkpointer=saver or InMemorySaver(), store=store)


def cfg(thread: str = "t1", **configurable: Any) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread, **configurable}}


def human(text: str, **state: Any) -> dict[str, Any]:
    return {"messages": [HumanMessage(text)], **state}


def pause(result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    assert interrupts, "run did not pause"
    value: dict[str, Any] = interrupts[0].value
    return value


def framing_calls(runner: FakeAgentRunner) -> int:
    return sum(1 for c in runner.calls if c[0] == "framing")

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
def make_grounded_ctx(s: Settings, gcp_map: SourceMap, http: httpx.AsyncClient) -> MakeGroundedCtx:
    def build(script: dict[str, list[BaseModel | Exception]]) -> tuple[RunContext, FakeAgentRunner]:
        runner = FakeAgentRunner(script)
        backend = GcpBackend(
            "test-key", http, docs_tools=[docs_tool("[]")], token_provider=no_token
        )
        tools = GroundingTools(
            s,
            cloud="gcp",
            backend=backend,
            source_maps={"gcp": gcp_map},
            vendors=VENDORS,
            client=http,
        )
        ctx = build_context(
            s,
            runner=runner,
            tools={"gcp": tools},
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
