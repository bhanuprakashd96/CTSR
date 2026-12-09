from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

from csa.config import Settings
from csa.context import RunContext, build_context
from csa.graph.state import DesignState
from csa.grounding.source_map import SourceMap, load_source_maps
from csa.prompts import PromptRegistry
from csa.requirements.model import Requirement
from csa.review.board import review_board_node
from csa.review.external import external_rebut_node, external_review_node
from csa.schemas.decision import DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.manifest import Objection
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import NOW, record
from tests.stages.conftest import BRIEF

Script = dict[str, list[BaseModel | Callable[[str], BaseModel]]]


class ReviewRunner:
    """AgentRunner double for the review board: `script` maps role -> queue of outputs (or
    callables of the user prompt); a role with nothing scripted gets the schema's empty default.
    Every call is recorded as (role, system, user)."""

    def __init__(self, script: Script | None = None) -> None:
        self._script = {role: list(items) for role, items in (script or {}).items()}
        self.calls: list[tuple[str, str, str]] = []

    async def run(
        self,
        role: str,
        *,
        system: str,
        user: str,
        schema: type[Any],
        tools: Sequence[Any] = (),
        messages: Any = None,
        tier: str = "reasoning",
    ) -> Any:
        self.calls.append((role, system, user))
        queue = self._script.get(role)
        if queue:
            item = queue.pop(0)
            return item(user) if callable(item) else item
        return schema()

    def roles(self) -> list[str]:
        return [c[0] for c in self.calls]


def rec(rid: str, layer: str | None = "compute_model", **kw: Any) -> DecisionRecord:
    return record(**{"id": rid, "stage": "cloud_design", "layer": layer, **kw})


def req(rid: str = "REQ-1") -> Requirement:
    return Requirement(
        id=rid, text="t", kind="functional", status="active", project_id="p1", history=[]
    )


def design(*records: DecisionRecord, **kw: Any) -> CloudDesign:
    return CloudDesign(cloud="gcp", records=list(records or [rec("r1")]), **kw)


def human_objection(oid: str = "human:1", record_id: str | None = "r1", **kw: Any) -> Objection:
    fields: dict[str, Any] = {
        "id": oid,
        "raised_by": "external_human",
        "record_id": record_id,
        "text": "Cloud Run cold starts are unacceptable for us",
        "evidence": [],
        "is_human": True,
    }
    return Objection(**{**fields, **kw})


@pytest.fixture
def gcp_map() -> SourceMap:
    return SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


MakeCtx = Callable[..., RunContext]


@pytest.fixture
def source_maps() -> dict[str, SourceMap]:
    return load_source_maps(REPO_ROOT / "config" / "sources")


@pytest.fixture
def make_ctx(s: Settings, gcp_map: SourceMap, monkeypatch: pytest.MonkeyPatch) -> MakeCtx:
    """Contexts with three board and external rounds (the deep-mode loop the tests exercise)."""
    monkeypatch.chdir(REPO_ROOT)
    rounds = {"max_debate_rounds": 3, "max_external_rounds": 3}
    s = s.model_copy(update={"review": s.review.model_copy(update=rounds)})

    def make(runner: ReviewRunner | None = None, **fields: Any) -> RunContext:
        base: dict[str, Any] = {
            "tools": None,
            "prompts": PromptRegistry(),
            "skills": SkillRegistry(s),
            "source_maps": {"gcp": gcp_map},
            "library_for": lambda *_: [],
            "critics": [],
        }
        return build_context(s, runner=runner or ReviewRunner(), **{**base, **fields})

    return make


def base_state(**over: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "org_id": "default",
        "project_id": "p1",
        "profile": OrgProfile(),
        "brief": BRIEF,
        "design": design(),
        "requirements": [req()],
        "debate_round": 0,
        "external_round": 0,
        "external_review": True,
        "accepted_risks": [],
        "signoffs": [],
        "human_objections": [],
    }
    return {**state, **over}


class Trail:
    """Names of the stub nodes reached, in order."""

    def __init__(self) -> None:
        self.reached: list[str] = []


def review_graph(
    ctx: RunContext,
    store: InMemoryStore,
    trail: Trail,
    *,
    redesign: Callable[[DesignState], dict[str, Any]] | None = None,
) -> Any:
    """review_board -> external_rebut/external_review -> planning, with a stub design stage
    that goes straight back to the board (applying `redesign` to the state)."""

    async def cloud_design(state: DesignState) -> Command[Any]:
        trail.reached.append("cloud_design")
        update = {"rerun_areas": None, **(redesign(state) if redesign else {})}
        return Command(goto="review_board", update=update)

    async def planning(state: DesignState) -> dict[str, Any]:
        trail.reached.append("planning")
        return {}

    graph = StateGraph(DesignState)
    graph.add_node("review_board", partial(review_board_node, ctx=ctx))
    graph.add_node("external_rebut", partial(external_rebut_node, ctx=ctx))
    graph.add_node("external_review", partial(external_review_node, ctx=ctx))
    graph.add_node("cloud_design", cloud_design)
    graph.add_node("planning", planning)
    graph.add_edge(START, "review_board")
    graph.add_edge("planning", END)
    return graph.compile(checkpointer=InMemorySaver(), store=store)


async def in_graph(store: InMemoryStore, fn: Callable[[DesignState], Any], **state: Any) -> Any:
    """Await `fn(state)` inside a one-node graph, so `get_store()` works; returns its result."""
    seen: list[Any] = []

    async def node(s: DesignState) -> dict[str, Any]:
        seen.append(await fn(s))
        return {}

    graph = StateGraph(DesignState)
    graph.add_node("n", node)
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    await graph.compile(store=store).ainvoke(base_state(**state))
    return seen[0]


def cfg(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def pause(result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    assert interrupts, "run did not pause"
    value: dict[str, Any] = interrupts[0].value
    return value


__all__ = ["NOW"]
