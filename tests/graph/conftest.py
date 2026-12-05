"""Graph-level fixtures: the real graph from `build_graph`, with the model-heavy stages
(ideation, feasibility, design, cost, board, planning) replaced by recording stubs. Intake,
refine, framing, the pause nodes, external review and the composer are the real nodes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

from csa.config import Settings, Skills
from csa.context import RunContext, build_context
from csa.graph import build
from csa.graph.routing import STAGES
from csa.graph.state import DesignState, effective_profile
from csa.grounding.fetch import FetchedPage
from csa.grounding.source_map import SourceMap
from csa.memory.store import NS
from csa.prompts import PromptRegistry
from csa.runtime.budget import CallBudget
from csa.schemas.brief import Approach
from csa.schemas.decision import DecisionRecord
from csa.schemas.design import CloudDesign, CostEstimate
from csa.skills.registry import SkillRegistry
from csa.stages.framing import FramingOutput
from tests.conftest import REPO_ROOT
from tests.fakes import FakeEmbeddings
from tests.grounding.conftest import NOW, evidence, record
from tests.stages.conftest import framed, stage_record

RUN = "cloud_design-run"
SQL = "cloud_design-sql"
SQL_PAGE = "https://cloud.google.com/sql/docs"
EXECUTED = {"intake", "refine", *STAGES}
BUILD = Approach(name="Custom agent", summary="build it", kind="build")
BUY = Approach(name="HR SaaS", summary="buy it", kind="buy")


class SchemaRunner:
    """AgentRunner double: `script` maps role -> queue of outputs (an Exception is raised);
    with nothing scripted, a framing call gets a fitting brief and any other schema its empty
    default. Every call is recorded as (role, schema), and its user prompt in `users`."""

    def __init__(self, script: dict[str, list[BaseModel | Exception]] | None = None) -> None:
        self.script = {role: list(items) for role, items in (script or {}).items()}
        self.calls: list[tuple[str, type[Any]]] = []
        self.users: list[str] = []

    async def run(self, role: str, *, schema: type[Any], **kwargs: Any) -> Any:
        self.calls.append((role, schema))
        self.users.append(kwargs.get("user", ""))
        queue = self.script.get(role)
        if queue:
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return framed() if schema is FramingOutput else schema()

    def roles(self) -> list[str]:
        return [role for role, _ in self.calls]


class FakeTools:
    """Grounding tools for re-validation: every re-read page restates the claim."""

    def __init__(self) -> None:
        self.refetched: list[str] = []

    async def refetch(self, url: str) -> FetchedPage:
        self.refetched.append(url)
        return FetchedPage(url=url, text="c", sha256="new", retrieved_at=NOW + timedelta(days=60))

    credentialed_hosts: frozenset[str] = frozenset()

    def docs_guide_changed_at(self, url: str) -> None:
        return None

    async def catalog_models(self, model: str | None = None) -> list[Any]:
        return []

    def as_langchain_tools(self, role: str) -> list[Any]:
        return []

    def __contains__(self, name: object) -> bool:
        return False


def run_record(**over: Any) -> DecisionRecord:
    return record(**{"id": RUN, "stage": "cloud_design", "requirement_ids": ["R-1"], **over})


def sql_record(**over: Any) -> DecisionRecord:
    fields: dict[str, Any] = {
        "id": SQL,
        "stage": "cloud_design",
        "layer": "operational_db",
        "chosen": "Cloud SQL for PostgreSQL",
        "evidence": [evidence(SQL_PAGE)],
        "requirement_ids": ["R-1"],
    }
    return record(**{**fields, **over})


def estimate() -> CostEstimate:
    return CostEstimate(
        list_price_monthly_usd={"low": 500.0, "expected": 1000.0, "peak": 2000.0},
        by_record={
            RUN: {"low": 450.0, "expected": 900.0, "peak": 1800.0},
            SQL: {"low": 50.0, "expected": 100.0, "peak": 200.0},
        },
        evidence=[],
    )


@dataclass
class Stubs:
    """Recording stand-ins for the model-heavy stages. `design_calls` holds what each design run
    saw: its rerun areas and the effective budget; `board_saw` each board run's review states."""

    ideation_choice: Approach = BUILD
    design_records: Callable[[], list[DecisionRecord]] = lambda: [run_record(), sql_record()]
    design_calls: list[dict[str, Any]] = field(default_factory=list)
    board_saw: list[list[str]] = field(default_factory=list)

    async def ideation(self, state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        stop = self.ideation_choice.kind != "build"
        chosen = stage_record("ideation", chosen=self.ideation_choice.name)
        return {
            "approaches": [BUILD, BUY],
            "approach_record": chosen,
            "stop_after_ideation": stop,
        }

    async def feasibility(self, state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        return {"complexity": "moderate", "feasibility_records": []}

    async def cloud_design(self, state: DesignState, *, ctx: RunContext) -> Command[Any]:
        self.design_calls.append(
            {
                "areas": state.get("rerun_areas"),
                "budget": effective_profile(state).budget_monthly_usd,
            }
        )
        design = CloudDesign(cloud="gcp", records=self.design_records())
        update = {"design": design, "rerun_areas": None, "start_stage": None}
        return Command(goto="cost_review", update=update)

    async def cost_review(self, state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        return {"cost": estimate(), "budget_conflict": None}

    async def review_board(self, state: DesignState, *, ctx: RunContext) -> Command[Any]:
        design = state["design"]
        self.board_saw.append([r.review_status for r in design.records])
        passed = [r.model_copy(update={"review_status": "passed"}) for r in design.records]
        update = {"design": design.model_copy(update={"records": passed}), "board_settled": True}
        return Command(goto="external_review", update=update)

    async def planning(self, state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        return {}


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> Stubs:
    found = Stubs()
    for name in ("ideation", "feasibility", "cloud_design", "cost_review", "review_board"):
        monkeypatch.setitem(build.NODES, name, getattr(found, name))
    monkeypatch.setitem(build.NODES, "planning", found.planning)
    return found


@pytest.fixture
def settings(s: Settings, tmp_path: Path) -> Settings:
    skills = Skills(
        dir=str(REPO_ROOT / "skills"),
        enterprise_dir=str(REPO_ROOT / "skills" / "enterprise"),
        assignments={"framing": ("requirement-elicitation",)},
    )
    return s.model_copy(update={"skills": skills, "output_dir": str(tmp_path / "out")})


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})


MakeCtx = Callable[..., RunContext]


@pytest.fixture
def make_ctx(settings: Settings) -> MakeCtx:
    gcp = SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")

    def make(runner: Any, *, own: Settings | None = None, **fields: Any) -> RunContext:
        own = own or settings
        base: dict[str, Any] = {
            "tools": {"gcp": FakeTools()},
            "library_for": lambda *_: [],
            "skills": SkillRegistry(own),
            "prompts": PromptRegistry(),
            "source_maps": {"gcp": gcp},
            "critics": [],
        }
        budget = fields.pop("budget", None) or CallBudget(own)
        return build_context(own, runner=runner, budget=budget, **{**base, **fields})

    return make


@pytest.fixture
def graph_for(make_ctx: MakeCtx, store: InMemoryStore) -> Callable[..., Any]:
    def make(runner: Any, saver: InMemorySaver | None = None, **fields: Any) -> Any:
        ctx = make_ctx(runner, **fields)
        return build.build_graph(ctx, checkpointer=saver or InMemorySaver(), store=store)

    return make


def cfg(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def first_turn(text: str = "Build an HR question bot", **state: Any) -> dict[str, Any]:
    return {"messages": [HumanMessage(text)], "external_review": False, **state}


def turn(text: str) -> dict[str, Any]:
    return {"messages": [HumanMessage(text)]}


async def executed(graph: Any, value: Any, thread: str = "t1") -> list[str]:
    """Names of the stage nodes that ran (review gates and pause nodes excluded)."""
    seen: list[str] = []
    async for chunk in graph.astream(value, cfg(thread), stream_mode="updates"):
        seen += [name for name in chunk if name in EXECUTED]
    return seen


async def put_profile(store: InMemoryStore, **profile: Any) -> None:
    await store.aput(NS.profile("default"), "current", profile)


def last_text(state: dict[str, Any]) -> str:
    return str(state["messages"][-1].text)


def notes_of(state: dict[str, Any], prefix: str) -> Sequence[str]:
    return [n for n in state.get("stage_notes", []) if n.startswith(prefix)]
