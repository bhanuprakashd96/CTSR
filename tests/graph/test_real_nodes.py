"""Every node is the real one; only the model runner and the design Deep Agent are fakes. The
run takes one board revision round and one human objection loop, and every runner call is
charged to the run budget the way the BudgetMiddleware charges a real model call."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config, get_store
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

from csa.config import Settings
from csa.graph import build
from csa.memory.versions import list_versions
from csa.review.board import ArbiterOutput
from csa.review.critics import make_objection
from csa.review.stakeholders import RaisedObjection, StakeholderOutput
from csa.runtime.budget import CallBudget
from csa.schemas.manifest import Ruling
from csa.stages.cost_review import CostOutput, PillarOutput
from csa.stages.feasibility import FeasibilityOutput
from csa.stages.framing import FramingOutput
from csa.stages.ideation import IdeationOutput
from csa.stages.planning import BuildCost, PlanOutput
from tests.cloud.conftest import design_files, rec
from tests.fakes import FakeDesignAgent
from tests.graph.conftest import BUILD, BUY, cfg, first_turn
from tests.stages.conftest import framed, stage_record
from tests.stages.test_cost_review import cost_out, pillars
from tests.stages.test_feasibility import output as feasibility_output
from tests.stages.test_planning import build as build_cost
from tests.stages.test_planning import plan_out

DEFAULTS: dict[type[Any], Callable[[], BaseModel]] = {
    FramingOutput: framed,
    IdeationOutput: lambda: IdeationOutput(
        approaches=[BUILD, BUY], approach_record=stage_record("ideation", chosen=BUILD.name)
    ),
    FeasibilityOutput: feasibility_output,
    CostOutput: cost_out,
    PillarOutput: pillars,
    PlanOutput: plan_out,
    BuildCost: build_cost,
}
CEILING = 120


class ChargingRunner:
    """Role-scripted outputs first, then a fitting default per schema. Each call is charged to
    the run budget like one real model call."""

    def __init__(self, budget: CallBudget, script: dict[str, list[BaseModel]]) -> None:
        self.budget = budget
        self.script = {role: list(items) for role, items in script.items()}
        self.calls: list[str] = []

    async def run(self, role: str, *, schema: type[Any], **_: Any) -> Any:
        self.calls.append(role)
        conf = get_config()["configurable"]
        await self.budget.charge(
            get_store(), "default", conf["thread_id"], conf.get("run_seq", 0), role, 0.01
        )
        if queue := self.script.get(role):
            return queue.pop(0)
        return DEFAULTS[schema]() if schema in DEFAULTS else schema()


class Designer:
    def __init__(self) -> None:
        records = [rec("cloud_design-run", "compute_model", chosen="Cloud Run")]
        self.agent = FakeDesignAgent(design_files(records))
        self.calls = 0

    def __call__(self, ctx: Any, cloud: Any, areas: Any, **_: Any) -> FakeDesignAgent:
        self.calls += 1
        return self.agent


@pytest.fixture
def ceiling_settings(settings: Settings) -> Settings:
    resilience = settings.resilience.model_copy(update={"run_model_call_ceiling": CEILING})
    return settings.model_copy(update={"resilience": resilience})


async def test_realistic_complex_fake_run_stays_under_call_ceiling(
    make_ctx: Callable[..., Any], ceiling_settings: Settings, store: InMemoryStore
) -> None:
    objection = RaisedObjection(record_id="cloud_design-run", text="Cold starts break the SLO")
    raised = make_objection("sre", objection.text, record_id=objection.record_id)
    revise = Ruling(objection_id=raised.id, outcome="revise", reasoning="min instances needed")
    script: dict[str, list[BaseModel]] = {
        "sre": [StakeholderOutput(objections=[objection])],
        "arbiter": [ArbiterOutput(rulings=[revise])],
    }
    designer = Designer()
    review = ceiling_settings.review.model_copy(update={"max_debate_rounds": 1})
    ceiling_settings = ceiling_settings.model_copy(update={"review": review})
    budget = CallBudget(ceiling_settings)
    runner = ChargingRunner(budget, script)
    ctx = make_ctx(runner, own=ceiling_settings, budget=budget, design_agent_factory=designer)
    graph = build.build_graph(ctx, checkpointer=InMemorySaver(), store=store)

    paused = await graph.ainvoke(first_turn(external_review=True), cfg())
    assert paused["__interrupt__"][0].value["type"] == "external_stakeholder_review"
    human = {"decision": "object", "items": [{"record_id": "cloud_design-run", "text": "Too slow"}]}
    paused = await graph.ainvoke(Command(resume=human), cfg())
    [rebuttal] = paused["__interrupt__"][0].value["rebuttals"]
    paused = await graph.ainvoke(
        Command(resume={"decision": "reject_rebuttal", "ids": [rebuttal["objection_id"]]}), cfg()
    )
    done = await graph.ainvoke(Command(resume={"decision": "approve"}), cfg())

    assert done.get("error") is None and done["status"] == "final"
    assert Path(done["package_path"], "design.md").is_file()
    assert designer.calls >= 3  # first design, board revision, human-objection revision
    spend = await ctx.budget.summary(store, "default", "t1", done["run_seq"])
    assert spend["calls"] == len(runner.calls) < CEILING
    [v1] = await list_versions(store, "default", done["project_id"])
    assert v1.status == "final"
