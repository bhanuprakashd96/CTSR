"""The synthesis pipeline end to end: every node is real, only the model runner is a fake that
charges the run budget per call like a real model call. A clean run fits the 15-call target and
a run with one board revision fits the 20-call ceiling, and no call is given tools."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config, get_store
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from csa.cloud.pack import FETCH_TOOL
from csa.cloud.synthesis import ArtefactsOutput, SynthesisOutput
from csa.config import Settings
from csa.graph import build
from csa.review.board import BoardOutput, RuledObjection, SeatReview
from csa.runtime.budget import CallBudget
from csa.schemas.outline import ArchitectureOutline, OutlineComponent
from csa.stages.cost_review import CostOutput
from csa.stages.feasibility import FeasibilityOutput
from csa.stages.ideation import IdeationOutput
from tests.cloud.conftest import design_files, rec
from tests.graph.conftest import BUILD, BUY, FakeTools, cfg, first_turn
from tests.graph.test_real_nodes import DEFAULTS
from tests.grounding.conftest import evidence
from tests.stages.conftest import LAUNCH, stage_record
from tests.stages.test_cost_review import line

RUN_ID = "cloud_design-run"
ARCHITECTURE = "https://cloud.google.com/architecture"
TARGET, CEILING = 15, 20
BATCHES = {
    "platform": ("foundation", "identity_access", "edge", "compute_infra", "integration",
                 "security_compliance"),
    "data_ai": ("data", "ai_platform", "ai_governance"),
    "operations": ("non_functional_targets", "delivery", "quality", "output", "operations",
                   "resilience"),
}  # fmt: skip
OUTLINE = ArchitectureOutline(
    components=[
        OutlineComponent(
            name="api", service="Cloud Run", area="compute_model", product="run", query="limits"
        )
    ],
    integration_style="sync",
)


def _pre_design(stage: str, **fields: Any) -> Any:
    """A pre-design record citing only pages of the pre-design pack."""
    cited = [evidence(ARCHITECTURE), evidence(LAUNCH, "launch_stage")]
    return stage_record(stage, evidence=cited, **fields)


CLEAN: dict[type[Any], Callable[[], BaseModel]] = {
    IdeationOutput: lambda: IdeationOutput(
        approaches=[BUILD, BUY], approach_record=_pre_design("ideation", chosen=BUILD.name)
    ),
    FeasibilityOutput: lambda: FeasibilityOutput(
        complexity="moderate",
        records=[_pre_design("feasibility", id="feasibility-complexity", chosen="moderate")],
    ),
    CostOutput: lambda: CostOutput(lines=[line(RUN_ID, 600.0)]),
}


def _artefacts() -> ArtefactsOutput:
    files = {k: json.loads(v) for k, v in design_files([rec(RUN_ID, "compute_model")]).items()}
    return ArtefactsOutput(
        fmea=files["/fmea.json"],
        threats=files["/threats.json"],
        data_classes=files["/data_classes.json"],
        edge_cases=files["/edge_cases.json"],
        resilience_tests=files["/resilience_tests.json"],
    )


def _records(user: str) -> SynthesisOutput:
    areas = user.split("## Your areas\n", 1)[1].split("\n", 1)[0]
    ids = re.findall(r"^- (\S+): ", user.split("## Requirement ids\n", 1)[1], re.M)[:1]
    run = rec(RUN_ID, "compute_model", chosen="Cloud Run", requirement_ids=ids)
    skipped = [
        {"id": f"skip-{a}", "layer": a, "not_needed": True, "why": "not in scope",
         "question": f"which {a}?", "chosen": "none", "provider": "gcp", "requirement_ids": ids,
         "alternatives": [], "flips_when": "scope grows", "how": "-", "who": "-", "evidence": []}
        for a in areas.split(", ") if a != "compute_model"
    ]  # fmt: skip
    return SynthesisOutput(records=([run] if "compute_model" in areas else []) + skipped)


class PageTool:
    """`fetch_official_page`: every URL reads as a page that states its own address."""

    def __init__(self) -> None:
        self.read: list[str] = []

    async def ainvoke(self, args: dict[str, str]) -> str:
        self.read.append(args["url"])
        text = f"Official page {args['url']}."
        return json.dumps({"url": args["url"], "sha256": "x", "passages": [{"text": text}]})


class Pages(FakeTools):
    def __init__(self) -> None:
        super().__init__()
        self.page = PageTool()

    def __contains__(self, name: object) -> bool:
        return name == FETCH_TOOL

    def __getitem__(self, name: str) -> PageTool:
        return self.page


class BudgetRunner:
    """Scripted outputs per schema first, then a fitting default; each call is charged."""

    def __init__(self, budget: CallBudget, script: dict[type[Any], list[BaseModel]]) -> None:
        self.budget = budget
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, str]] = []
        self.tools_given: list[str] = []

    async def run(self, role: str, *, schema: type[Any], **kw: Any) -> Any:
        self.calls.append((role, schema.__name__))
        if kw.get("tools"):
            self.tools_given.append(role)
        conf = get_config()["configurable"]
        await self.budget.charge(
            get_store(), "default", conf["thread_id"], conf.get("run_seq", 0), role, 0.01
        )
        if queue := self.script.get(schema):
            return queue.pop(0)
        if schema is SynthesisOutput:
            return _records(kw.get("user", ""))
        defaults: dict[type[Any], Callable[[], BaseModel]] = {
            **DEFAULTS,
            **CLEAN,
            ArchitectureOutline: lambda: OUTLINE,
            ArtefactsOutput: _artefacts,
        }
        return defaults[schema]() if schema in defaults else schema()


@pytest.fixture
def smart(settings: Settings) -> Settings:
    design = settings.design.model_copy(
        update={"pipeline": "synthesis", "outline_first": True, "synthesis_batches": BATCHES}
    )
    resilience = settings.resilience.model_copy(update={"run_model_call_ceiling": CEILING})
    return settings.model_copy(update={"design": design, "resilience": resilience})


async def _run(
    make_ctx: Callable[..., Any], smart: Settings, store: InMemoryStore, script: Any
) -> tuple[dict[str, Any], BudgetRunner]:
    budget = CallBudget(smart)
    runner = BudgetRunner(budget, script)
    ctx = make_ctx(runner, own=smart, budget=budget, tools={"gcp": Pages()})
    graph = build.build_graph(ctx, checkpointer=InMemorySaver(), store=store)
    return await graph.ainvoke(first_turn(), cfg()), runner


async def test_a_clean_synthesis_run_fits_the_call_target(
    make_ctx: Callable[..., Any], smart: Settings, store: InMemoryStore
) -> None:
    done, runner = await _run(make_ctx, smart, store, {})

    assert done.get("error") is None, done.get("error")
    assert [r.id for r in done["design"].records if not r.not_needed] == [RUN_ID]
    names = [n for _, n in runner.calls]
    assert len(names) <= TARGET, " ".join(names)
    assert not [n for n in done["stage_notes"] if "unresolved check" in n]
    assert names.count("SynthesisOutput") == 3
    assert names.count("BoardOutput") == 1
    assert runner.tools_given == []


async def test_a_board_revision_stays_under_the_ceiling(
    make_ctx: Callable[..., Any], smart: Settings, store: InMemoryStore
) -> None:
    objection = RuledObjection(
        record_id=RUN_ID, text="Cold starts break the SLO", ruling="revise", reasoning="right"
    )
    revise = BoardOutput(seats=[SeatReview(seat="devils_advocate", objections=[objection])])
    one_round = smart.model_copy(
        update={"review": smart.review.model_copy(update={"max_debate_rounds": 1})}
    )
    done, runner = await _run(make_ctx, one_round, store, {BoardOutput: [revise]})

    assert done.get("error") is None, done.get("error")
    names = [n for _, n in runner.calls]
    assert names.count("BoardOutput") == 2  # the first review and the review of the revision
    assert names.count("SynthesisOutput") == 4  # three batches, then the platform batch again
    assert len(names) <= CEILING, runner.calls
    spend = await CallBudget(one_round).summary(store, "default", "t1", done["run_seq"])
    assert spend["calls"] == len(names)
