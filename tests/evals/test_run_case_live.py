from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from evals.build_golden import GoldenCase
from evals.run_eval import UnresolvedPause, run_case_live
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.graph import build
from csa.grounding.source_map import SourceMap
from csa.schemas.decision import Alternative
from csa.schemas.design import CloudDesign
from csa.schemas.profile import OrgProfile
from csa.stages.refine import RefineOutput
from evals import run_eval
from tests.conftest import REPO_ROOT
from tests.graph.conftest import (
    RUN,
    SQL,
    FakeTools,
    MakeCtx,
    SchemaRunner,
    Stubs,
    run_record,
    sql_record,
)
from tests.stages.conftest import framed
from tests.standards.conftest import pack

ALTERNATIVES = [
    Alternative(name="GKE", why_rejected="needs a platform team nobody here has"),
    Alternative(name="GCE", why_rejected="no scale to zero for the nightly batch"),
]

FRAMEWORKS = ("google-well-architected", "aws-well-architected", "azure-well-architected")


def golden() -> GoldenCase:
    return GoldenCase(
        cloud="gcp",
        requirement="Build an HR question bot that answers employee policy questions from our "
        "handbook with citations",
        complexity="simple",
        reference_url="https://cloud.google.com/architecture/a",
        reference_services=["Cloud Run"],
        reference_failure_modes=[],
    )


def answer(record_id: str) -> RefineOutput:
    text = "GKE was rejected: it needs a platform team nobody here has."
    return RefineOutput(kind="question", answer=text, record_id=record_id)


@pytest.fixture(autouse=True)
def in_repo_with_store(store: InMemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(run_eval, "make_store", lambda settings: store)


async def test_run_case_live_collects_the_outcome_of_a_graph_run(
    make_ctx: MakeCtx, stubs: Stubs
) -> None:
    stubs.design_records = lambda: [
        run_record(alternatives=ALTERNATIVES),
        sql_record(alternatives=ALTERNATIVES),
    ]
    unrelated = RefineOutput(kind="question", answer="About $1,000 a month.", record_id=RUN)
    script = [answer(RUN), unrelated, answer(RUN), answer(SQL), unrelated, answer(SQL)]
    outcome = await run_case_live(make_ctx(SchemaRunner({"refine": script})), golden(), None)
    assert outcome.error is None and outcome.design is not None
    assert {r.id for r in outcome.design.records} >= {RUN, SQL}
    assert outcome.complexity == "moderate" and outcome.expected_monthly_usd == 1000.0
    assert outcome.right_sizing_limits == {"max_services": 15, "max_monthly_usd": 15000}
    assert outcome.answer_consistency == 1.0


async def test_case_runs_on_its_cloud(
    make_ctx: MakeCtx, stubs: Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def aws_design(state: Any, *, ctx: Any) -> Command[Any]:
        design = CloudDesign(cloud=state["cloud"], records=stubs.design_records())
        return Command(goto="cost_review", update={"design": design})

    monkeypatch.setitem(build.NODES, "cloud_design", aws_design)
    case = golden().model_copy(update={"cloud": "aws"})
    framing = framed(brief_over={"named_clouds": ["aws"]})
    runner = SchemaRunner({"framing": [framing], "refine": [answer(RUN)] * 6})
    aws_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "aws.yaml")
    ctx = make_ctx(
        runner,
        tools={"gcp": FakeTools(), "aws": FakeTools()},
        source_maps={
            "gcp": SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml"),
            "aws": aws_map,
        },
    )
    outcome = await run_case_live(ctx, case, None)
    assert outcome.design is not None and outcome.design.cloud == "aws"
    assert outcome.source_map is aws_map
    assert any("AWS" in user for user in runner.users[:2])


async def test_case_runs_on_the_azure_cloud(
    make_ctx: MakeCtx, stubs: Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def azure_design(state: Any, *, ctx: Any) -> Command[Any]:
        design = CloudDesign(cloud=state["cloud"], records=stubs.design_records())
        return Command(goto="cost_review", update={"design": design})

    monkeypatch.setitem(build.NODES, "cloud_design", azure_design)
    case = golden().model_copy(update={"cloud": "azure"})
    framing = framed(brief_over={"named_clouds": ["azure"]})
    runner = SchemaRunner({"framing": [framing], "refine": [answer(RUN)] * 6})
    azure_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "azure.yaml")
    ctx = make_ctx(
        runner,
        tools={"gcp": FakeTools(), "azure": FakeTools()},
        source_maps={
            "gcp": SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml"),
            "azure": azure_map,
        },
        library_for=lambda *_: [pack(p, []) for p in FRAMEWORKS],
    )
    outcome = await run_case_live(ctx, case, None)
    assert outcome.design is not None and outcome.design.cloud == "azure"
    assert outcome.source_map is azure_map
    assert any("Azure" in user for user in runner.users[:2])
    assert [p.id for p in outcome.library] == ["azure-well-architected"]


async def test_run_case_live_answers_missing_facts_and_runs_on(
    make_ctx: MakeCtx, stubs: Stubs
) -> None:
    asking = framed(brief_over={"missing_critical": ["Is personal data involved?"]})
    chat = [RefineOutput(kind="question", answer="Noted.")] * 6
    runner = SchemaRunner({"framing": [asking], "refine": chat})
    outcome = await run_case_live(make_ctx(runner), golden(), None)
    assert outcome.design is not None and outcome.error is None
    assert runner.roles().count("framing") == 2


async def test_run_case_live_with_a_conflicting_profile_skips_answer_checks(
    make_ctx: MakeCtx, stubs: Stubs
) -> None:
    banning = OrgProfile(banned_services=["Cloud Run"])
    outcome = await run_case_live(make_ctx(SchemaRunner()), golden(), banning)
    assert outcome.profile.banned_services == ["Cloud Run"]
    assert outcome.answer_consistency is None


class Pausing:
    """A graph that pauses for the same input every time it is resumed."""

    def __init__(self, kind: str) -> None:
        self.result = {"__interrupt__": [SimpleNamespace(value={"type": kind})]}
        self.resumed = 0

    async def ainvoke(self, value: Any, config: Any) -> dict[str, Any]:
        self.resumed += 1
        return self.result


async def test_pauses_without_an_automatic_answer_are_reported() -> None:
    pausing = Pausing("requirement_placement")
    with pytest.raises(UnresolvedPause, match="'requirement_placement'"):
        await run_eval._answer_pauses(pausing, {}, pausing.result)


async def test_pauses_that_never_clear_stop_after_a_limit() -> None:
    graph = Pausing("missing_facts")
    with pytest.raises(UnresolvedPause, match="still paused"):
        await run_eval._answer_pauses(graph, {}, graph.result)
    assert graph.resumed == run_eval.MAX_PAUSES


class Recording:
    """A graph that pauses once for a compliance conflict and records the resume value."""

    def __init__(self) -> None:
        payload = {"type": "compliance_conflict", "violations": [
            "banned_service:Cloud Run: Cloud Run is banned by the organisation profile",
            "region:us-east1: outside the allowed regions",
        ]}  # fmt: skip
        self.result = {"__interrupt__": [SimpleNamespace(value=payload)]}
        self.resumes: list[Any] = []

    async def ainvoke(self, value: Any, config: Any) -> dict[str, Any]:
        self.resumes.append(value.resume)
        return {}


async def test_a_compliance_conflict_is_approved_as_a_recorded_exception() -> None:
    from csa.stages.gates import ComplianceDecision

    graph = Recording()
    await run_eval._answer_pauses(graph, {}, graph.result)
    reply = ComplianceDecision.model_validate(graph.resumes[0])
    assert reply.decision == "approved_exception"
    assert reply.approved_rules == ["banned_service:Cloud Run", "region:us-east1"]


async def test_run_case_live_saves_the_run_audit_trail(
    make_ctx: MakeCtx, stubs: Stubs, store: InMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uuid

    from csa.memory.store import NS

    monkeypatch.setattr(run_eval.uuid, "uuid4", lambda: uuid.UUID(int=0))
    await store.aput(NS.audit("default", "eval-00000000"), "1", {"event": "agent_start"})
    ctx = make_ctx(SchemaRunner())
    await run_case_live(ctx, golden(), OrgProfile(banned_services=["Cloud Run"]))
    saved = Path(ctx.settings.output_dir) / "live" / "audit" / "eval-00000000.jsonl"
    assert '"event": "agent_start"' in saved.read_text()


async def test_a_crashed_case_becomes_an_error_outcome_even_if_its_audit_cannot_be_saved(
    make_ctx: MakeCtx, stubs: Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Crashing(SchemaRunner):
        async def run(self, role: str, **kw: Any) -> Any:
            raise RuntimeError("provider exploded")

    async def broken_audit(*_: Any) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(run_eval, "save_audit", broken_audit)
    outcome = await run_case_live(make_ctx(Crashing()), golden(), None)
    assert outcome.design is None and outcome.error == "RuntimeError: provider exploded"


async def test_the_judge_runs_with_the_store_and_a_run_identity_of_its_own(
    make_ctx: MakeCtx, stubs: Stubs, monkeypatch: pytest.MonkeyPatch
) -> None:
    stubs.design_records = lambda: [run_record(alternatives=ALTERNATIVES)]
    seen: dict[str, Any] = {}

    async def judge(ctx: Any, case: GoldenCase, design: CloudDesign, monthly: Any, **_: Any) -> Any:
        from langgraph.config import get_config, get_store

        await get_store().aput(("judge",), "k", {"v": 1})  # what the audit hook does
        seen.update(get_config()["configurable"])
        return {"judge_overall": 1.0}, []

    monkeypatch.setattr(run_eval, "judge_design", judge)
    script = [answer(RUN)] * 3
    outcome = await run_case_live(make_ctx(SchemaRunner({"refine": script})), golden(), None)
    assert outcome.judgement == {"judge_overall": 1.0} and outcome.judge_notes == []
    assert seen["thread_id"].endswith("-judge") and seen["org_id"] and seen["project_id"]
