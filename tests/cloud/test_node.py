from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from csa.cloud.collector import collect, file_text
from csa.cloud.design_agent import cloud_design_node
from csa.context import RunContext
from csa.graph.state import DesignState
from csa.grounding.source_map import SourceMap
from csa.requirements.model import Requirement
from csa.schemas.design import CloudDesign, ExceptionApproval
from csa.schemas.manifest import Objection, Ruling
from csa.schemas.profile import OrgProfile
from tests.cloud.conftest import ORG, PROJECT, design_files, rec
from tests.fakes import FakeDesignAgent


class SequencedDesignAgent(FakeDesignAgent):
    """FakeDesignAgent that returns the next canned file set on each call (the last repeats)."""

    def __init__(self, *runs: dict[str, str]) -> None:
        super().__init__(runs[0])
        self.runs = list(runs)

    async def ainvoke(self, input: Any, config: Any = None, **_: Any) -> dict[str, Any]:
        self.files = self.runs.pop(0) if len(self.runs) > 1 else self.runs[0]
        return await super().ainvoke(input, config)


class Factory:
    def __init__(self, agent: FakeDesignAgent) -> None:
        self.agent = agent
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, ctx: RunContext, cloud: str, areas: Any, **kw: Any) -> FakeDesignAgent:
        self.calls.append((areas, {"cloud": cloud, **kw}))
        return self.agent


def visit(name: str) -> Callable[[DesignState], dict[str, Any]]:
    return lambda _: {"stage_notes": [f"visited {name}"]}


async def run(ctx: RunContext, **state: Any) -> dict[str, Any]:
    g = StateGraph(DesignState)
    g.add_node(
        "cloud_design",
        partial(cloud_design_node, ctx=ctx),
        destinations=("cost_review", "compliance_gate"),
    )
    g.add_node("cost_review", visit("cost_review"))
    g.add_node("compliance_gate", visit("compliance_gate"))
    g.add_edge(START, "cloud_design")
    g.add_edge("cost_review", END)
    g.add_edge("compliance_gate", END)
    base: dict[str, Any] = {
        "org_id": ORG,
        "project_id": PROJECT,
        "requirement": "FAQ chatbot for 200 employees",
        "profile": OrgProfile(),
        "requirements": [
            Requirement(
                id="R-1",
                text="answer FAQs",
                kind="functional",
                status="active",
                project_id=PROJECT,
                history=[],
            )
        ],
    }
    graph = g.compile(store=InMemoryStore())
    return await graph.ainvoke({**base, **state})  # type: ignore[no-any-return]


def previous_design() -> CloudDesign:
    found = collect(
        design_files(
            [rec("D-run", "compute_model", chosen="Cloud Run"), rec("D-db1", "operational_db")],
            tag="old",
        )
    )
    return CloudDesign(
        cloud="gcp",
        records=found.records,
        views=found.views,
        failure_modes=found.failure_modes,
        threats=found.threats,
        data_classes=found.data_classes,
        edge_cases=found.edge_cases,
        resilience_tests=found.resilience_tests,
    )


async def test_first_pass_designs_all_areas_and_goes_to_cost_review(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db", "operational_db")])))
    out = await run(make_ctx(design_agent_factory=factory))
    assert factory.calls[0][0] is None
    assert [r.id for r in out["design"].records] == ["D-db"]
    assert out["stage_notes"] == ["visited cost_review"]
    assert out["rerun_areas"] is None and out["start_stage"] is None
    assert len(factory.agent.inputs) == 1
    files = factory.agent.inputs[0]["files"]
    assert "/skills/gcp_lead/official-source-research/SKILL.md" in files
    assert not any(p.startswith("/existing/") for p in files)


async def test_merge_by_record_id_keeps_two_databases_in_one_area(
    make_ctx: Callable[..., RunContext],
) -> None:
    emitted = [
        rec("D-db1", "operational_db", chosen="AlloyDB for PostgreSQL"),
        rec("D-db2", "operational_db", chosen="Firestore"),
    ]
    factory = Factory(FakeDesignAgent(design_files(emitted, tag="new")))
    out = await run(
        make_ctx(design_agent_factory=factory),
        design=previous_design(),
        rerun_areas=["operational_db"],
    )
    records = {r.id: r for r in out["design"].records}
    assert set(records) == {"D-run", "D-db1", "D-db2"}
    assert records["D-db1"].chosen == "AlloyDB for PostgreSQL"
    assert [str(a) for a in factory.calls[0][0]] == ["operational_db"]


async def test_rerun_drops_records_of_rerun_area_not_reemitted(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db2", "operational_db")], "new")))
    out = await run(
        make_ctx(design_agent_factory=factory),
        design=previous_design(),
        rerun_areas=["operational_db"],
    )
    assert [r.id for r in out["design"].records] == ["D-run", "D-db2"]


async def test_views_fmea_threats_replaced_after_partial_rerun(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db1", "operational_db")], "new")))
    out = await run(
        make_ctx(design_agent_factory=factory),
        design=previous_design(),
        rerun_areas=["operational_db"],
    )
    design = out["design"]
    assert [v.id for v in design.views] == ["new-overview"]
    assert [f.id for f in design.failure_modes] == ["new-F1"]
    assert [t.id for t in design.threats] == ["new-T1"]
    assert [d.name for d in design.data_classes] == ["new-faq"]
    assert [e.id for e in design.edge_cases] == ["new-E1"]


async def test_partial_rerun_seeds_existing_records_into_agent_files(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db1", "operational_db")], "new")))
    await run(
        make_ctx(design_agent_factory=factory),
        design=previous_design(),
        rerun_areas=["operational_db"],
    )
    files = factory.agent.inputs[0]["files"]
    assert "D-run" in file_text(files["/existing/decisions/D-run.json"])
    assert "old-overview" in file_text(files["/existing/diagrams/old-overview.json"])
    assert "old-F1" in file_text(files["/existing/fmea.json"])
    assert "/skills/data/official-source-research/SKILL.md" in files
    assert "/skills/edge/official-source-research/SKILL.md" not in files
    assert "operational_db" in factory.agent.inputs[0]["messages"][0].content


def objection(
    oid: str, text: str, *, record_id: str | None = None, human: bool = False
) -> Objection:
    raiser = "external_human" if human else "sre"
    return Objection(id=oid, raised_by=raiser, record_id=record_id, text=text, evidence=[],
                     is_human=human)  # fmt: skip


async def test_rerun_task_lists_revise_and_human_objections(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db1", "operational_db")], "new")))
    await run(
        make_ctx(design_agent_factory=factory),
        design=previous_design(),
        rerun_areas=["operational_db"],
        objections=[
            objection("sre:1", "no cross-region replica", record_id="D-db1"),
            objection("sre:2", "fine as is", record_id="D-run"),
        ],
        rulings=[
            Ruling(objection_id="sre:1", outcome="revise", reasoning="valid"),
            Ruling(objection_id="sre:2", outcome="overruled", reasoning="no"),
        ],
        human_objections=[objection("human:1", "use AlloyDB", record_id="D-db1", human=True)],
    )
    task = factory.agent.inputs[0]["messages"][0].content
    assert "## Review objections to address" in task
    assert "- sre:1 (sre) on D-db1: no cross-region replica" in task
    assert "- human:1 (external_human) on D-db1: use AlloyDB" in task
    assert "fine as is" not in task


async def test_first_pass_task_has_no_objection_section(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db", "operational_db")])))
    await run(make_ctx(design_agent_factory=factory))
    assert "Review objections" not in factory.agent.inputs[0]["messages"][0].content


async def test_residual_hard_violation_routes_to_compliance_gate_not_board(
    make_ctx: Callable[..., RunContext],
) -> None:
    banned = rec("D-fn", "compute_model", chosen="Cloud Functions")
    factory = Factory(FakeDesignAgent(design_files([banned])))
    profile = OrgProfile(banned_services=["Cloud Functions"])
    out = await run(make_ctx(design_agent_factory=factory), profile=profile)
    assert out["stage_notes"] == ["visited compliance_gate"]
    block = out["compliance_block"]
    assert block["origin"] == "design" and block["record_ids"] == ["D-fn"]
    assert block["violations"] == [
        "banned_service:Cloud Functions: Cloud Functions is banned by the organisation profile"
    ]
    assert len(factory.agent.inputs) == 2
    reask = factory.agent.inputs[1]["messages"][1].content
    assert "D-fn: hard guardrail violated" in reask


async def test_approved_exception_lets_the_pick_through(
    make_ctx: Callable[..., RunContext],
) -> None:
    banned = rec("D-fn", "compute_model", chosen="Cloud Functions")
    factory = Factory(FakeDesignAgent(design_files([banned])))
    rule = "banned_service:Cloud Functions"
    at = datetime(2026, 12, 4, tzinfo=UTC)
    exception = ExceptionApproval(id="X1", rule=rule, approver="cio", reason="legacy", at=at)
    out = await run(
        make_ctx(design_agent_factory=factory),
        profile=OrgProfile(banned_services=["Cloud Functions"]),
        exceptions=[exception],
    )
    assert out["stage_notes"] == ["visited cost_review"]
    assert "compliance_block" not in out


async def test_reask_once_then_residual_defects_become_stage_notes(
    make_ctx: Callable[..., RunContext],
) -> None:
    bad = rec("D-db", "operational_db", requirement_ids=["R-404"])
    factory = Factory(FakeDesignAgent(design_files([bad])))
    out = await run(make_ctx(design_agent_factory=factory))
    assert len(factory.agent.inputs) == 2
    assert "cloud_design: D-db: unknown requirement id R-404" in out["stage_notes"]
    assert out["stage_notes"][-1] == "visited cost_review"


async def test_reask_fix_is_used_and_reuses_first_pass_files(
    make_ctx: Callable[..., RunContext],
) -> None:
    first = design_files([rec("D-db", "operational_db", requirement_ids=["R-404"])])
    agent = SequencedDesignAgent(first, design_files([rec("D-db", "operational_db")]))
    out = await run(make_ctx(design_agent_factory=Factory(agent)))
    assert len(agent.inputs) == 2
    assert agent.inputs[1]["files"]["/decisions/D-db.json"] == first["/decisions/D-db.json"]
    assert out["design"].records[0].requirement_ids == ["R-1"]
    assert out["stage_notes"] == ["visited cost_review"]


async def test_design_stage_builds_the_agent_and_design_for_the_state_cloud(
    make_ctx: Callable[..., RunContext], gcp_map: SourceMap
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db", "operational_db")])))
    ctx = make_ctx(design_agent_factory=factory, source_maps={"aws": gcp_map})
    out = await run(ctx, cloud="aws")
    assert factory.calls[0][1]["cloud"] == "aws"
    assert out["design"].cloud == "aws"


async def test_aws_node_uses_the_aws_lead_and_tools(
    make_ctx: Callable[..., RunContext], gcp_map: SourceMap
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db", "operational_db")])))
    ctx = make_ctx(design_agent_factory=factory, source_maps={"aws": gcp_map})
    out = await run(ctx, cloud="aws")
    assert out["design"].cloud == "aws"
    files = factory.agent.inputs[0]["files"]
    assert "/skills/aws_lead/official-source-research/SKILL.md" in files
    assert not any(p.startswith("/skills/gcp_lead/") for p in files)


async def test_azure_node_uses_the_azure_lead_and_tools(
    make_ctx: Callable[..., RunContext], gcp_map: SourceMap
) -> None:
    factory = Factory(FakeDesignAgent(design_files([rec("D-db", "operational_db")])))
    ctx = make_ctx(design_agent_factory=factory, source_maps={"azure": gcp_map})
    out = await run(ctx, cloud="azure")
    assert out["design"].cloud == "azure"
    files = factory.agent.inputs[0]["files"]
    assert "/skills/azure_lead/official-source-research/SKILL.md" in files
    assert not any(p.startswith(("/skills/gcp_lead/", "/skills/aws_lead/")) for p in files)


async def test_partial_rerun_preserves_previous_artefacts_when_files_omitted(
    make_ctx: Callable[..., RunContext],
) -> None:
    only_decisions = {
        "/decisions/D-db1.json": design_files([rec("D-db1", "operational_db")], "new")[
            "/decisions/D-db1.json"
        ]
    }
    prev = previous_design()
    out = await run(
        make_ctx(design_agent_factory=Factory(FakeDesignAgent(only_decisions))),
        design=prev,
        rerun_areas=["operational_db"],
    )
    design = out["design"]
    assert [v.id for v in design.views] == [v.id for v in prev.views]
    assert [f.id for f in design.failure_modes] == [f.id for f in prev.failure_modes]
    assert [t.id for t in design.threats] == [t.id for t in prev.threats]
    assert [d.name for d in design.data_classes] == [d.name for d in prev.data_classes]
    assert [e.id for e in design.edge_cases] == [e.id for e in prev.edge_cases]
    assert [r.id for r in design.resilience_tests] == [r.id for r in prev.resilience_tests]


class SlowDesignAgent(FakeDesignAgent):
    async def ainvoke(self, input: Any, config: Any = None, **_: Any) -> dict[str, Any]:
        import asyncio

        await asyncio.sleep(5)
        return await super().ainvoke(input, config)


async def test_a_revision_past_its_limit_keeps_the_earlier_design(
    make_ctx: Callable[..., RunContext],
) -> None:
    import dataclasses

    ctx = make_ctx(
        design_agent_factory=Factory(
            SlowDesignAgent(design_files([rec("D-db2", "operational_db")]))
        )
    )
    resilience = ctx.settings.resilience.model_copy(update={"design_revision_timeout_s": 0.05})
    ctx = dataclasses.replace(
        ctx, settings=ctx.settings.model_copy(update={"resilience": resilience})
    )
    earlier = previous_design()
    out = await run(ctx, design=earlier, rerun_areas=["operational_db"])
    assert out["design"] == earlier
    assert any("earlier design is kept" in n for n in out["stage_notes"])
    assert "visited cost_review" in out["stage_notes"]


class DefectiveThenSlowAgent(FakeDesignAgent):
    """First call: a draft whose record has one alternative (a defect); re-ask: too slow."""

    def __init__(self) -> None:
        bad = rec("D-db2", "operational_db", alternatives=[{"name": "x", "why_rejected": "y"}])
        super().__init__(design_files([bad]))
        self.calls = 0

    async def ainvoke(self, input: Any, config: Any = None, **_: Any) -> dict[str, Any]:
        import asyncio

        self.calls += 1
        if self.calls > 1:
            await asyncio.sleep(5)
        return await super().ainvoke(input, config)


def _limited(ctx: RunContext, seconds: float) -> RunContext:
    import dataclasses

    resilience = ctx.settings.resilience.model_copy(update={"design_revision_timeout_s": seconds})
    return dataclasses.replace(
        ctx, settings=ctx.settings.model_copy(update={"resilience": resilience})
    )


async def test_a_reask_past_the_limit_keeps_the_earlier_design_not_the_rejected_draft(
    make_ctx: Callable[..., RunContext],
) -> None:
    agent = DefectiveThenSlowAgent()
    ctx = _limited(make_ctx(design_agent_factory=Factory(agent)), 0.3)
    earlier = previous_design()
    out = await run(ctx, design=earlier, rerun_areas=["operational_db"])
    assert agent.calls == 2
    assert out["design"] == earlier
    assert any("earlier design is kept" in n for n in out["stage_notes"])


async def test_a_kept_earlier_design_still_meets_the_current_hard_guardrails(
    make_ctx: Callable[..., RunContext],
) -> None:
    slow = SlowDesignAgent(design_files([rec("D-db2", "operational_db")]))
    ctx = _limited(make_ctx(design_agent_factory=Factory(slow)), 0.05)
    out = await run(
        ctx,
        design=previous_design(),
        rerun_areas=["operational_db"],
        profile=OrgProfile(banned_services=["Cloud Run"]),
    )
    assert "visited compliance_gate" in out["stage_notes"]
    assert out["compliance_block"]["record_ids"] == ["D-run"]


class SavesThenStallsAgent(FakeDesignAgent):
    """Saves its finished files the way the checkpoint middleware does, then never finishes."""

    def __init__(self, saved: dict[str, str]) -> None:
        super().__init__(saved)
        self.saved = saved

    async def ainvoke(self, input: Any, config: Any = None, **_: Any) -> dict[str, Any]:
        import asyncio

        from langgraph.config import get_store

        from csa.runtime.attempts import run_identity
        from csa.runtime.stage_cache import DESIGN_FILES_NS

        ident = run_identity()
        ns = (DESIGN_FILES_NS, ident.org_id, ident.thread_id, str(ident.run_seq))
        for path, text in self.saved.items():
            await get_store().aput(ns, path, {"content": text})
        await asyncio.sleep(5)
        return await super().ainvoke(input, config)


def _salvage_after(ctx: RunContext, seconds: float) -> RunContext:
    import dataclasses

    resilience = ctx.settings.resilience.model_copy(update={"design_salvage_s": seconds})
    cache = ctx.settings.cache.model_copy(update={"save_intermediate": True})
    settings = ctx.settings.model_copy(update={"resilience": resilience, "cache": cache})
    return dataclasses.replace(ctx, settings=settings)


async def test_a_first_pass_past_its_limit_keeps_the_finished_records(
    make_ctx: Callable[..., RunContext],
) -> None:
    saved = design_files([rec("D-db", "operational_db")])
    ctx = _salvage_after(make_ctx(design_agent_factory=Factory(SavesThenStallsAgent(saved))), 0.2)
    out = await run(ctx)
    assert [r.id for r in out["design"].records] == ["D-db"]
    note = next(n for n in out["stage_notes"] if "kept the finished records" in n)
    assert "no decision yet for:" in note and "operational_db" not in note.split("for:")[1]
    assert "visited cost_review" in out["stage_notes"]


async def test_a_first_pass_past_its_limit_with_nothing_saved_ends_the_stage(
    make_ctx: Callable[..., RunContext],
) -> None:
    import pytest

    from csa.graph.build import StageDeadlineExceeded

    ctx = _salvage_after(make_ctx(design_agent_factory=Factory(SavesThenStallsAgent({}))), 0.1)
    with pytest.raises(StageDeadlineExceeded):
        await run(ctx)


async def test_the_defects_a_pass_is_reasked_for_are_saved_for_diagnosis(
    make_ctx: Callable[..., RunContext], tmp_path: Any
) -> None:
    import dataclasses
    import json as _json

    from csa.runtime.stage_cache import intermediate_dir

    first = design_files([rec("D-db", "operational_db", requirement_ids=["R-404"])])
    agent = SequencedDesignAgent(first, design_files([rec("D-db", "operational_db")]))
    ctx = make_ctx(design_agent_factory=Factory(agent))
    cache = ctx.settings.cache.model_copy(update={"save_intermediate": True})
    own = ctx.settings.model_copy(update={"cache": cache, "output_dir": str(tmp_path)})
    ctx = dataclasses.replace(ctx, settings=own)
    await run(ctx)
    saved = intermediate_dir(ctx.settings, PROJECT, 0) / "cloud_design_reask.json"
    assert "D-db: unknown requirement id R-404" in _json.loads(saved.read_text())


async def test_artefact_defects_left_after_the_reask_get_one_more_artefact_reask(
    make_ctx: Callable[..., RunContext],
) -> None:
    first = design_files([rec("D-db", "operational_db", requirement_ids=["R-404"])])
    fixed = design_files([rec("D-db", "operational_db")])
    agent = SequencedDesignAgent(first, {**fixed, "/fmea.json": "{bad"}, fixed)
    out = await run(make_ctx(design_agent_factory=Factory(agent)))
    assert len(agent.inputs) == 3
    assert "/fmea.json: invalid FMEA" in agent.inputs[2]["messages"][1].content
    assert out["stage_notes"] == ["visited cost_review"]


async def test_artefact_defects_the_reask_already_named_are_not_asked_again(
    make_ctx: Callable[..., RunContext],
) -> None:
    broken = {**design_files([rec("D-db", "operational_db")]), "/fmea.json": "{bad"}
    agent = SequencedDesignAgent(broken)
    out = await run(make_ctx(design_agent_factory=Factory(agent)))
    assert len(agent.inputs) == 2
    assert any("/fmea.json: invalid FMEA" in n for n in out["stage_notes"])
