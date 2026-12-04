from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from csa.config import Settings, Skills
from csa.context import RunContext, build_context
from csa.graph.state import DesignState
from csa.grounding.source_map import SourceMap
from csa.prompts import PromptRegistry
from csa.requirements.model import Requirement, RequirementRevision
from csa.schemas.brief import Approach, Assumption, RequirementBrief
from csa.schemas.decision import CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign, CostEstimate, PillarFinding, SignOff
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from csa.schemas.failure import (
    DataClass,
    EdgeCase,
    FailureCategory,
    FailureMode,
    NotApplicable,
    ResilienceTest,
    Threat,
)
from csa.schemas.manifest import RunManifest
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from csa.stages.composer import composer_node
from csa.stages.planning import Milestone, ProjectPlan, RolloutPhase, TeamRole
from csa.standards.conformance import ControlAssessment
from csa.standards.model import load_pack
from tests.conftest import REPO_ROOT
from tests.fakes import FakeAgentRunner, FakeEmbeddings
from tests.grounding.conftest import NOW, evidence, record

THREAD = "t1"
ORG = "default"
PROJECT = "p1"
BRIEF = RequirementBrief(
    goal="Generate marketing video",
    functional=["Generate a video from a prompt"],
    non_functional={"latency": "p95 under 60s"},
    assumptions=[Assumption(text="one region", critical=True)],
    missing_critical=[],
    named_clouds=[],
    named_products=[],
    usage_volumes={"videos": "1000/day"},
)
MANIFEST = RunManifest(
    models={"reasoning": "m"},
    prompts={"framing": "1"},
    skills={"s": "h"},
    standards={"google-well-architected": "1.0+seed"},
    source_maps={"gcp": "1"},
    config_hash="abc",
    packages={"langgraph": "1"},
)


def rec(area: CoverageArea, **over: Any) -> DecisionRecord:
    fields: dict[str, Any] = {
        "id": f"rec-{area.value}",
        "layer": area,
        "chosen": f"pick {area.value}",
    }
    if area == CoverageArea.models:
        fields["model_surface"] = "vertex_ai"
    if area == CoverageArea.cdn:
        fields |= {"not_needed": True, "alternatives": [], "chosen": "none"}
    return record(**{**fields, **over})


def view(vid: str, kind: str, nodes: list[DiagramNode], edges: list[DiagramEdge]) -> DiagramView:
    return DiagramView(id=vid, title=f"{vid} view", kind=kind, nodes=nodes, edges=edges)  # type: ignore[arg-type]


def make_design(*, edit: str | None = None) -> CloudDesign:
    records = [rec(a) for a in CoverageArea]
    if edit:
        records = [
            r.model_copy(update={"chosen": "changed"}) if r.id == edit else r for r in records
        ]
    overview = view(
        "overview",
        "overview",
        [
            DiagramNode(id="user", label="User", record_ids=[], external=True),
            DiagramNode(
                id="api", label="API Gateway", record_ids=["rec-api_gateway"], expands_to="request"
            ),
            DiagramNode(id="run", label="Cloud Run", record_ids=["rec-compute_model"]),
        ],
        [
            DiagramEdge(src="user", dst="api", label="HTTPS"),
            DiagramEdge(src="api", dst="run", label="gRPC", protocol="grpc"),
        ],
    )
    request = view(
        "request",
        "flow",
        [
            DiagramNode(id="run", label="Cloud Run", record_ids=["rec-compute_model"]),
            DiagramNode(id="db", label="Spanner", record_ids=["rec-operational_db"]),
        ],
        [DiagramEdge(src="run", dst="db", label="SQL")],
    )
    context = view(
        "ctx", "context", [DiagramNode(id="user", label="User", record_ids=[], external=True)], []
    )
    failure_modes = [
        FailureMode(
            id=f"fm-{i}",
            requirement_ids=["REQ-1"],
            target="run",
            target_kind="component",
            category=FailureCategory.dependency_outage,
            trigger=f"trigger {i}",
            likelihood="high" if i == 1 else "low",
            blast_radius="all users",
            detection="alert",
            mitigation="multi-zone",
            recovery="failover",
            test="chaos",
            evidence=[evidence(kind="docs")],
        )
        for i in (1, 2)
    ]
    return CloudDesign(
        cloud="gcp",
        records=records,
        views=[request, overview, context],
        failure_modes=failure_modes,
        not_applicable=[
            NotApplicable(category=FailureCategory.hallucination, reason="no LLM output")
        ],
        threats=[
            Threat(
                id="th-1",
                target="api",
                stride="S",
                description="forged token",
                mitigation="verify JWT",
                record_ids=["rec-authentication"],
            )
        ],
        data_classes=[
            DataClass(name="videos", classification="confidential", stores=["db"], flows=["api"])
        ],
        edge_cases=[
            EdgeCase(
                id="ec-1",
                scenario="empty prompt",
                input_class="empty",
                expected_behaviour="400",
                record_ids=["rec-compute_model"],
                test="unit",
            )
        ],
        resilience_tests=[
            ResilienceTest(
                id="rt-1",
                kind="chaos",
                target="run",
                hypothesis="survives zone loss",
                method="kill zone",
                success_criteria="no errors",
                failure_mode_ids=["fm-1"],
            ),
            ResilienceTest(
                id="rt-2",
                kind="restore",
                target="db",
                hypothesis="restore works",
                method="restore backup",
                success_criteria="RPO met",
                failure_mode_ids=["fm-2"],
            ),
        ],
    )


def make_plan() -> ProjectPlan:
    return ProjectPlan(
        effort_person_weeks=20.0,
        team=[TeamRole(role="engineer", count=2)],
        milestones=[Milestone(name="MVP", week=6, exit_criteria="demo")],
        schedule_weeks=8,
        tco={"build": 1000.0, "total_list": 5000.0},
        risks=[],
        assumptions=["a"],
        rollout_phases=[
            RolloutPhase(
                name="pilot",
                scope="s",
                entry_criteria="e",
                exit_criteria="x",
                record_ids=[],
                rollback="revert",
            )
        ],
        requirement_ids=["REQ-1"],
    )


def make_state(**over: Any) -> DesignState:
    design = over.pop("design", None) or make_design()
    state: DesignState = {
        "org_id": ORG,
        "project_id": PROJECT,
        "run_seq": 1,
        "requirement": "Make videos",
        "messages": [HumanMessage("Make videos")],
        "profile": OrgProfile(),
        "brief": BRIEF,
        "requirements": [
            Requirement(
                id="REQ-1",
                text="Generate a video",
                kind="functional",
                status="changed",
                project_id=PROJECT,
                history=[
                    RequirementRevision(
                        version=1, text="Make a video", reason="initial", source="chat", at=NOW
                    ),
                    RequirementRevision(
                        version=2,
                        text="Generate a video",
                        reason="clarified",
                        source="chat",
                        at=NOW,
                    ),
                ],
            )
        ],
        "approaches": [Approach(name="Build on Vertex", summary="build it", kind="build")],
        "approach_record": rec(CoverageArea.agent_framework, id="approach-1", stage="ideation"),
        "complexity": "moderate",
        "feasibility_records": [
            rec(
                CoverageArea.models,
                id="feas-1",
                stage="feasibility",
                provider="oss",
                vendor="Vendor",
            )
        ],
        "design": design,
        "cost": CostEstimate(
            list_price_monthly_usd={"low": 1.0, "expected": 2.0, "peak": 3.0},
            by_record={},
            evidence=[evidence(kind="price")],
        ),
        "pillar_review": [
            PillarFinding(pillar="cost", finding="fine", record_ids=[], severity="info")
        ],
        "assessments": [
            ControlAssessment(
                pack_id="google-well-architected",
                control_id="WA-1",
                status="partial",
                mitigation="plan",
            )
        ],
        "plan": make_plan(),
        "stage_notes": ["note from a stage"],
    }
    return {**state, **over}  # type: ignore[typeddict-item]


def signed_by_human() -> SignOff:
    return SignOff(
        stakeholder="external_human", stage="final", status="signed", objection_ids=[], at=NOW
    )


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})


@pytest.fixture
def make_composer_ctx(s: Settings, tmp_path: Path) -> Callable[..., RunContext]:
    skills = Skills(
        dir=str(REPO_ROOT / "skills"),
        enterprise_dir=str(REPO_ROOT / "skills" / "enterprise"),
        assignments={"framing": ("requirement-elicitation",)},
    )
    settings = s.model_copy(update={"skills": skills, "output_dir": str(tmp_path / "out")})
    pack = load_pack(REPO_ROOT / "standards" / "google-well-architected.yaml")

    def make(**fields: Any) -> RunContext:
        return build_context(
            settings,
            runner=FakeAgentRunner({}),
            tools={},
            library_for=lambda *_: [pack],
            skills=SkillRegistry(settings),
            prompts=PromptRegistry(),
            source_maps={"gcp": SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")},
            **fields,
        )

    return make


@pytest.fixture
def run_composer(store: InMemoryStore) -> Callable[..., Any]:
    """Runs the composer node inside a one-node graph so `get_store()` and the thread id work."""

    async def run(ctx: RunContext, state: DesignState, thread: str = THREAD) -> dict[str, Any]:
        graph = StateGraph(DesignState)
        graph.add_node("composer", partial(composer_node, ctx=ctx))
        graph.add_edge(START, "composer")
        graph.add_edge("composer", END)
        compiled = graph.compile(store=store)
        return dict(await compiled.ainvoke(state, {"configurable": {"thread_id": thread}}))

    return run
