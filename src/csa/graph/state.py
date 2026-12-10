"""Design graph state, its reducers, the refine reset and the effective profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from csa.schemas.base import Frozen
from csa.schemas.brief import Approach, RequirementBrief, ScopeAssessment
from csa.schemas.cloud import DEFAULT_CLOUD, Cloud
from csa.schemas.decision import DecisionRecord
from csa.schemas.design import (
    AcceptedRisk,
    CloudDesign,
    CostEstimate,
    ExceptionApproval,
    PillarFinding,
    SignOff,
)
from csa.schemas.manifest import Objection, Ruling
from csa.schemas.profile import OrgProfile

RefinementKind = Literal[
    "question",
    "component_challenge",
    "component_override",
    "constraint_change",
    "requirement_change",
    "continue_after_buy",
    "start_next_project",
    "fork",
]
ConstraintKind = Literal[
    "budget",
    "regions_residency",
    "compliance",
    "banned_services",
    "preferred_services",
    "banned_licenses",
    "sla_rto_rpo",
    "team_skills",
    "other",
]


class ConstraintDelta(Frozen):
    kind: ConstraintKind
    changes: dict[str, Any]


@dataclass(frozen=True)
class Reset:
    """Returned for an `append_or_reset` key to replace the whole list instead of appending."""

    items: list[Any]


def append_or_reset(old: list[Any] | None, new: list[Any] | Reset) -> list[Any]:
    if isinstance(new, Reset):
        return list(new.items)
    return [*(old or []), *new]


class DesignState(TypedDict, total=False):
    # Conversation and ids
    messages: Annotated[list[AnyMessage], add_messages]
    org_id: str
    user_id: str
    project_id: str
    program_id: str | None
    run_seq: int
    clarification_round: int
    clarified: bool  # the architect just answered missing facts; framing folds the answer in
    requirement: str
    profile: OrgProfile
    requirements: list[Any]
    # Framing and gates
    cloud: Cloud
    brief: RequirementBrief
    scope: ScopeAssessment
    approved_decomposition: Any
    compliance_block: Any
    # Ideation and feasibility
    approaches: list[Approach]
    approach_record: DecisionRecord | None
    stop_after_ideation: bool
    complexity: str
    feasibility_records: list[DecisionRecord]
    # Design and cost
    design: CloudDesign
    outline: Any  # ArchitectureOutline the first design pass fixed
    rerun_areas: list[str]
    start_stage: str | None
    cost: CostEstimate
    pillar_review: list[PillarFinding]
    budget_conflict: Any
    budget_decision: dict[str, Any] | None
    # Review
    objections: list[Objection]
    rulings: list[Ruling]
    assessments: list[Any]
    debate_round: int
    board_settled: bool
    human_objections: list[Objection]
    external_round: int
    pending_rebuttals: list[Ruling]
    closed_human_objections: list[Objection]
    closed_human_rulings: list[Ruling]
    external_review: bool
    review_gates: list[str]
    signoffs: list[SignOff]
    # Decisions the run must remember
    accepted_risks: Annotated[list[AcceptedRisk], append_or_reset]
    exceptions: Annotated[list[ExceptionApproval], append_or_reset]
    profile_overrides: dict[str, Any]
    intake_result: Any
    # Stage notes of a refine reopen deferred until the change's placement is accepted.
    reopen_notes: list[str] | None
    insights: Annotated[list[Any], append_or_reset]
    open_questions: Annotated[list[str], append_or_reset]
    # Output
    plan: Any
    minutes: Any
    version: Any
    status: Literal["draft", "final", "incomplete"]
    error: str | None
    failed_stage: str | None
    pending_inputs: list[str]
    impacted_by: Any
    stage_notes: Annotated[list[str], append_or_reset]
    package_path: str
    manifest: Any


def design_cloud(state: DesignState) -> Cloud:
    """The cloud this run designs for; GCP until framing has picked one."""
    return state.get("cloud") or DEFAULT_CLOUD


def effective_profile(state: DesignState) -> OrgProfile:
    """The state's profile with `profile_overrides` applied; every node reads the profile here."""
    profile = state["profile"]
    overrides = state.get("profile_overrides")
    if not overrides:
        return profile
    return OrgProfile.model_validate({**profile.model_dump(), **overrides})


def _reset_review(record: DecisionRecord) -> DecisionRecord:
    return record.model_copy(update={"review_status": "pending", "dissent": []})


def refine_reset(state: DesignState) -> dict[str, Any]:
    """State update that starts a refinement run: clears review and gate state, keeps only the
    compliance risks that still have an approved exception, and sends every record back to
    pending review."""
    approved_rules = {e.rule for e in state.get("exceptions", [])}
    kept = [
        r
        for r in state.get("accepted_risks", [])
        if r.source == "compliance" and r.rule in approved_rules
    ]
    update: dict[str, Any] = {
        "objections": [],
        "rulings": [],
        "assessments": [],
        "signoffs": [],
        "human_objections": [],
        "pending_rebuttals": [],
        "closed_human_objections": [],
        "closed_human_rulings": [],
        "board_settled": False,
        "debate_round": 0,
        "external_round": 0,
        "budget_conflict": None,
        "budget_decision": None,
        "error": None,
        "failed_stage": None,
        "stop_after_ideation": False,
        "clarification_round": 0,
        "stage_notes": Reset([]),
        "open_questions": Reset([]),
        "accepted_risks": Reset(kept),
    }
    if design := state.get("design"):
        update["design"] = design.model_copy(
            update={"records": [_reset_review(r) for r in design.records]}
        )
    if approach := state.get("approach_record"):
        update["approach_record"] = _reset_review(approach)
    if feasibility := state.get("feasibility_records"):
        update["feasibility_records"] = [_reset_review(r) for r in feasibility]
    return update
