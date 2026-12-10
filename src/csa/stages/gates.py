"""Human pause nodes of the framing stage. Each is its own node, reads only state written before
it, and validates the resume payload: an invalid one re-interrupts with the validation error."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from langchain_core.messages import AIMessage
from langgraph.config import get_config, get_store
from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import ValidationError, field_validator, model_validator

from csa.cloud.profiles import tools_for
from csa.context import RunContext
from csa.graph.routing import outputs_after
from csa.graph.state import DesignState, Reset, effective_profile, refine_reset
from csa.grounding.freshness import revalidate
from csa.program.service import projects_from_proposal
from csa.requirements.intake import (
    IntakeResult,
    PlacementDecision,
    apply_intake,
    classify_intake,
    program_id_for,
)
from csa.requirements.registry import RequirementRegistry
from csa.requirements.trace import TraceIndex
from csa.review.stakeholders import HUMAN_KEY
from csa.schemas.base import Frozen
from csa.schemas.design import AcceptedRisk, ExceptionApproval
from csa.stages.cost_review import cost_driving_areas, expected_monthly_usd

M = TypeVar("M", bound=Frozen)
PLACEMENT = "requirement_placement"
BUDGET_GATE = "budget_gate"


async def reopen(state: DesignState, ctx: RunContext) -> dict[str, Any]:
    """The common path of every re-run: re-validate stale evidence, reset review and gate state,
    reopen as draft, and keep the still-open objections imported from real stakeholders."""
    design, flags = state.get("design"), list[str]()
    if design is not None:
        design, flags = await revalidate(design, tools_for(ctx, design.cloud), ctx.settings)
    update = refine_reset({**state, "design": design} if design else state)
    imported = [o for o in state.get("human_objections") or [] if o.raised_by != HUMAN_KEY]
    return {
        **update,
        "status": "draft",
        "human_objections": imported,
        "stage_notes": Reset([f"refine: {f}" for f in flags]),
    }


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'payload'}: {e['msg']}" for e in error.errors()
    )


def ask(payload: dict[str, Any], model: type[M]) -> M:
    """Pause with `payload` until the resume value validates as `model`."""
    current = payload
    while True:
        answer = interrupt(current)
        try:
            return model.model_validate(answer)
        except ValidationError as err:
            current = {**payload, "error": _describe(err)}


class MissingFactsAnswer(Frozen):
    answer: str

    @model_validator(mode="before")
    @classmethod
    def _plain_text(cls, data: Any) -> Any:
        return {"answer": data} if isinstance(data, str) else data

    @field_validator("answer")
    @classmethod
    def _not_blank(cls, answer: str) -> str:
        if not answer.strip():
            raise ValueError("the answer is blank")
        return answer.strip()


class DecompositionDecision(Frozen):
    decision: Literal["approve", "edit", "reject"]
    projects: list[dict[str, Any]] = []

    @model_validator(mode="after")
    def _edit_needs_projects(self) -> DecompositionDecision:
        if self.decision == "edit" and not self.projects:
            raise ValueError("an edit needs a non-empty projects list")
        return self


class ComplianceDecision(Frozen):
    decision: Literal["change_requirement", "approved_exception", "stop"]
    requirement: str | None = None
    rule: str | None = None
    rules: list[str] = []
    approver: str | None = None
    reason: str | None = None

    @property
    def approved_rules(self) -> list[str]:
        return self.rules or ([self.rule] if self.rule else [])

    @model_validator(mode="after")
    def _has_what_the_decision_needs(self) -> ComplianceDecision:
        if self.decision == "change_requirement" and not (self.requirement or "").strip():
            raise ValueError("change_requirement needs the changed requirement text")
        if self.decision == "approved_exception" and not (
            self.approved_rules and self.approver and self.reason
        ):
            raise ValueError("approved_exception needs a rule, an approver and a reason")
        return self


class ReviewGateAck(Frozen):
    decision: Literal["continue"] = "continue"

    @model_validator(mode="before")
    @classmethod
    def _plain_text(cls, data: Any) -> Any:
        return {"decision": data} if isinstance(data, str) else data


async def ask_missing_facts_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    questions = list(state["brief"].missing_critical)
    reply = ask({"type": "missing_facts", "questions": questions}, MissingFactsAnswer)
    answer = reply.answer.strip()
    current = state["requirement"]
    marker = f"Clarification: {answer}"
    updated = current if marker in current else f"{current}\n\n{marker}"
    return Command(
        update={
            "requirement": updated,
            "clarification_round": state.get("clarification_round", 0) + 1,
            "clarified": True,
        },
        goto="framing",
    )


async def decomposition_gate_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    scope = state["scope"]
    payload = {
        "type": "decomposition_proposal",
        "projects": scope.proposed_projects,
        "interfaces": scope.interfaces,
        "rationale": scope.rationale,
    }
    reply = ask(payload, DecompositionDecision)
    if reply.decision == "reject":
        approved: dict[str, Any] = {"decision": "reject", "projects": [], "interfaces": []}
    else:
        projects = reply.projects if reply.decision == "edit" else scope.proposed_projects
        approved = {
            "decision": reply.decision,
            "projects": projects,
            "interfaces": scope.interfaces,
        }
    goto = "compliance_gate" if state.get("compliance_block") else "register_requirements"
    update = {"approved_decomposition": approved, **await _start_program(state, ctx, approved)}
    return Command(update=update, goto=goto)


async def _start_program(
    state: DesignState, ctx: RunContext, approved: dict[str, Any]
) -> dict[str, Any]:
    """An approved split becomes a program whose first project (in dependency order) is this
    run's project; the run continues with it. The program id derives from the project id, so a
    re-executed gate reuses the program."""
    if ctx.programs is None or not approved["projects"]:
        return {}
    store, project_id = get_store(), state["project_id"]
    program_id = f"program-{project_id}"
    program = await ctx.programs.get(store, program_id)
    if program is None:
        projects, links = projects_from_proposal(
            approved["projects"], approved["interfaces"], project_id
        )
        goal = state["brief"].goal if state.get("brief") else state["requirement"]
        program = await ctx.programs.create(store, goal, projects, links, program_id=program_id)
    first = program.projects[0]
    note = (
        f"program {program.id}: designing {first.title} first, "
        f"of {len(program.projects)} projects in dependency order"
    )
    return {"program_id": program.id, "stage_notes": [note]}


def _exception_updates(
    reply: ComplianceDecision, state: DesignState
) -> tuple[list[ExceptionApproval], list[AcceptedRisk]]:
    already = {e.rule for e in state.get("exceptions", [])}
    now = datetime.now(UTC)
    rules = [r for r in dict.fromkeys(reply.approved_rules) if r not in already]
    approver, reason = reply.approver or "", reply.reason or ""
    exceptions = [
        ExceptionApproval(id=f"exc:{r}", rule=r, approver=approver, reason=reason, at=now)
        for r in rules
    ]
    risks = [
        AcceptedRisk(
            id=f"risk:compliance:{r}",
            text=reason,
            owner=approver,
            source="compliance",
            record_ids=[],
            rule=r,
        )
        for r in rules
    ]
    return exceptions, risks


async def compliance_gate_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    block = state["compliance_block"]
    origin = block["origin"]
    payload = {
        "type": "compliance_conflict",
        "origin": origin,
        "violations": list(block.get("violations", [])),
        "options": ["change_requirement", "approved_exception", "stop"],
    }
    reply = ask(payload, ComplianceDecision)
    cleared: dict[str, Any] = {"compliance_block": None}
    if reply.decision == "stop":
        update = {**cleared, "error": "stopped at compliance gate", "status": "incomplete"}
        return Command(update=update, goto="composer")
    if reply.decision == "change_requirement":
        update = {
            **cleared,
            **outputs_after("framing"),
            "requirement": reply.requirement,
            "approved_decomposition": None,
        }
        return Command(update=update, goto="framing")
    exceptions, risks = _exception_updates(reply, state)
    update = {**cleared, "exceptions": exceptions, "accepted_risks": risks}
    return Command(
        update=update, goto="register_requirements" if origin == "framing" else "cost_review"
    )


class BudgetDecision(Frozen):
    action: Literal["accept_overrun", "new_budget", "reduce_scope"]
    owner: str = "requester"
    monthly_usd: float | None = None
    text: str | None = None

    @field_validator("text")
    @classmethod
    def _stripped(cls, text: str | None) -> str | None:
        return text.strip() if text is not None else None

    @model_validator(mode="after")
    def _has_what_the_action_needs(self) -> BudgetDecision:
        if self.action == "new_budget" and not (self.monthly_usd and self.monthly_usd > 0):
            raise ValueError("new_budget needs a positive monthly_usd")
        if self.action == "reduce_scope" and not (self.text or "").strip():
            raise ValueError("reduce_scope needs the scope reduction text")
        return self


async def budget_gate_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    conflict = state["budget_conflict"]
    gap = conflict["gap_usd"]
    cost = state.get("cost")
    expected = (
        expected_monthly_usd(cost) if cost is not None else conflict.get("estimated_monthly_usd")
    )
    payload: dict[str, Any] = {
        "type": "budget_infeasible",
        "origin": conflict.get("origin", "cost_review"),
        "gap_usd": gap,
        "cheapest_option": conflict["cheapest_option"],
        "budget_monthly_usd": effective_profile(state).budget_monthly_usd,
        "expected_monthly_usd": expected,
        "options": ["accept_overrun", "new_budget", "reduce_scope"],
    }
    if reason := conflict.get("reason"):
        payload["reason"] = reason
    reply = ask(payload, BudgetDecision)
    if reply.action == "accept_overrun":
        risk = AcceptedRisk(
            id=f"risk:budget:{gap:.2f}",
            text=f"Expected monthly cost exceeds the budget by ${gap:,.2f}; overrun accepted.",
            owner=reply.owner,
            source="budget",
            record_ids=[],
        )
        decision = {"action": "accept_overrun", "accepted_gap_usd": gap}
        kept = [r for r in state.get("accepted_risks") or [] if r.source != "budget"]
        return Command(
            update={
                "accepted_risks": Reset([*kept, risk]),
                "budget_decision": decision,
                "budget_conflict": None,
            },
            goto="review_board" if state.get("design") is not None else "cloud_design",
        )
    if reply.action == "new_budget":
        design = state.get("design")
        areas = (
            cost_driving_areas(cost, design) if (cost is not None and design is not None) else []
        )
        return Command(
            update={
                "budget_conflict": None,
                "budget_decision": {"action": "new_budget", "monthly_usd": reply.monthly_usd},
                "profile_overrides": {
                    **state.get("profile_overrides", {}),
                    "budget_monthly_usd": reply.monthly_usd,
                },
                **outputs_after("cloud_design"),
                "rerun_areas": [a.value for a in areas] or None,
                "start_stage": "cloud_design",
            },
            goto="cloud_design",
        )
    result = await classify_intake(
        reply.text or "",
        RequirementRegistry(state["org_id"]),
        ctx,
        store=get_store(),
        project_id=state["project_id"],
    )
    return Command(
        update={
            "budget_decision": {"action": "reduce_scope", "text": reply.text},
            "intake_result": result,
            "reopen_notes": None,
            "approved_decomposition": None,
            "rerun_areas": None,
            "start_stage": None,
        },
        goto=PLACEMENT,
    )


def _placement_payload(result: IntakeResult) -> dict[str, Any]:
    return {
        "type": "requirement_placement",
        "requirement": result.requirement_text,
        "placement": result.placement,
        "target_project_id": result.target_project_id,
        "target_program_id": result.target_program_id,
        "rationale": result.rationale,
        "related": [r.model_dump() for r in result.related],
        "conflicts": [
            {
                "requirement_id": r.requirement_id,
                "existing": r.text,
                "new": result.requirement_text,
                "reason": r.reason,
            }
            for r in result.conflicts
        ],
        "options": ["accept", "edit", "reject"],
    }


def _final(
    result: IntakeResult, decision: PlacementDecision, here: str, new_id: str, program: str | None
) -> IntakeResult:
    """The placement to apply: the human's edit over the proposal, with every target filled in.
    A new project or program member is this run's project (`new_id` is `here` on a first run).
    An existing project keeps its program (`program` is this run's); a new project has none."""
    edited = decision.decision == "edit"
    placement = decision.placement if edited and decision.placement else result.placement
    if placement == "existing_project":
        target = decision.target_project_id or result.target_project_id or here
    else:
        target = new_id
    final = result.model_copy(
        update={
            "placement": placement,
            "target_project_id": target,
            "target_program_id": decision.target_program_id or result.target_program_id,
        }
    )
    if placement == "program_member":
        return final.model_copy(update={"target_program_id": program_id_for(final, target)})
    if placement == "existing_project":
        known = [r.program_id for r in final.related if r.project_id == target and r.program_id]
        kept = program if target == here else None
        return final.model_copy(update={"target_program_id": kept or next(iter(known), None)})
    return final.model_copy(update={"target_program_id": None})


def _rerun_areas(state: DesignState, changed: list[str]) -> list[str] | None:
    """Areas the change reaches by its trace, merged with those of changes already queued this
    turn; None means every area."""
    design, mine = state.get("design"), None
    if design is not None and changed:
        impacted, _ = TraceIndex(design, state.get("requirements") or []).impact(changed)
        mine = [a.value for a in impacted] or None
    if not state.get("start_stage"):
        return mine
    queued = state.get("rerun_areas")
    return None if queued is None or mine is None else list(dict.fromkeys([*queued, *mine]))


def _ended(state: DesignState, text: str, update: dict[str, Any] | None = None) -> Command[Any]:
    """Replies, then runs any change already queued this turn, else ends the turn."""
    start = state.get("start_stage")
    update = {**(update or {}), "messages": [AIMessage(content=text)]}
    return Command(update=update, goto=start or END)


def _placement_key(state: DesignState, text: str) -> str:
    """Idempotency key of one placement: the run and the requirement text, so a second placement
    in the same run (another scope reduction) registers its own requirement."""
    digest = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:16]
    thread = get_config()["configurable"]["thread_id"]
    return f"{thread}:{state.get('run_seq', 0)}:intake:{digest}"


def _rejected(state: DesignState, result: IntakeResult, is_change: bool) -> Command[Any]:
    """A rejected scope reduction asks the budget question again; a rejected change is dropped
    and leaves the design as it was; a rejected first placement is designed on its own."""
    if _is_scope_cut(state):
        text = "The scope reduction was not applied; choose again how to resolve the budget gap."
        return Command(
            update={"messages": [AIMessage(content=text)], "intake_result": None},
            goto=BUDGET_GATE,
        )
    if is_change:
        text = "The change was not applied; the existing requirements stand."
        return _ended(state, text, {"reopen_notes": None, "intake_result": None})
    return Command(update={"intake_result": result}, goto="framing")


def _is_scope_cut(state: DesignState) -> bool:
    # A refine change defers its reopen (reopen_notes is a list); the budget gate sets None.
    deferred = state.get("reopen_notes") is not None
    return not deferred and (state.get("budget_decision") or {}).get("action") == "reduce_scope"


async def _reopened(state: DesignState, ctx: RunContext) -> dict[str, Any]:
    """The reopen a refine change deferred until its placement was accepted, if any."""
    notes = state.get("reopen_notes")
    if notes is None:
        return {}
    update = await reopen(state, ctx)
    return {**update, "stage_notes": Reset([*update["stage_notes"].items, *notes])}


async def requirement_placement_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    """Confirms where a new or changed requirement belongs, applies it, and routes the run. A
    change to an existing design, or a requirement related to existing ones, pauses for the
    human; a conflict always shows both texts. On a first run the placement only decides where
    the run's project sits (framing registers its requirements). A change from refine reopens
    the design only once its placement is accepted."""
    result: IntakeResult = state["intake_result"]
    is_change = bool(state.get("requirements") or state.get("design"))
    here = state["project_id"]
    if is_change or result.related:
        decision = ask(_placement_payload(result), PlacementDecision)
    else:
        decision = PlacementDecision(decision="accept")
    if decision.decision == "reject":
        return _rejected(state, result, is_change)
    run_key = _placement_key(state, result.requirement_text)
    new_id = str(uuid.uuid5(uuid.NAMESPACE_URL, run_key)) if is_change else here
    final = _final(result, decision, here, new_id, state.get("program_id"))
    target = final.target_project_id
    changed = await apply_intake(
        final, decision, RequirementRegistry(state["org_id"]), ctx.programs,
        store=get_store(), idem_key=run_key, register=is_change or target != here,
    )  # fmt: skip
    update: dict[str, Any] = {"intake_result": final, "reopen_notes": None}
    if final.target_program_id or target != here:
        update["program_id"] = final.target_program_id
    if target != here and final.placement == "existing_project":
        text = f"Placed in project {target}; refine that project to design it."
        return _ended(state, text, update)
    if target != here:
        update |= refine_reset(state)
        update |= await _reopened(state, ctx)
        update |= {
            "project_id": target,
            "requirement": final.requirement_text,
            "design": None,
            "requirements": [],
            "approaches": [],
            "approach_record": None,
            "stop_after_ideation": False,
            "complexity": None,
            "feasibility_records": [],
            "cost": None,
            "pillar_review": [],
            "plan": None,
            "package_path": None,
            "manifest": None,
            "version": None,
            "compliance_block": None,
            "budget_decision": None,
            "approved_decomposition": None,
            "clarification_round": 0,
            "accepted_risks": Reset([]),
            "exceptions": Reset([]),
            "rerun_areas": None,
            "start_stage": "framing",
        }
        return Command(update=update, goto="framing")
    if not is_change:
        return Command(update=update, goto="framing")
    if not changed:
        ids = ", ".join(r.requirement_id for r in final.related)
        return _ended(state, f"Already covered by {ids}; nothing to change.", update)
    return Command(update=update | await _reopened(state, ctx) | _rerun(state, final, changed),
                   goto="framing")  # fmt: skip


def _rerun(state: DesignState, final: IntakeResult, changed: list[str]) -> dict[str, Any]:
    label = "Requirement change"
    if _is_scope_cut(state):
        label = "Scope reduction"
    elif final.withdraws:
        label = "Withdrawn requirement"
    return {
        **outputs_after("framing"),
        "requirement": f"{state.get('requirement', '')}\n\n{label}: {final.requirement_text}",
        "rerun_areas": _rerun_areas(state, changed),
        "start_stage": "framing",
    }


def review_gate(stage: str) -> Callable[..., Awaitable[dict[str, Any]]]:
    """A pass-through node that pauses for the human when `stage` is listed in `review_gates`."""

    async def node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        if stage in state.get("review_gates", []):
            ask({"type": "review_gate", "stage": stage}, ReviewGateAck)
        return {}

    node.__name__ = f"review_gate_{stage}"
    return node
