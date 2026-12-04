"""Human pause nodes of the framing stage. Each is its own node, reads only state written before
it, and validates the resume payload: an invalid one re-interrupts with the validation error."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from langgraph.types import Command, interrupt
from pydantic import ValidationError, field_validator, model_validator

from csa.context import RunContext
from csa.graph.state import DesignState
from csa.schemas.base import Frozen
from csa.schemas.design import AcceptedRisk, ExceptionApproval

M = TypeVar("M", bound=Frozen)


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
    return Command(
        update={
            "requirement": f"{state['requirement']}\n\nClarification: {reply.answer}",
            "clarification_round": state.get("clarification_round", 0) + 1,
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
    return Command(update={"approved_decomposition": approved}, goto=goto)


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
        update = {**cleared, "requirement": reply.requirement, "approved_decomposition": None}
        return Command(update=update, goto="framing")
    exceptions, risks = _exception_updates(reply, state)
    update = {**cleared, "exceptions": exceptions, "accepted_risks": risks}
    return Command(
        update=update, goto="register_requirements" if origin == "framing" else "cost_review"
    )


def review_gate(stage: str) -> Callable[..., Awaitable[dict[str, Any]]]:
    """A pass-through node that pauses for the human when `stage` is listed in `review_gates`."""

    async def node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
        if stage in state.get("review_gates", []):
            ask({"type": "review_gate", "stage": stage}, ReviewGateAck)
        return {}

    node.__name__ = f"review_gate_{stage}"
    return node
