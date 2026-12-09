"""The human external stakeholder (spec §10b): the rebuttal node, and the pause node where the
human approves, objects, accepts or rejects rebuttals, or dismisses objections. The pause node
only reads state and never calls a model."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.types import Command
from pydantic import field_validator, model_validator

from csa.context import RunContext
from csa.graph.state import DesignState, effective_profile
from csa.review.board import arbiter_rebut, objection_areas
from csa.review.stakeholders import HUMAN_KEY
from csa.schemas.base import Frozen
from csa.schemas.design import AcceptedRisk, SignOff
from csa.schemas.manifest import Objection, Ruling
from csa.stages.gates import ask

HUMAN_ID = re.compile(r"^human:(\d+)$")
IDS_NEEDED = ("accept_rebuttal", "reject_rebuttal", "dismiss")


class HumanItem(Frozen):
    record_id: str | None = None
    target: str | None = None
    text: str

    @field_validator("text")
    @classmethod
    def _not_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("the objection text is blank")
        return text.strip()

    @model_validator(mode="after")
    def _has_subject(self) -> HumanItem:
        if not (self.record_id or self.target):
            raise ValueError("an objection needs a record_id or a target")
        return self


class ExternalDecision(Frozen):
    decision: Literal["approve", "object", "accept_rebuttal", "reject_rebuttal", "dismiss"]
    items: list[HumanItem] = []
    ids: list[str] = []

    @model_validator(mode="after")
    def _has_what_the_decision_needs(self) -> ExternalDecision:
        if self.decision == "object" and not self.items:
            raise ValueError("object needs a non-empty items list")
        if self.decision in IDS_NEEDED and not self.ids:
            raise ValueError(f"{self.decision} needs the objection ids")
        return self


def final_blockers(state: DesignState) -> list[str]:
    """Why the package cannot be `final`: no signed external sign-off, an open human objection,
    or a blocking risk whose rule no `ExceptionApproval` covers. Empty when it can."""
    out: list[str] = []
    if not any(
        s.stakeholder == HUMAN_KEY and s.status == "signed" for s in state.get("signoffs") or []
    ):
        out.append("the external stakeholder has not signed the design")
    approved = {e.rule for e in state.get("exceptions") or []}
    for r in state.get("accepted_risks") or []:
        if r.source == "human_open":
            out.append(f"open human objection: {r.text}")
        elif r.blocking and r.rule not in approved:
            out.append(f"blocking risk {r.rule or r.id}: {r.text}")
    return out


def _human_open(state: DesignState, objections: Sequence[Objection]) -> dict[str, Any]:
    """Records the still-open objections as `human_open`: on their records and as risks."""
    if not objections:
        return {}
    title = effective_profile(state).external_stakeholder_title
    targeted = {o.record_id for o in objections if o.record_id}
    design = state["design"]
    records = [
        r.model_copy(update={"review_status": "human_open"}) if r.id in targeted else r
        for r in design.records
    ]
    risks = [
        AcceptedRisk(
            id=f"risk:human_open:{o.id}",
            text=f'{title} objection still open: "{o.text}"',
            owner=title,
            source="human_open",
            record_ids=[o.record_id] if o.record_id else [],
        )
        for o in objections
    ]
    return {"design": design.model_copy(update={"records": records}), "accepted_risks": risks}


def _summary(state: DesignState) -> str:
    lines = [
        f"- {r.id} ({r.layer.value if r.layer else r.stage}): {r.chosen} [{r.review_status}]"
        for r in state["design"].records
        if not r.not_needed
    ]
    risks = state.get("accepted_risks") or []
    lines.append(f"Accepted risks: {len(risks)} ({sum(r.blocking for r in risks)} blocking)")
    return "\n".join(lines)


def _decide(payload: dict[str, Any], open_ids: Collection[str]) -> ExternalDecision:
    current = payload
    while True:
        reply = ask(current, ExternalDecision)
        unknown = [i for i in reply.ids if i not in open_ids]
        if not unknown:
            return reply
        current = {**payload, "error": f"unknown objection ids: {', '.join(unknown)}"}


def _new_objections(items: Sequence[HumanItem], existing: Sequence[Objection]) -> list[Objection]:
    taken = [int(m.group(1)) for o in existing if (m := HUMAN_ID.match(o.id))]
    start = max(taken, default=0) + 1
    return [
        Objection(
            id=f"human:{start + i}",
            raised_by=HUMAN_KEY,
            record_id=item.record_id,
            target=item.target,
            text=item.text,
            evidence=[],
            is_human=True,
        )
        for i, item in enumerate(items)
    ]


def _archive_closed(
    state: DesignState, closed: Sequence[Objection], rebuttals: Sequence[Ruling]
) -> dict[str, Any]:
    """Keeps closed human objections and their rebuttals (the minutes read them) once the open
    lists are cleared."""
    ids = {o.id for o in closed}
    return {
        "closed_human_objections": [*(state.get("closed_human_objections") or []), *closed],
        "closed_human_rulings": [
            *(state.get("closed_human_rulings") or []),
            *(r for r in rebuttals if r.objection_id in ids),
        ],
    }


async def external_review_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    open_ = list(state.get("human_objections") or [])
    if not state.get("external_review", ctx.settings.review.external_review_default):
        return Command(goto="planning", update=_human_open(state, open_))
    rebuttals = list(state.get("pending_rebuttals") or [])
    payload = {
        "type": "external_stakeholder_review",
        "title": effective_profile(state).external_stakeholder_title,
        "summary": _summary(state),
        "open": [o.model_dump(mode="json") for o in open_],
        "rebuttals": [r.model_dump(mode="json") for r in rebuttals],
    }
    reply = _decide(payload, {o.id for o in open_})
    chosen = set(reply.ids)
    if reply.decision == "approve":
        signed = SignOff(
            stakeholder=HUMAN_KEY, stage="final", status="signed", objection_ids=[],
            at=datetime.now(UTC),
        )  # fmt: skip
        update: dict[str, Any] = {
            "human_objections": [],
            "pending_rebuttals": [],
            "signoffs": [*(state.get("signoffs") or []), signed],
            **_archive_closed(state, open_, rebuttals),
        }
        return Command(goto="planning", update=update)
    if reply.decision == "object":
        closed = state.get("closed_human_objections") or []
        added = _new_objections(reply.items, [*open_, *closed])
        return Command(goto="external_rebut", update={"human_objections": [*open_, *added]})
    if reply.decision in ("accept_rebuttal", "dismiss"):
        remaining = [o for o in open_ if o.id not in chosen]
        update = {
            "human_objections": remaining,
            "pending_rebuttals": [r for r in rebuttals if r.objection_id not in chosen],
            **_archive_closed(state, [o for o in open_ if o.id in chosen], rebuttals),
        }
        return Command(goto="external_review" if remaining else "planning", update=update)
    external_round = state.get("external_round", 0)
    if external_round < ctx.settings.review.max_external_rounds:
        rejected = [o for o in open_ if o.id in chosen]
        update = {
            "rerun_areas": objection_areas(
                rejected, state, rerun_all=ctx.settings.review.rerun_all_for_unmapped
            ),
            "external_round": external_round + 1,
            "pending_rebuttals": [],
            "debate_round": 0,
            "board_settled": False,
        }
        return Command(goto="cloud_design", update=update)
    return Command(goto="planning", update=_human_open(state, open_))


async def external_rebut_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    """Rebut every open human objection, so the human sees each rebuttal before deciding."""
    rulings = await arbiter_rebut(state.get("human_objections") or [], state, ctx)
    return Command(goto="external_review", update={"pending_rebuttals": rulings})
