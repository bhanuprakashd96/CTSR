"""The architecture review board: one debate round per call. Stakeholders and process critics
object, the arbiter rules, and the board either sends the design back for revision or settles:
records get their review status and dissent, accountable stakeholders sign off, and the
review-derived risks are rebuilt."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.types import Command

from csa.cloud.pack import synthesis
from csa.context import RunContext
from csa.graph.state import DesignState, Reset, effective_profile
from csa.requirements.trace import TraceIndex
from csa.review.critics import catalog_notes, library_of, make_objection
from csa.review.fact_check import (
    FACT_CHECKER,
    ClaimVerdict,
    claim_items,
    fact_check_review,
    verdict_objections,
)
from csa.review.stakeholders import (
    DEVILS_ADVOCATE,
    RACI,
    RaisedObjection,
    Stakeholder,
    active_stakeholders,
    records_json,
    role_tools,
    stakeholder,
    stakeholder_review,
)
from csa.runtime.stage_cache import cached_run, payload_hash
from csa.schemas.base import Frozen
from csa.schemas.decision import CoverageArea, DecisionRecord
from csa.schemas.design import REVIEW_RISK_SOURCES, AcceptedRisk, SignOff
from csa.schemas.manifest import Objection, Ruling
from csa.standards.conformance import ControlAssessment
from csa.standards.guardrails import violation_rule
from csa.standards.model import StandardsPack

ARBITER = "arbiter"
PROMPT = "arbiter"
BOARD_PROMPT = "board"
INDEPENDENT_REVIEWER = "independent_reviewer"
MUST_RISK_OWNER = "enterprise_architect"
# A critic's objections withhold its owner's sign-off.
CRITIC_OWNERS = {
    "failure_mode_critic": "sre",
    "program_consistency_critic": MUST_RISK_OWNER,
    FACT_CHECKER: MUST_RISK_OWNER,
}
NO_RULING = "The arbiter gave no ruling; the objection stands."
NO_REBUTTAL = "The arbiter gave no rebuttal; the objection stands until you decide on it."
NOTHING_REVISED = "nothing was revised for this objection."


class ArbiterOutput(Frozen):
    rulings: list[Ruling] = []


class Rebuttal(Frozen):
    objection_id: str
    outcome: Literal["upheld", "revise"] = "upheld"
    rebuttal: str
    reasoning: str
    revised: str = ""


class RebuttalOutput(Frozen):
    rebuttals: list[Rebuttal] = []


class IndependentFinding(Frozen):
    record_id: str | None = None
    target: str | None = None
    text: str
    blocking: bool = True


class IndependentReviewOutput(Frozen):
    findings: list[IndependentFinding] = []


def objection_areas(
    objections: Sequence[Objection], state: DesignState, *, rerun_all: bool = True
) -> list[str]:
    """Coverage areas to re-design for these objections: a record's layer; for a target-only
    objection, the layers of the records the target maps to through the trace index. When
    nothing maps: every area, or none (the lead revises alone) when not `rerun_all`."""
    design = state["design"]
    index = TraceIndex(design, state.get("requirements") or [])
    layer_of = {r.id: r.layer for r in design.records}
    record_ids: set[str] = set()
    for o in objections:
        if o.record_id in layer_of:
            record_ids.add(o.record_id)
        elif o.target:
            record_ids.update(index.records_behind(o.target))
    areas = {layer_of[r] for r in record_ids if layer_of[r] is not None}
    return [a.value for a in CoverageArea if a in areas or (rerun_all and not areas)]


def _protected(o: Objection) -> bool:
    return o.is_human or o.severity == "must"


def _enforce(o: Objection, ruling: Ruling | None) -> Ruling:
    """One ruling per objection; a human or `must` objection is never overruled."""
    if ruling is None:
        outcome = "revise" if o.severity == "must" and not o.is_human else "upheld"
        return Ruling(objection_id=o.id, outcome=outcome, reasoning=NO_RULING)
    if ruling.outcome == "overruled" and _protected(o):
        kind = "a human" if o.is_human else "a must"
        return ruling.model_copy(
            update={
                "outcome": "upheld" if o.is_human else "revise",
                "reasoning": f"{ruling.reasoning} ({kind} objection cannot be overruled)",
            }
        )
    return ruling


def _system(ctx: RunContext) -> str:
    return str(ctx.prompts.get(PROMPT).text)


def _objections_json(objections: Sequence[Objection]) -> str:
    keep = {"id", "raised_by", "record_id", "target", "text", "severity", "is_human"}
    return json.dumps(
        [o.model_dump(mode="json", include=keep) for o in objections], separators=(",", ":")
    )


async def arbiter_rule(
    objections: Sequence[Objection], state: DesignState, ctx: RunContext
) -> list[Ruling]:
    """The arbiter's ruling on each objection, in objection order. A missing ruling leaves the
    objection standing; `must` and human objections are never overruled."""
    if not objections:
        return []
    user = (
        f"## Decision records\n{records_json(state['design'])}\n\n"
        f"## Objections to rule on\n{_objections_json(objections)}\n\n"
        "Rule on every objection: upheld, revise or overruled. A `must` objection and a human "
        "objection cannot be overruled."
    )
    system = _system(ctx)
    tools = role_tools(ctx, state, ARBITER)
    debate_round = state.get("debate_round", 0)
    out: ArbiterOutput = await cached_run(
        ctx,
        ARBITER,
        unit_key=f"arbiter_rule:r{debate_round}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=ArbiterOutput,
        extra_fingerprint=payload_hash([t.name for t in tools]),
        run_fn=lambda: ctx.runner.run(
            ARBITER, system=system, user=user, schema=ArbiterOutput, tools=tools
        ),
    )
    given = {r.objection_id: r for r in out.rulings}
    return [_enforce(o, given.get(o.id)) for o in objections]


async def arbiter_rebut(
    human_objections: Sequence[Objection], state: DesignState, ctx: RunContext
) -> list[Ruling]:
    """A rebuttal for every open human objection; never `overruled`. After a design re-run each
    rebuttal also states what was revised in response."""
    if not human_objections:
        return []
    rerun = state.get("external_round", 0) > 0
    user = (
        f"## Decision records\n{records_json(state['design'])}\n\n"
        "## Open objections from the external stakeholder and from stakeholders quoted in imported "
        f"documents (`raised_by` says who)\n{_objections_json(human_objections)}"
        "\n\nAnswer each with a rebuttal backed by evidence. You cannot overrule them."
    )
    if rerun:
        user += (
            f"\nThe design was re-run {state['external_round']} time(s) for these objections: "
            "in `revised`, say what was revised in response to each."
        )
    out: RebuttalOutput = await ctx.runner.run(
        ARBITER,
        system=_system(ctx),
        user=user,
        schema=RebuttalOutput,
        tools=role_tools(ctx, state, ARBITER),
    )
    given = {r.objection_id: r for r in out.rebuttals}
    rulings = []
    for o in human_objections:
        r = given.get(o.id)
        text = r.rebuttal if r else NO_REBUTTAL
        if rerun:
            revised = r.revised.strip() if r and r.revised.strip() else NOTHING_REVISED
            text = f"{text}\n\nRevised in response: {revised}"
        rulings.append(
            Ruling(
                objection_id=o.id,
                outcome=r.outcome if r else "upheld",
                reasoning=r.reasoning if r else NO_REBUTTAL,
                rebuttal=text,
            )
        )
    return rulings


def signoffs_for(state: DesignState, rulings: Sequence[Ruling]) -> list[SignOff]:
    """A sign-off from every accountable stakeholder of every RACI stage: `withheld` while any of
    its objections (or its critic's) is not overruled, else `signed`."""
    outcome = {r.objection_id: r.outcome for r in rulings}
    open_by: dict[str, list[str]] = {}
    for o in state.get("objections") or []:
        if o.is_human or outcome.get(o.id) == "overruled":
            continue
        open_by.setdefault(CRITIC_OWNERS.get(o.raised_by, o.raised_by), []).append(o.id)
    now = datetime.now(UTC)
    return [
        SignOff(
            stakeholder=key,
            stage=stage,
            status="withheld" if open_by.get(key) else "signed",
            objection_ids=open_by.get(key, []),
            at=now,
        )
        for stage, raci in RACI.items()
        for key in raci.a
    ]


def _quote(objections: Sequence[Objection]) -> str:
    return "; ".join(f'"{o.text}"' for o in objections)


def _record_ids(objections: Sequence[Objection]) -> list[str]:
    return list(dict.fromkeys(o.record_id for o in objections if o.record_id))


def _withheld_risks(
    signoffs: Sequence[SignOff], objections: Sequence[Objection]
) -> list[AcceptedRisk]:
    by_id = {o.id: o for o in objections}
    risks = []
    for s in signoffs:
        if s.status != "withheld":
            continue
        quoted = [by_id[i] for i in s.objection_ids]
        risks.append(
            AcceptedRisk(
                id=f"risk:signoff:{s.stakeholder}:{s.stage}",
                text=f"{stakeholder(s.stakeholder).title} withholds sign-off on {s.stage}: "
                f"{_quote(quoted)}",
                owner=s.stakeholder,
                source="signoff_withheld",
                record_ids=_record_ids(quoted),
            )
        )
    return risks


def _must_risks(objections: Sequence[Objection]) -> list[AcceptedRisk]:
    return [
        AcceptedRisk(
            id=f"risk:must:{o.id}",
            text=f'Unresolved must objection from {o.raised_by}: "{o.text}"',
            owner=MUST_RISK_OWNER,
            source="unresolved_must",
            record_ids=_record_ids([o]),
            blocking=True,
            rule=violation_rule(o.text),
        )
        for o in objections
        if o.severity == "must"
    ]


def _standards_risks(assessments: Sequence[ControlAssessment]) -> list[AcceptedRisk]:
    return [
        AcceptedRisk(
            id=f"risk:standards:{a.pack_id}:{a.control_id}",
            text=f"{a.pack_id}/{a.control_id} is assessed as {a.status}; risk accepted",
            owner=a.accepted_risk_owner or "",
            source="standards",
            record_ids=list(a.linked_ids),
            rule=a.control_id,
        )
        for a in assessments
        if a.status in ("partial", "gap") and a.accepted_risk_owner
    ]


def _revised_last_round(state: DesignState) -> set[str]:
    revised = {r.objection_id for r in state.get("rulings") or [] if r.outcome == "revise"}
    return {o.record_id for o in state.get("objections") or [] if o.id in revised and o.record_id}


def _settle_record(
    record: DecisionRecord,
    disputes: Sequence[Objection],
    rulings: dict[str, Ruling],
    revised: set[str],
) -> DecisionRecord:
    if disputes:
        dissent = [f"{o.raised_by}: {o.text}" for o in disputes]
        dissent += [d for o in disputes for d in rulings[o.id].dissent]
        return record.model_copy(update={"review_status": "arbiter_ruled", "dissent": dissent})
    status = "revised" if record.id in revised else "passed"
    return record.model_copy(update={"review_status": status, "dissent": []})


def _settlement(
    state: DesignState,
    agent: list[Objection],
    rulings: list[Ruling],
    assessments: list[ControlAssessment],
    notes: list[str],
) -> dict[str, Any]:
    by_id = {r.objection_id: r for r in rulings}
    revised = _revised_last_round(state)
    design = state["design"]
    records = [
        _settle_record(r, [o for o in agent if o.record_id == r.id], by_id, revised)
        for r in design.records
    ]
    signoffs = signoffs_for({**state, "objections": agent}, rulings)
    unresolved = [o for o in agent if by_id[o.id].outcome != "overruled"]
    fresh = (
        _withheld_risks(signoffs, agent) + _must_risks(unresolved) + _standards_risks(assessments)
    )
    kept = [r for r in state.get("accepted_risks") or [] if r.source not in REVIEW_RISK_SOURCES]
    seen = set(state.get("stage_notes") or [])
    return {
        "design": design.model_copy(update={"records": records}),
        "board_settled": True,
        "signoffs": signoffs,
        "accepted_risks": Reset(kept + fresh),
        "stage_notes": [f"review_board: {n}" for n in notes if f"review_board: {n}" not in seen],
    }


async def _run_critic(critic: Any, state: DesignState, ctx: RunContext) -> list[Objection]:
    found = critic(state, ctx)
    return list(await found if inspect.isawaitable(found) else found)


async def independent_review(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Optional Gate-9 adversarial review pass, enabled when `independent_reviewer` has a model
    override or `review.independent_review` is true."""
    enabled = (
        ctx.settings.review.independent_review
        or INDEPENDENT_REVIEWER in ctx.settings.models.overrides
    )
    if not enabled:
        return []
    design = state["design"]
    payload: dict[str, Any] = {
        "records": json.loads(records_json(design)),
        "views": [v.id for v in design.views],
        "api_endpoints": len(design.api_endpoints),
        "event_contracts": len(design.event_contracts),
        "data_stores": len(design.data_stores),
        "iam_bindings": len(design.iam_bindings),
        "slo_targets": len(design.slo_targets),
        "verification_cases": len(design.verification_cases),
    }
    if brief := state.get("brief"):
        payload["brief"] = brief.model_dump(mode="json")
    if cost := state.get("cost"):
        payload["cost"] = cost.model_dump(mode="json", exclude={"evidence"})
    user = (
        f"## Architecture package summary\n{json.dumps(payload, separators=(',', ':'))}\n\n"
        "Inspect for contradictions, unsupported claims, missing decisions, and technical "
        "feasibility gaps."
    )
    system = str(ctx.prompts.get(INDEPENDENT_REVIEWER).text)
    tools = role_tools(ctx, state, INDEPENDENT_REVIEWER)
    out: IndependentReviewOutput = await cached_run(
        ctx,
        INDEPENDENT_REVIEWER,
        unit_key=f"independent_review:r{state.get('debate_round', 0)}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=IndependentReviewOutput,
        extra_fingerprint=payload_hash([t.name for t in tools]),
        run_fn=lambda: ctx.runner.run(
            INDEPENDENT_REVIEWER,
            system=system,
            user=user,
            schema=IndependentReviewOutput,
            tools=tools,
        ),
    )
    from csa.review.critics import make_objection

    return [
        make_objection(
            INDEPENDENT_REVIEWER,
            f.text,
            record_id=f.record_id,
            target=f.target,
            severity="must" if f.blocking else "should",
        )
        for f in out.findings
    ]


class RuledObjection(RaisedObjection):
    ruling: Literal["upheld", "revise", "overruled"] = "upheld"
    reasoning: str = ""


class SeatReview(Frozen):
    seat: str
    objections: list[RuledObjection] = []
    assessments: list[ControlAssessment] = []


class BoardOutput(Frozen):
    seats: list[SeatReview] = []
    verdicts: list[ClaimVerdict] = []


def _seat_lines(seats: Sequence[Stakeholder], owned: dict[str, list[StandardsPack]]) -> str:
    lines = []
    for s in seats:
        controls = "".join(
            f"\n  - {p.id}/{c.id} [{c.severity}]: {c.title}. {c.summary}"
            for p in owned[s.key]
            for c in p.controls
        )
        lines.append(f"- `{s.key}` ({s.title}): {s.responsibilities}{controls}")
    return "## Seats (key, title, responsibilities, the controls each owns)\n" + "\n".join(lines)


def _board_user(state: DesignState, items: Sequence[dict[str, str]]) -> str:
    profile = effective_profile(state).model_dump_json(exclude_defaults=True)
    parts = [
        f"## Organisation profile\n{profile}",
        f"## Decision records\n{records_json(state['design'])}",
    ]
    if cost := state.get("cost"):
        parts.append(
            f"## Cost estimate (monthly USD)\n{cost.model_dump_json(exclude={'evidence'})}"
        )
    if human := state.get("human_objections"):
        parts.append(f"## Open human objections (cannot be overruled)\n{_objections_json(human)}")
    if items:
        parts.append(f"## Claims to check\n{json.dumps(items, separators=(',', ':'))}")
    return "\n\n".join(parts)


async def board_call(
    seats: Sequence[Stakeholder], state: DesignState, ctx: RunContext
) -> tuple[list[Objection], list[ControlAssessment], dict[str, Ruling]]:
    """The synthesis pipeline's board: every seat's objections and control assessments, the
    chair's ruling on each objection and the fact checker's verdicts, in one call. Returns the
    objections (fact-check ones included), the assessments kept for the packs each seat owns,
    and the rulings by objection id."""
    library = await library_of(ctx, state)
    owned = {s.key: [p for p in library if s.owns(p)] for s in seats}
    pairs, items = claim_items(state, ctx)
    system = "\n\n".join(
        [*(ctx.prompts.get(p).text for p in (BOARD_PROMPT, "stakeholder", PROMPT, FACT_CHECKER)),
         _seat_lines(seats, owned)]
    )  # fmt: skip
    user = _board_user(state, items)
    out: BoardOutput = await cached_run(
        ctx,
        ARBITER,
        unit_key=f"board:r{state.get('debate_round', 0)}:{payload_hash(user)[:12]}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=BoardOutput,
        run_fn=lambda: ctx.runner.run(ARBITER, system=system, user=user, schema=BoardOutput),
    )
    by_key = {s.key: s for s in seats}
    objections: list[Objection] = []
    assessments: list[ControlAssessment] = []
    rulings: dict[str, Ruling] = {}
    for review in out.seats:
        seat = by_key.get(review.seat)
        if seat is None:
            continue
        for o in review.objections:
            made = make_objection(
                seat.key, o.text, record_id=o.record_id, target=o.target, evidence=o.evidence
            )
            objections.append(made)
            reasoning = o.reasoning or NO_RULING
            rulings[made.id] = Ruling(objection_id=made.id, outcome=o.ruling, reasoning=reasoning)
        packs = {p.id for p in owned[seat.key]}
        assessments += [a for a in review.assessments if a.pack_id in packs]
    return [*objections, *verdict_objections(pairs, out.verdicts)], assessments, rulings


async def review_board_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    """One debate round. Revisions go back to design while `debate_round` is under the limit;
    otherwise the board settles and hands over to the external stakeholder."""
    debate_round = state.get("debate_round", 0)
    active, notes = active_stakeholders(state["design"], state.get("brief"))
    reviewers = [s for s in active if s.key != ARBITER] + [DEVILS_ADVOCATE]
    given: dict[str, Ruling] | None = None
    if synthesis(ctx):
        raised, assessments, given = await board_call(reviewers, state, ctx)
    else:
        reviews = await asyncio.gather(*(stakeholder_review(s, state, ctx) for s in reviewers))
        raised = [o for objections, _ in reviews for o in objections]
        assessments = [a for _, found in reviews for a in found]
    reviewed: DesignState = {**state, "assessments": assessments}
    checks = [_run_critic(c, reviewed, ctx) for c in ctx.critics]
    if given is None:
        checks += [independent_review(reviewed, ctx), fact_check_review(reviewed, ctx)]
    found, catalog = await asyncio.gather(asyncio.gather(*checks), catalog_notes(reviewed, ctx))
    raised += [o for objections in found for o in objections]
    notes = [*notes, *catalog]
    agent = list({o.id: o for o in raised}.values())
    human = list(state.get("human_objections") or [])
    rulings = (
        await arbiter_rule(agent, state, ctx)
        if given is None
        else [_enforce(o, given.get(o.id)) for o in agent]
    )
    update: dict[str, Any] = {
        "objections": [*agent, *human],
        "rulings": rulings,
        "assessments": assessments,
    }
    revise = [o for o, r in zip(agent, rulings, strict=True) if r.outcome == "revise"]
    if revise and debate_round < ctx.settings.review.max_debate_rounds:
        update |= {
            "rerun_areas": objection_areas(
                revise, state, rerun_all=ctx.settings.review.rerun_all_for_unmapped
            ),
            "debate_round": debate_round + 1,
            "board_settled": False,
        }
        return Command(goto="cloud_design", update=update)
    update |= _settlement(state, agent, rulings, assessments, notes)
    return Command(goto="external_rebut" if human else "external_review", update=update)
