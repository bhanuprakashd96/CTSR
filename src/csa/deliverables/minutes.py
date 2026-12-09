"""Review board minutes, written deterministically from the settled state: who attended, what
was discussed and ruled, the decisions, every dissent and the actions with owners."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from csa.deliverables.markdown import lit
from csa.graph.state import DesignState, effective_profile
from csa.review.stakeholders import (
    DEVILS_ADVOCATE,
    HUMAN_KEY,
    active_stakeholders,
    human_stakeholder,
    stakeholder,
)
from csa.schemas.manifest import Objection, Ruling

DEFAULT_OWNER = "solution_architect"
NO_OBJECTIONS = "No objections were raised."
NO_DISSENT = "No dissent recorded."
NO_ACTIONS = "No open actions."


def _title(key: str, state: DesignState) -> str:
    if key == HUMAN_KEY:
        return human_stakeholder(effective_profile(state)).title
    try:
        return stakeholder(key).title
    except KeyError:
        return f"{key.replace('_', ' ')} (process critic)"


def _objections(state: DesignState) -> list[Objection]:
    """Board objections and every human objection, open or closed, once each by id."""
    every = [
        *(state.get("objections") or []),
        *(state.get("human_objections") or []),
        *(state.get("closed_human_objections") or []),
    ]
    return list({o.id: o for o in every}.values())


def _attendees(state: DesignState) -> list[str]:
    active, _ = active_stakeholders(state["design"], state.get("brief"))
    keys = [s.key for s in active] + [DEVILS_ADVOCATE.key]
    keys += [o.raised_by for o in _objections(state)]
    keys += [s.stakeholder for s in state.get("signoffs") or []]
    return [_title(k, state) for k in dict.fromkeys(keys)]


def _agenda(state: DesignState) -> list[str]:
    records = [r for r in state["design"].records if not r.not_needed]
    return [
        f"Review of {len(records)} decision records ({state.get('debate_round', 0)} revision "
        "round(s) before settlement)",
        "Objections from stakeholders, process critics and the external stakeholder",
        "Arbiter rulings and rebuttals",
        "Sign-offs",
        "Accepted risks and follow-up actions",
    ]


def _rulings(state: DesignState) -> dict[str, Ruling]:
    given = [
        *(state.get("rulings") or []),
        *(state.get("closed_human_rulings") or []),
        *(state.get("pending_rebuttals") or []),
    ]
    return {r.objection_id: r for r in given}


def _discussion(state: DesignState) -> list[str]:
    rulings = _rulings(state)
    lines = []
    for o in _objections(state):
        where = o.record_id or o.target or "design"
        lines.append(f'- {o.id} ({lit(where)}) {_title(o.raised_by, state)}: "{lit(o.text)}"')
        if (r := rulings.get(o.id)) is None:
            lines.append("  - Ruling: none recorded.")
            continue
        lines.append(f"  - Ruling: {r.outcome}. {lit(r.reasoning)}")
        if r.rebuttal:
            lines.append(f"  - Rebuttal: {lit(r.rebuttal)}")
    return lines


def _decisions(state: DesignState) -> list[str]:
    return [
        f"- {r.id}: {r.chosen} [{r.review_status}]"
        for r in state["design"].records
        if not r.not_needed
    ]


def _utc(at: datetime) -> datetime:
    """`at` in UTC; a time without a zone is taken as UTC already."""
    return at.astimezone(UTC) if at.tzinfo else at


def _signoffs(state: DesignState) -> list[str]:
    return [
        f"- {_title(s.stakeholder, state)}: {s.status} at stage {s.stage} on "
        f"{_utc(s.at):%Y-%m-%d %H:%M} UTC"
        + (f" (open objections: {', '.join(s.objection_ids)})" if s.objection_ids else "")
        for s in state.get("signoffs") or []
    ]


def _dissent(state: DesignState) -> list[str]:
    on_records = [f'- {r.id}: "{lit(d)}"' for r in state["design"].records for d in r.dissent]
    on_rulings = [
        f'- ruling on {r.objection_id}: "{lit(d)}"'
        for r in _rulings(state).values()
        for d in r.dissent
    ]
    return on_records + on_rulings


def _open_objection_actions(state: DesignState) -> list[str]:
    rulings = _rulings(state)
    closed = {o.id for o in state.get("closed_human_objections") or []}
    actions = []
    for o in _objections(state):
        r = rulings.get(o.id)
        if o.id in closed or (r is not None and r.outcome == "overruled"):
            continue
        verb = "Revise the design for" if r is not None and r.outcome == "revise" else "Respond to"
        where = o.record_id or o.target or "design"
        actions.append(f"- {verb} {o.id} ({lit(where)}): {lit(o.text)} (owner: {DEFAULT_OWNER})")
    return actions


def _actions(state: DesignState) -> list[str]:
    actions = _open_objection_actions(state)
    actions += [
        f"- Resolve the withheld {s.stage} sign-off ({', '.join(s.objection_ids)}) "
        f"(owner: {s.stakeholder})"
        for s in state.get("signoffs") or []
        if s.status == "withheld"
    ]
    actions += [
        f"- Track accepted risk {r.id}: {r.text} (owner: {r.owner or DEFAULT_OWNER})"
        for r in state.get("accepted_risks") or []
    ]
    return actions


def _section(heading: str, lines: Sequence[str], empty: str) -> str:
    return f"## {heading}\n" + "\n".join(lines or [empty]) + "\n"


def write_minutes(state: DesignState) -> str:
    """The minutes of the architecture review as markdown. Objections and rulings are quoted as
    raised; nothing is softened or dropped."""
    brief = state.get("brief")
    title = f"# Architecture review minutes{f': {brief.goal}' if brief else ''}\n"
    agenda = [f"{i}. {item}" for i, item in enumerate(_agenda(state), 1)]
    return "\n".join(
        [
            title,
            _section("Attendees", [f"- {a}" for a in _attendees(state)], ""),
            _section("Agenda", agenda, ""),
            _section("Discussion", _discussion(state), NO_OBJECTIONS),
            _section("Decisions", _decisions(state), "No decisions recorded."),
            _section("Sign-offs", _signoffs(state), "No sign-offs recorded."),
            _section("Dissent", _dissent(state), NO_DISSENT),
            _section("Actions", _actions(state), NO_ACTIONS),
        ]
    )
