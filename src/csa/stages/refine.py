"""Refine: classifies an architect's message about an existing design. A question or a first
challenge is answered from the records and ends the turn; every other kind reopens the design
(re-validated, reset, draft) and re-runs from its earliest affected stage."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_store
from langgraph.graph import END
from langgraph.types import Command
from pydantic import ValidationError

from csa.config import Settings, model_for
from csa.context import RunContext
from csa.deliverables.package import all_records
from csa.graph.routing import STAGES, outputs_after, start_stage_for
from csa.graph.state import (
    ConstraintDelta,
    DesignState,
    RefinementKind,
    Reset,
    design_cloud,
    effective_profile,
)
from csa.hooks.evidence import UNVERIFIED
from csa.memory.documents import DocumentInsight, DocumentRejected, import_document
from csa.memory.versions import list_versions
from csa.requirements.intake import IntakeResult, classify_intake
from csa.requirements.registry import RequirementRegistry
from csa.requirements.trace import TraceIndex
from csa.runtime.attempts import build_model, timeout_for
from csa.schemas.base import Frozen
from csa.schemas.decision import DecisionRecord
from csa.schemas.manifest import Objection
from csa.schemas.profile import OrgProfile
from csa.skills.registry import load_skill_tool, skills_prompt_section
from csa.stages.cost_review import cost_driving_areas
from csa.stages.gates import PLACEMENT, reopen
from csa.stages.intake import latest_human_text
from csa.standards.conformance import impacted_by_standards

ROLE = "refine"
OPTIONAL_TOOLS = ("search_documents", "search_standards")
CONCERN_START = "review_board"
IMPORTED = "imported:"
CONSTRAINT_KINDS = ("constraint", "stakeholder_decision")
ANSWERED: frozenset[str] = frozenset({"question", "component_challenge"})
FORK_HINT = (
    "A 'what if' variant is made from a checkpoint so this design stays untouched: run "
    "`csa fork --thread <thread> --checkpoint <checkpoint> [--set key=value]`."
)
DELTA_ASK = (
    "Extract the constraint change as a ConstraintDelta: `kind` is the constraint, `changes` maps "
    "organisation-profile fields to their new values. Use only these field names: {fields}. "
    "For a list or mapping field, give its full new value: the current values you keep plus the "
    "change, because each value replaces the current one.\n"
    "Current organisation profile:\n{profile}"
)


class RefineOutput(Frozen):
    kind: RefinementKind
    answer: str = ""
    record_id: str | None = None
    requirement_ids: list[str] = []


def refine_middleware(settings: Settings) -> list[AgentMiddleware]:
    """The refine role's extra middleware: long conversations are summarised for the model."""
    cfg = settings.refinement
    return [
        SummarizationMiddleware(
            build_model(
                settings,
                model_for(settings, ROLE, "fast"),
                tier="fast",
                timeout_s=timeout_for(settings, ROLE),
            ),
            trigger=("tokens", cfg.summarize_trigger_tokens),
            keep=("messages", cfg.summarize_keep_messages),
        )
    ]


def _record_json(r: DecisionRecord) -> dict[str, Any]:
    return {
        "id": r.id,
        "stage": r.stage,
        "layer": r.layer.value if r.layer else None,
        "chosen": r.chosen,
        "why": r.why,
        "alternatives": [a.model_dump() for a in r.alternatives],
        "flips_when": r.flips_when,
        "review_status": r.review_status,
        "requirement_ids": r.requirement_ids,
        "evidence": [{"claim": e.claim, "url": str(e.source_url)} for e in r.evidence],
    }


async def _context(state: DesignState) -> tuple[str, list[str]]:
    """The model's view of the design, and this project's standards-change notes."""
    store, org, project = get_store(), state["org_id"], state["project_id"]
    versions = [
        {"version": v.version, "status": v.status, "change": v.change_summary}
        for v in await list_versions(store, org, project)
    ]
    impacted = [
        f"impacted by standards change: {', '.join(ids)}"
        for pid, ids in await impacted_by_standards(store, org)
        if pid == project
    ]
    parts = {
        "decision_records": [_record_json(r) for r in all_records(state)],
        "requirements": [
            {"id": r.id, "text": r.text, "status": r.status}
            for r in state.get("requirements") or []
        ],
        "versions": versions,
        "notes": impacted,
    }
    return json.dumps(parts, separators=(",", ":"), default=str), impacted


def _record(state: DesignState, record_id: str | None) -> DecisionRecord | None:
    return next((r for r in all_records(state) if r.id == record_id), None)


def _reasons(state: DesignState, record: DecisionRecord) -> list[str]:
    design = state.get("design")
    try:
        reqs = TraceIndex(design, state.get("requirements") or []).why(record.id) if design else []
    except KeyError:
        reqs = []
    reqs = reqs or record.requirement_ids
    urls = dict.fromkeys(str(e.source_url) for e in record.evidence if e.source_url != UNVERIFIED)
    lines = [f"Requirements behind {record.id}: {', '.join(reqs)}."] if reqs else []
    if urls:
        lines.append("Sources:\n" + "\n".join(f"- {u}" for u in urls))
    return lines


def _rejections(record: DecisionRecord, kind: str, text: str) -> list[str]:
    """The record's own rejected alternatives and flip condition, when the message challenges
    the record or names one of its alternatives, so the defence never depends on wording."""
    named = any(a.name.casefold() in text.casefold() for a in record.alternatives)
    if not record.alternatives or (kind != "component_challenge" and not named):
        return []
    rejected = "\n".join(f"- {a.name}: {a.why_rejected}" for a in record.alternatives)
    return [
        f"Alternatives {record.id} rejected:\n{rejected}",
        f"It would flip when: {record.flips_when}",
    ]


def _reply(text: str) -> Command[Any]:
    return Command(update={"messages": [AIMessage(content=text)]}, goto=END)


def _appended(state: DesignState, label: str, text: str) -> str:
    return f"{state.get('requirement', '')}\n\n{label}: {text}"


async def _constraint_change(
    state: DesignState, ctx: RunContext, system: str, user: str
) -> dict[str, Any] | str:
    profile = effective_profile(state).model_dump(mode="json")
    compact = json.dumps(profile, separators=(",", ":"))
    ask = DELTA_ASK.format(fields=", ".join(profile), profile=compact)
    delta = await ctx.runner.run(
        ROLE, system=system, user=f"{user}\n\n{ask}", schema=ConstraintDelta
    )
    overrides = {**(state.get("profile_overrides") or {}), **delta.changes}
    try:
        OrgProfile.model_validate({**state["profile"].model_dump(), **overrides})
    except ValidationError as err:
        return f"I could not apply that constraint change: {err}"
    areas = None
    if delta.kind == "budget" and state.get("cost") and state.get("design"):
        areas = [a.value for a in cost_driving_areas(state["cost"], state["design"])] or None
    return {
        "profile_overrides": overrides,
        "rerun_areas": areas,
        "start_stage": start_stage_for("constraint_change", delta),
    }


def _component_override(state: DesignState, out: RefineOutput, text: str) -> dict[str, Any] | str:
    record = _record(state, out.record_id)
    if record is None:
        return "Which decision record should change? Name its id from the design package."
    return {
        "requirement": _appended(state, f"Architect override on {record.id}", text),
        "rerun_areas": [record.layer.value] if record.layer else None,
        "start_stage": start_stage_for("component_override"),
    }


async def _classified(state: DesignState, ctx: RunContext, text: str) -> IntakeResult:
    registry = RequirementRegistry(state["org_id"])
    return await classify_intake(
        text, registry, ctx, store=get_store(), project_id=state["project_id"]
    )


async def _requirement_change(state: DesignState, ctx: RunContext, text: str) -> dict[str, Any]:
    """Classified and placed by intake; the placement decides the rerun."""
    return {
        "intake_result": await _classified(state, ctx, text),
        "rerun_areas": None,
        "start_stage": None,
    }


def _continue_after_buy(state: DesignState) -> dict[str, Any]:
    builds = [a for a in state.get("approaches") or [] if a.kind == "build"]
    return {
        "stop_after_ideation": False,
        "approach_record": None,
        "approaches": builds,
        "rerun_areas": None,
        # No build approach survived: ideation re-runs and proposes build approaches only.
        "start_stage": start_stage_for("continue_after_buy") if builds else "ideation",
    }


async def _start_next_project(state: DesignState, ctx: RunContext) -> dict[str, Any] | str:
    program_id = state.get("program_id")
    program = None
    if ctx.programs is not None and program_id:
        found = ctx.programs.get(get_store(), program_id)
        program = await found if inspect.isawaitable(found) else found
    planned = [
        p
        for p in (program.projects if program else [])
        if p.status == "planned" and p.project_id != state.get("project_id")
    ]
    if not planned:
        return "There is no planned project left in this program."
    nxt = planned[0]
    return {
        "project_id": nxt.project_id,
        "requirement": str(getattr(nxt, "scope", None) or nxt.title),
        "design": None,
        "requirements": [],
        "rerun_areas": None,
        "start_stage": start_stage_for("start_next_project"),
    }


async def _plan(
    out: RefineOutput, text: str, state: DesignState, ctx: RunContext, system: str, user: str
) -> dict[str, Any] | str:
    """The kind-specific update, or a reply when the change cannot be applied."""
    if out.kind == "constraint_change":
        return await _constraint_change(state, ctx, system, user)
    if out.kind == "component_override":
        return _component_override(state, out, text)
    if out.kind == "requirement_change":
        return await _requirement_change(state, ctx, text)
    if out.kind == "continue_after_buy":
        return _continue_after_buy(state)
    return await _start_next_project(state, ctx)


def _insight_ask(i: DocumentInsight) -> str:
    return f'## Constraint from the imported document {i.source}\n{i.text}\nQuote: "{i.quote}"'


def _imported_objection(i: DocumentInsight) -> Objection:
    """A concern from a real stakeholder in an imported document: an objection the arbiter must
    rebut with evidence but cannot overrule, open until the human decides on it."""
    digest = hashlib.sha256(f"{i.source}\n{i.quote}".encode()).hexdigest()[:8]
    where = f", {i.location}" if i.location else ""
    return Objection(
        id=f"{IMPORTED}{digest}",
        raised_by=i.raised_by or f"{IMPORTED}{i.source}",
        text=f'{i.text} ("{i.quote}", {i.source}{where})',
        evidence=[],
        is_human=True,
    )


async def _import_pending(
    state: DesignState, ctx: RunContext
) -> tuple[list[DocumentInsight], list[str]]:
    """Imports the queued files; returns the insights not seen before (by source and quote) and
    why any file was rejected."""
    store = get_store()
    seen = {(i.source, i.quote) for i in state.get("insights") or []}
    fresh: list[DocumentInsight] = []
    errors: list[str] = []
    for raw in state.get("pending_inputs") or []:
        try:
            found = await import_document(
                store,
                org_id=state["org_id"],
                project_id=state["project_id"],
                path=Path(raw),
                scope="project",
                ctx=ctx,
            )
        except DocumentRejected as err:
            errors.append(f"Not imported: {err}")
            continue
        for i in found:
            if (i.source, i.quote) not in seen:
                seen.add((i.source, i.quote))
                fresh.append(i)
    return fresh, errors


def _earliest(stages: Iterable[str]) -> str:
    return min(stages, key=STAGES.index)


def _merged_areas(areas: Sequence[list[str] | None]) -> list[str] | None:
    """The areas to re-design for several changes: all of them when any change affects all."""
    if not areas or any(a is None for a in areas):
        return None
    return list(dict.fromkeys(a for each in areas if each for a in each))


def _notice(
    fresh: Sequence[DocumentInsight], notes: Sequence[str], questions: Sequence[str]
) -> str:
    lines = [f"Imported {len(fresh)} new insight(s) from the documents."] if fresh else []
    if questions:
        lines += ["Open questions from the documents:", *(f"- {q}" for q in questions)]
    return "\n".join([*lines, *notes])


async def _apply_insights(
    state: DesignState, ctx: RunContext, fresh: list[DocumentInsight], errors: list[str]
) -> Command[Any]:
    """Routes imported insights: constraints and decisions become constraint changes, requirement
    changes are classified and placed by intake, concerns become open objections on a board
    re-review, and open questions are asked in chat. Without a change to apply the turn ends
    here."""
    system, work = ctx.prompts.get(ROLE).text, state
    notes, stages, areas = list(errors), list[str](), list[list[str] | None]()
    for i in (i for i in fresh if i.kind in CONSTRAINT_KINDS):
        got = await _constraint_change(work, ctx, system, _insight_ask(i))
        if isinstance(got, str):
            notes.append(got)
            continue
        work = {**work, "profile_overrides": got["profile_overrides"]}
        stages.append(got["start_stage"])
        areas.append(got["rerun_areas"])
    changes = [i.text for i in fresh if i.kind == "requirement_change"]
    concerns = [_imported_objection(i) for i in fresh if i.kind == "stakeholder_concern"]
    if concerns:
        stages.append(CONCERN_START)
        areas.append(None)
    questions = [i.text for i in fresh if i.kind == "open_question"]
    recorded: dict[str, Any] = {"insights": fresh, "pending_inputs": []}
    if not stages and not changes:
        reply = AIMessage(content=_notice(fresh, notes, questions) or "Nothing new to import.")
        update = {**recorded, "open_questions": questions, "messages": [reply]}
        return Command(update=update, goto=END)
    if not stages:
        return await _place_changes(state, ctx, changes, recorded, notes, questions, fresh)
    update = {**await reopen(state, ctx), **recorded}
    if work.get("profile_overrides") != state.get("profile_overrides"):
        update["profile_overrides"] = work["profile_overrides"]
    update |= outputs_after(_earliest(stages))
    update |= {
        "rerun_areas": _merged_areas(areas) if stages else None,
        "start_stage": _earliest(stages) if stages else None,
        "human_objections": [*update["human_objections"], *concerns],
        "open_questions": Reset(questions),
        "stage_notes": Reset([*update["stage_notes"].items, *notes]),
    }
    if text := _notice(fresh, notes, questions):
        update["messages"] = [AIMessage(content=text)]
    if changes:
        update["intake_result"] = await _classified(state, ctx, "\n".join(changes))
        return Command(update=update, goto=PLACEMENT)
    return Command(update=update, goto=update["start_stage"])


async def _place_changes(
    state: DesignState,
    ctx: RunContext,
    changes: list[str],
    recorded: dict[str, Any],
    notes: list[str],
    questions: list[str],
    fresh: list[DocumentInsight],
) -> Command[Any]:
    """Requirement changes alone: placed first, and the design reopens only on acceptance."""
    update = {
        **recorded,
        "intake_result": await _classified(state, ctx, "\n".join(changes)),
        "rerun_areas": None,
        "start_stage": None,
        "reopen_notes": notes,
        "open_questions": Reset(questions),
    }
    if text := _notice(fresh, notes, questions):
        update["messages"] = [AIMessage(content=text)]
    return Command(update=update, goto=PLACEMENT)


def _history(state: DesignState) -> Sequence[AnyMessage]:
    return list(state.get("messages") or [])[:-1]


async def refine_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    if state.get("pending_inputs"):
        fresh, errors = await _import_pending(state, ctx)
        return await _apply_insights(state, ctx, fresh, errors)
    text = latest_human_text(state)
    context, impacted = await _context(state)
    skill_paths = ctx.skills.skills_for(ROLE)
    system = "\n\n".join(
        part for part in (ctx.prompts.get(ROLE).text, skills_prompt_section(skill_paths)) if part
    )
    tools: list[BaseTool] = [load_skill_tool(skill_paths)] if skill_paths else []
    box = ctx.tools.get(design_cloud(state))
    tools += [box[name] for name in OPTIONAL_TOOLS if box is not None and name in box]
    user = f"## Architect message\n{text}\n\n## Design\n{context}"
    out = await ctx.runner.run(
        ROLE,
        system=system,
        user=user,
        schema=RefineOutput,
        tools=tools,
        messages=list(_history(state)),
    )
    if out.kind in ANSWERED:
        record = _record(state, out.record_id)
        reasons = [*_rejections(record, out.kind, text), *_reasons(state, record)] if record else []
        return _reply("\n\n".join([out.answer.strip(), *reasons, *impacted]))
    if out.kind == "fork":
        return _reply(FORK_HINT)
    plan = await _plan(out, text, state, ctx, system, user)
    if isinstance(plan, str):
        return _reply(plan)
    if "intake_result" in plan:
        return Command(update={**plan, "reopen_notes": impacted}, goto=PLACEMENT)
    start = plan["start_stage"]
    update = {**await reopen(state, ctx), **(outputs_after(start) if start else {}), **plan}
    if impacted:
        update["stage_notes"] = Reset([*update["stage_notes"].items, *impacted])
    return Command(update=update, goto=plan["start_stage"])
