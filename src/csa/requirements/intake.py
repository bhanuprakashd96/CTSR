"""Requirement intake: a new or changed requirement is compared with the existing ones and placed
(its own new project, an existing project, or a member of a program), then applied to the
registry and the program once the human has confirmed the placement."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from langgraph.store.base import BaseStore
from pydantic import model_validator

from csa.program.model import Interface, Program, ProgramProject
from csa.requirements.model import Requirement
from csa.requirements.registry import RequirementRegistry
from csa.schemas.base import Frozen

if TYPE_CHECKING:
    from csa.context import RunContext
    from csa.program.service import ProgramService

ROLE = "requirements_analyst"
PROMPT = "intake"
SOURCE = "intake"
TITLE_CHARS = 60

Relationship = Literal[
    "independent", "extends", "depends_on", "depended_on_by", "overlaps", "duplicates", "conflicts"
]
Placement = Literal["new_project", "existing_project", "program_member"]
# Relationships whose existing requirement changes in scope, so its design areas re-run.
CHANGING: frozenset[str] = frozenset({"extends", "overlaps", "conflicts"})


class RelatedRequirement(Frozen):
    requirement_id: str
    relationship: Relationship
    reason: str
    text: str = ""
    project_id: str = ""
    program_id: str | None = None


class IntakeAssessment(Frozen):
    """The analyst's structured output."""

    related: list[RelatedRequirement] = []
    placement: Placement = "new_project"
    target_project_id: str | None = None
    target_program_id: str | None = None
    rationale: str = ""
    withdraws: bool = False


class IntakeResult(Frozen):
    requirement_text: str
    related: list[RelatedRequirement] = []
    placement: Placement = "new_project"
    target_project_id: str | None = None
    target_program_id: str | None = None
    rationale: str = ""
    # The text only withdraws the requirements it conflicts with; it is not a requirement itself.
    withdraws: bool = False

    @property
    def conflicts(self) -> list[RelatedRequirement]:
        return [r for r in self.related if r.relationship == "conflicts"]


class PlacementDecision(Frozen):
    """The human's answer to a placement: accept it, edit it (another placement or target), or
    reject it."""

    decision: Literal["accept", "edit", "reject"]
    placement: Placement | None = None
    target_project_id: str | None = None
    target_program_id: str | None = None

    @model_validator(mode="after")
    def _edit_needs_a_placement(self) -> PlacementDecision:
        if self.decision == "edit" and self.placement is None:
            raise ValueError("an edit needs a placement")
        return self


async def _candidates(
    store: BaseStore, registry: RequirementRegistry, text: str, project_id: str, limit: int
) -> list[Requirement]:
    """This project's live requirements plus the org's closest live matches by meaning."""
    own = await registry.list(store, project_id=project_id)
    hits = await registry.search(store, text, limit)
    found = {r.id: r for r in [*own, *hits] if r.is_live}
    return list(found.values())


def _resolved(out: IntakeAssessment, text: str, known: dict[str, Requirement]) -> IntakeResult:
    """The analyst's answer checked against the registry: unknown or independent links are
    dropped, texts and projects come from the registry, and a missing target is the first
    related requirement's project (or program)."""
    related = [
        r.model_copy(update={"text": known[r.requirement_id].text,
                             "project_id": known[r.requirement_id].project_id,
                             "program_id": known[r.requirement_id].program_id})
        for r in out.related
        if r.requirement_id in known and r.relationship != "independent"
    ]  # fmt: skip
    placement = out.placement if related or out.placement == "new_project" else "new_project"
    first = known[related[0].requirement_id] if related else None
    target_project = out.target_project_id
    if placement == "existing_project" and target_project not in {r.project_id for r in related}:
        target_project = first.project_id if first else None
    target_program = out.target_program_id
    if placement == "program_member" and target_program is None and first is not None:
        target_program = first.program_id
    return IntakeResult(
        requirement_text=text,
        related=related,
        placement=placement,
        target_project_id=target_project if placement == "existing_project" else None,
        target_program_id=target_program if placement == "program_member" else None,
        rationale=out.rationale,
        withdraws=out.withdraws and any(r.relationship == "conflicts" for r in related),
    )


async def classify_intake(
    text: str,
    registry: RequirementRegistry,
    ctx: RunContext,
    *,
    store: BaseStore,
    project_id: str,
) -> IntakeResult:
    """Classify `text` against the existing live requirements (role `requirements_analyst`).
    With nothing to compare against it is an independent new project, without a model call."""
    candidates = await _candidates(
        store, registry, text, project_id, ctx.settings.memory.search_limit
    )
    if not candidates:
        return IntakeResult(requirement_text=text, rationale="no existing requirements")
    existing = [
        {"id": r.id, "text": r.text, "project_id": r.project_id, "program_id": r.program_id}
        for r in candidates
    ]
    user = (
        f"## New or changed requirement\n{text}\n\n## Current project\n{project_id}\n\n"
        f"## Existing requirements\n{json.dumps(existing, indent=1)}"
    )
    out = await ctx.runner.run(
        ROLE, system=ctx.prompts.get(PROMPT).text, user=user, schema=IntakeAssessment
    )
    return _resolved(out, text, {r.id: r for r in candidates})


def _member(project_id: str, title: str, status: str, depends_on: list[str]) -> ProgramProject:
    return ProgramProject.model_validate(
        {"project_id": project_id, "title": title[:TITLE_CHARS], "scope": title,
         "status": status, "depends_on": depends_on}
    )  # fmt: skip


def _with_member(program: Program, result: IntakeResult, new_id: str) -> Program:
    """`program` with the new project, the related projects, and the dependencies and interfaces
    between them."""
    providers = [r.project_id for r in result.related if r.relationship == "depends_on"]
    consumers = [r.project_id for r in result.related if r.relationship == "depended_on_by"]
    projects = [
        p.model_copy(update={"depends_on": list(dict.fromkeys([*p.depends_on, new_id]))})
        if p.project_id in consumers
        else p
        for p in program.projects
        if p.project_id != new_id
    ]
    have = {p.project_id for p in projects}
    projects += [
        _member(pid, pid, "draft", [new_id] if pid in consumers else [])
        for pid in dict.fromkeys(r.project_id for r in result.related)
        if pid not in have and pid != new_id
    ]
    projects.append(
        _member(new_id, result.requirement_text, "designing", list(dict.fromkeys(providers)))
    )
    links = [
        Interface(
            id=f"interface-{provider}-{consumer}",
            provider_project_id=provider,
            consumer_project_id=consumer,
            description=r.reason,
        )
        for r in result.related
        if r.relationship in ("depends_on", "depended_on_by")
        for provider, consumer in [
            (r.project_id, new_id) if r.relationship == "depends_on" else (new_id, r.project_id)
        ]
    ]
    ids = {i.id for i in links}
    interfaces = [*(i for i in program.interfaces if i.id not in ids), *links]
    return program.model_copy(update={"projects": projects, "interfaces": interfaces})


def program_id_for(result: IntakeResult, new_id: str) -> str:
    """The program a program member joins: its target, else one named after the first related
    project (created when it does not exist)."""
    if result.target_program_id:
        return result.target_program_id
    return f"program-{result.related[0].project_id if result.related else new_id}"


async def _join_program(
    store: BaseStore, programs: ProgramService, result: IntakeResult, new_id: str
) -> str:
    """Puts the new project in its program (created around the first related project when there
    is none) and returns the program id."""
    program_id = program_id_for(result, new_id)
    program = await programs.get(store, program_id)
    if program is None:
        program = await programs.create(store, result.requirement_text, program_id=program_id)
    updated = _with_member(program, result, new_id)
    for project in updated.projects:
        await programs.add_project(store, program_id, project)
    for link in updated.interfaces:
        await programs.set_interface(store, program_id, link)
    return program_id


async def apply_intake(
    result: IntakeResult,
    decision: PlacementDecision,
    registry: RequirementRegistry,
    programs: ProgramService | None,
    *,
    store: BaseStore,
    idem_key: str,
    register: bool = True,
) -> list[str]:
    """Apply a confirmed placement; `result` carries the final placement and target project.
    Conflicting requirements are withdrawn (the new one supersedes them), a program member joins
    its program with its interfaces, the requirement is registered in the target project (unless
    it only duplicates or only withdraws existing ones, or `register` is off), and the target's
    dependents in the program are flagged impacted. Returns the requirement ids whose design
    areas must re-run. A rejected placement changes nothing."""
    if decision.decision == "reject":
        return []
    target = result.target_project_id
    if target is None:
        raise ValueError("apply_intake needs the target project id")
    changed = [r.requirement_id for r in result.related if r.relationship in CHANGING]
    verb = "withdrawn by" if result.withdraws else "superseded by"
    for r in result.conflicts:
        await registry.withdraw(
            store, r.requirement_id, reason=f"{verb}: {result.requirement_text}",
            source=SOURCE,
        )  # fmt: skip
    program_id = result.target_program_id
    if result.placement == "program_member" and programs is not None:
        program_id = await _join_program(store, programs, result, target)
    only_duplicates = bool(result.related) and all(
        r.relationship == "duplicates" for r in result.related
    )
    if register and not only_duplicates and not result.withdraws:
        new = await registry.register(
            store, result.requirement_text, "functional", target, SOURCE,
            idem_key=idem_key, program_id=program_id,
        )  # fmt: skip
        changed.append(new.id)
    if program_id and programs is not None and await programs.get(store, program_id):
        await programs.mark_impacted(store, program_id, [target])
    return list(dict.fromkeys(changed))
