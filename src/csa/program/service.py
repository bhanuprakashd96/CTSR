"""Program store access, decomposition into projects, impact tracking, and the program's view
and summary for a project's package.

`ProgramService` holds no store; every method takes the store first. Programs live under
`NS.programs(org_id)`, one item per program.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from typing import Any

from langgraph.config import get_store
from langgraph.store.base import BaseStore

from csa.memory.store import NS
from csa.program.model import Interface, Program, ProgramProject, SharedDecision
from csa.requirements.registry import RequirementRegistry
from csa.schemas.decision import DecisionRecord
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView

Flag = tuple[str, str]
REQUIREMENT_SOURCE = "program"
PROGRAM_VIEW = "program"


def dependency_order(projects: Sequence[ProgramProject]) -> list[ProgramProject]:
    """Projects with every in-program dependency before its dependents, otherwise in their
    given order; members of a dependency cycle keep their given order at the end."""
    ids = {p.project_id for p in projects}
    placed: list[ProgramProject] = []
    done: set[str] = set()
    pending = list(projects)
    while pending:
        ready = [p for p in pending if all(d in done or d not in ids for d in p.depends_on)]
        batch = ready[:1] or pending
        for p in batch:
            placed.append(p)
            done.add(p.project_id)
        pending = [p for p in pending if p.project_id not in done]
    return placed


def _title(proposed: dict[str, Any], index: int) -> str:
    return str(proposed.get("title") or proposed.get("name") or f"Project {index + 1}")


def _names(value: Any) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def projects_from_proposal(
    proposed: Sequence[dict[str, Any]], interfaces: Sequence[dict[str, Any]], first_project_id: str
) -> tuple[list[ProgramProject], list[Interface]]:
    """An approved decomposition as program projects in dependency order (an interface's
    consumer depends on its provider) and the interfaces between them. The first project takes
    the run's project id and is `designing`; the rest are `planned`. Interfaces naming an
    unknown project are dropped."""
    titles = [_title(p, i) for i, p in enumerate(proposed)]
    ends = [
        (str(i.get("from") or i.get("provider")), str(i.get("to") or i.get("consumer")))
        for i in interfaces
    ]
    deps = {t: _names(p.get("depends_on")) for t, p in zip(titles, proposed, strict=True)}
    for provider, consumer in ends:
        if consumer in deps and provider in deps and provider not in deps[consumer]:
            deps[consumer] = [*deps[consumer], provider]
    by_title = [
        ProgramProject(
            project_id=t,
            title=t,
            scope=str(p.get("scope") or p.get("description") or t),
            depends_on=[d for d in deps[t] if d in deps],
        )
        for t, p in zip(titles, proposed, strict=True)
    ]
    ordered = dependency_order(by_title)
    ids = {p.title: str(uuid.uuid4()) for p in ordered}
    ids[ordered[0].title] = first_project_id
    projects = [
        p.model_copy(
            update={
                "project_id": ids[p.title],
                "depends_on": [ids[d] for d in p.depends_on],
                "status": "designing" if i == 0 else "planned",
            }
        )
        for i, p in enumerate(ordered)
    ]
    links = [
        Interface(
            id=str(raw.get("id") or f"interface-{n + 1}"),
            provider_project_id=ids[provider],
            consumer_project_id=ids[consumer],
            description=str(raw.get("description") or f"{provider} -> {consumer}"),
            contract=str(raw.get("contract") or ""),
        )
        for n, (raw, (provider, consumer)) in enumerate(zip(interfaces, ends, strict=True))
        if provider in ids and consumer in ids
    ]
    return projects, links


def _dependents(program: Program, changed_id: str) -> list[Flag]:
    """Projects that depend on `changed_id` (a shared decision, interface or project id)."""
    shared = next((s for s in program.shared_decisions if s.id == changed_id), None)
    if shared is not None:
        owner = program.project(shared.owner_project_id)
        reason = (
            f"shared decision {shared.id} changed to {shared.record.chosen!r} in project "
            f"{owner.title if owner else shared.owner_project_id}"
        )
        return [
            (p.project_id, reason)
            for p in program.projects
            if p.project_id != shared.owner_project_id
        ]
    link = next((i for i in program.interfaces if i.id == changed_id), None)
    if link is not None:
        return [(link.consumer_project_id, f"interface {link.id} ({link.description}) changed")]
    changed = program.project(changed_id)
    if changed is None:
        return []
    return [
        (pid, f"project {changed.title} it depends on changed")
        for pid in _consumers(program, changed_id)
    ]


def _consumers(program: Program, project_id: str) -> list[str]:
    found = [p.project_id for p in program.projects if project_id in p.depends_on]
    found += [
        i.consumer_project_id for i in program.interfaces if i.provider_project_id == project_id
    ]
    return list(dict.fromkeys(found))


def _flagged(program: Program, candidates: Iterable[Flag]) -> tuple[Program, list[Flag]]:
    """Marks the candidates that already have a design as `impacted`; a planned project reads
    the latest program state when it runs, so it is not flagged."""
    designed = {p.project_id for p in program.projects if p.status != "planned"}
    flags = list(dict.fromkeys(f for f in candidates if f[0] in designed))
    hit = {pid for pid, _ in flags}
    projects = [
        p.model_copy(update={"status": "impacted"}) if p.project_id in hit else p
        for p in program.projects
    ]
    return program.model_copy(update={"projects": projects}), flags


def _shared_id(record: DecisionRecord) -> str:
    return record.layer.value if record.layer else record.id


class ProgramService:
    def __init__(self, org_id: str) -> None:
        self.org_id = org_id

    async def get(self, store: BaseStore, program_id: str) -> Program | None:
        item = await store.aget(NS.programs(self.org_id), program_id)
        return Program.model_validate(item.value) if item else None

    async def _require(self, store: BaseStore, program_id: str) -> Program:
        program = await self.get(store, program_id)
        if program is None:
            raise KeyError(f"no program {program_id!r} in org {self.org_id!r}")
        return program

    async def _put(self, store: BaseStore, program: Program) -> Program:
        # shortcut: last write wins (no lock); add one if programs get concurrent writers.
        await store.aput(
            NS.programs(self.org_id), program.id, program.model_dump(mode="json"), index=False
        )
        return program

    async def create(
        self,
        store: BaseStore,
        goal: str,
        projects: Sequence[ProgramProject] = (),
        interfaces: Sequence[Interface] = (),
        *,
        program_id: str | None = None,
    ) -> Program:
        program = Program(
            id=program_id or f"program-{uuid.uuid4().hex[:12]}",
            org_id=self.org_id,
            goal=goal,
            projects=dependency_order(projects),
            interfaces=list(interfaces),
        )
        return await self._put(store, program)

    async def add_project(
        self, store: BaseStore, program_id: str, project: ProgramProject
    ) -> Program:
        """Adds the project, or replaces the one with its id in place."""
        program = await self._require(store, program_id)
        projects = [project if p.project_id == project.project_id else p for p in program.projects]
        if program.project(project.project_id) is None:
            projects.append(project)
        return await self._put(
            store, program.model_copy(update={"projects": dependency_order(projects)})
        )

    async def remove_project(
        self, store: BaseStore, program_id: str, project_id: str
    ) -> list[Flag]:
        """Removes the project, its interfaces and the dependencies on it, withdraws its
        requirements, and flags its consumers."""
        program = await self._require(store, program_id)
        gone = program.project(project_id)
        if gone is None:
            return []
        reason = f"project {gone.title} was removed from the program"
        candidates = [(pid, reason) for pid in _consumers(program, project_id)]
        flagged, flags = _flagged(program, candidates)
        projects = [
            p.model_copy(update={"depends_on": [d for d in p.depends_on if d != project_id]})
            for p in flagged.projects
            if p.project_id != project_id
        ]
        interfaces = [
            i
            for i in program.interfaces
            if project_id not in (i.provider_project_id, i.consumer_project_id)
        ]
        await self._put(
            store, flagged.model_copy(update={"projects": projects, "interfaces": interfaces})
        )
        registry = RequirementRegistry(self.org_id)
        for req in await registry.list(store, project_id=project_id):
            await registry.withdraw(store, req.id, reason=reason, source=REQUIREMENT_SOURCE)
        return flags

    async def promote_shared_decision(
        self, store: BaseStore, program_id: str, record: DecisionRecord, owner_project_id: str
    ) -> list[Flag]:
        """Makes `record` the program's shared decision for its area. A decision another
        project owns is left alone; a changed choice flags the projects depending on it."""
        program = await self._require(store, program_id)
        shared = SharedDecision(
            id=_shared_id(record), record=record, owner_project_id=owner_project_id
        )
        existing = next((s for s in program.shared_decisions if s.id == shared.id), None)
        if existing is not None and existing.owner_project_id != owner_project_id:
            return []
        kept = [s for s in program.shared_decisions if s.id != shared.id]
        updated = program.model_copy(update={"shared_decisions": [*kept, shared]})
        changed = existing is not None and (
            existing.record.chosen.strip().casefold() != record.chosen.strip().casefold()
        )
        flags: list[Flag] = []
        if changed:
            updated, flags = _flagged(updated, _dependents(updated, shared.id))
        await self._put(store, updated)
        return flags

    async def set_interface(
        self, store: BaseStore, program_id: str, interface: Interface
    ) -> list[Flag]:
        """Adds or replaces the interface; a changed one flags its consumer."""
        program = await self._require(store, program_id)
        existing = next((i for i in program.interfaces if i.id == interface.id), None)
        kept = [i for i in program.interfaces if i.id != interface.id]
        updated = program.model_copy(update={"interfaces": [*kept, interface]})
        flags: list[Flag] = []
        if existing is not None and existing != interface:
            updated, flags = _flagged(updated, _dependents(updated, interface.id))
        await self._put(store, updated)
        return flags

    async def mark_impacted(
        self, store: BaseStore, program_id: str, changed_ids: Sequence[str]
    ) -> list[Flag]:
        """Flags every designed project depending on the changed shared decisions, interfaces
        or projects as `impacted`; returns `(project_id, reason)` per flag."""
        program = await self._require(store, program_id)
        candidates = [f for cid in changed_ids for f in _dependents(program, cid)]
        updated, flags = _flagged(program, candidates)
        if flags:
            await self._put(store, updated)
        return flags


async def shared_decisions_for(state: Any, ctx: Any) -> list[SharedDecision]:
    """The shared decisions of the run's program that other projects own: the constraints the
    run's design must follow or deviate from on the record."""
    program_id = state.get("program_id")
    if ctx.programs is None or not program_id:
        return []
    program = await ctx.programs.get(get_store(), program_id)
    if program is None:
        return []
    mine = state.get("project_id")
    return [s for s in program.shared_decisions if s.owner_project_id != mine]


def program_view(program: Program, project_id: str) -> DiagramView:
    """The program's projects and the interfaces and dependencies between them."""
    nodes = [
        DiagramNode(
            id=p.project_id,
            label=f"{p.title} ({p.status}{f', v{p.latest_version}' if p.latest_version else ''})"
            + (" - this project" if p.project_id == project_id else ""),
            record_ids=[],
            external=p.project_id != project_id,
        )
        for p in program.projects
    ]
    edges = [
        DiagramEdge(src=i.provider_project_id, dst=i.consumer_project_id, label=i.description)
        for i in program.interfaces
    ]
    linked = {(e.src, e.dst) for e in edges}
    edges += [
        DiagramEdge(src=d, dst=p.project_id, label="depends on")
        for p in program.projects
        for d in p.depends_on
        if (d, p.project_id) not in linked and program.project(d)
    ]
    return DiagramView(
        id=PROGRAM_VIEW, title=f"Program: {program.goal}", kind="program", nodes=nodes, edges=edges
    )


def _row(*cells: object) -> str:
    return "| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |"


def program_markdown(program: Program, project_id: str, flags: Sequence[Flag] = ()) -> str:
    """The program summary written beside a member project's package."""
    titles = {p.project_id: p.title for p in program.projects}
    lines = [
        f"# Program: {program.goal}",
        "",
        f"Program id: `{program.id}`. This package is "
        f"project {titles.get(project_id, project_id)} (`{project_id}`).",
        "",
        "## Projects (dependency order)",
        "",
        _row("Project", "Id", "Status", "Version", "Depends on"),
        _row(*["---"] * 5),
    ]
    lines += [
        _row(
            p.title,
            p.project_id,
            p.status,
            f"v{p.latest_version}" if p.latest_version else "-",
            ", ".join(titles.get(d, d) for d in p.depends_on) or "-",
        )
        for p in program.projects
    ]
    lines += ["", "## Shared decisions", ""]
    lines += [
        f"- {s.id}: {s.record.chosen} (owned by {titles.get(s.owner_project_id, '-')})"
        for s in program.shared_decisions
    ] or ["None yet."]
    lines += ["", "## Interfaces", ""]
    lines += [
        f"- {i.id}: {titles.get(i.provider_project_id, i.provider_project_id)} -> "
        f"{titles.get(i.consumer_project_id, i.consumer_project_id)}: {i.description}"
        + (f" (contract: {i.contract})" if i.contract else "")
        for i in program.interfaces
    ] or ["None."]
    if flags:
        lines += ["", "## Impacted by this version", ""]
        lines += [f"- {titles.get(pid, pid)}: {reason}" for pid, reason in flags]
    return "\n".join(lines) + "\n"
