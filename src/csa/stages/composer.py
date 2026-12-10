"""Composer: the last stage. Writes the versioned design package and its exports, records the
version and design summary, and posts the chat summary. Makes no model calls."""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore

from csa.cloud.profiles import library_for_cloud, role_skill_paths
from csa.config import config_hash
from csa.context import RunContext
from csa.deliverables.export import export_package, missing_template
from csa.deliverables.package import all_records, write_package
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.memory.store import NS
from csa.memory.versions import (
    DesignVersion,
    list_versions,
    next_version_number,
    read_decisions,
    record_diff,
    save_version,
    version_for_run,
)
from csa.program.model import Program
from csa.program.service import Flag, program_markdown, program_view
from csa.review.external import final_blockers
from csa.runtime.stage_cache import load_design_files_checkpoint
from csa.schemas.design import CloudDesign
from csa.schemas.manifest import RunManifest
from csa.schemas.profile import OrgProfile
from csa.stages.cost_review import expected_monthly_usd
from csa.standards.library import pack_versions

PACKAGES = ("langgraph", "langchain", "deepagents", "pydantic", "diagrams", "pypandoc-binary")
Status = Literal["draft", "final", "incomplete"]
TRIGGER_CHARS = 200
SUMMARY_INDEX = ["summary"]
PROGRAM_FILE = "program.md"
PARTIAL_DIR = "partial"


def design_status(state: DesignState) -> Status:
    """`incomplete` when the run errored; `final` only with a signed external-stakeholder
    sign-off, no open human objection and no blocking accepted risk lacking an approved
    exception; otherwise `draft`."""
    if state.get("error"):
        return "incomplete"
    human_open = any(r.review_status == "human_open" for r in all_records(state))
    return "draft" if human_open or final_blockers(state) else "final"


async def _library_versions(ctx: RunContext, state: DesignState) -> dict[str, str]:
    profile = effective_profile(state) if "profile" in state else OrgProfile()
    loaded = ctx.library_for(get_store(), profile, state["org_id"])
    packs = await loaded if inspect.isawaitable(loaded) else loaded
    return pack_versions(library_for_cloud(packs, design_cloud(state)))


def _package_versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


async def build_manifest(ctx: RunContext, state: DesignState) -> RunManifest:
    """What produced this version: models, prompt, skill and standards-pack versions, the
    source-map versions, the config hash and the package versions."""
    settings = ctx.settings
    cloud = design_cloud(state)
    skills = {
        p.name: ctx.skills.hash(p.name)
        for role in settings.roles
        for p in role_skill_paths(ctx, role, cloud)
    }
    maps = ctx.source_maps
    source_map_versions = (
        {c: m.version() for c, m in maps.items()}
        if isinstance(maps, Mapping)
        else ({cloud: maps.version()} if maps is not None else {})
    )
    return RunManifest(
        models={
            "reasoning": settings.models.reasoning,
            "fast": settings.models.fast,
            **({"embedding_model": e} if (e := settings.models.embedding_model) else {}),
            **settings.models.overrides,
        },
        prompts=ctx.prompts.versions(),
        skills=skills,
        standards=await _library_versions(ctx, state),
        source_maps=source_map_versions,
        config_hash=config_hash(settings),
        packages=_package_versions(),
    )


def _trigger(state: DesignState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.text)[:TRIGGER_CHARS]
    return "run"


def _change_summary(first: bool, total: int, changed: list[str]) -> str:
    if first:
        return f"Initial design with {total} decision records."
    if not changed:
        return "No decision records changed."
    return f"{len(changed)} decision record(s) changed: {', '.join(changed)}."


def _next_project(program: Program | None, project_id: str) -> str | None:
    """Title of the next planned project of the run's program, if there is one."""
    if program is None:
        return None
    return next(
        (p.title for p in program.projects if p.status == "planned" and p.project_id != project_id),
        None,
    )


async def _update_program(
    ctx: RunContext, state: DesignState, number: int, status: Status, changed: list[str]
) -> tuple[Program | None, list[Flag]]:
    """Records this version on the run's program project, promotes its shared-area decisions,
    and flags the projects impacted by what changed."""
    program_id, project_id = state.get("program_id"), state["project_id"]
    if ctx.programs is None or not program_id:
        return None, []
    store = get_store()
    program = await ctx.programs.get(store, program_id)
    member = program.project(project_id) if program else None
    if member is None:
        return program, []
    recorded = member.model_copy(
        update={"status": "designing" if status == "incomplete" else status,
                "latest_version": number}
    )  # fmt: skip
    await ctx.programs.add_project(store, program_id, recorded)
    shared = set(ctx.settings.program.shared_areas)
    flags: list[Flag] = []
    for r in all_records(state):
        if not r.not_needed and r.layer is not None and r.layer.value in shared:
            flags += await ctx.programs.promote_shared_decision(store, program_id, r, project_id)
    if changed:
        flags += await ctx.programs.mark_impacted(store, program_id, [project_id])
    return await ctx.programs.get(store, program_id), list(dict.fromkeys(flags))


def _impact_lines(program: Program, flags: list[Flag]) -> list[str]:
    titles = {p.project_id: p.title for p in program.projects}
    return [f"Program project {titles.get(pid, pid)} ({pid}) is impacted: {reason}."
            for pid, reason in flags]  # fmt: skip


async def _store_summary(state: DesignState, saved: DesignVersion) -> None:
    brief = state.get("brief")
    goal = brief.goal if brief else state.get("requirement", "")
    chosen = [
        f"{r.layer.value if r.layer else r.stage}: {r.chosen}"
        for r in all_records(state)
        if not r.not_needed
    ]
    await get_store().aput(
        NS.design_summaries(state["org_id"]),
        f"{state['project_id']}:v{saved.version}",
        {
            "project_id": state["project_id"],
            "version": saved.version,
            "status": saved.status,
            "summary": f"{goal}. {'; '.join(chosen)}",
        },
        index=SUMMARY_INDEX,
    )


def _chat_summary(
    state: DesignState,
    saved: DesignVersion,
    spend: dict[str, Any],
    next_project: str | None,
    impact: list[str],
    thread_id: str | None = None,
) -> str:
    lines = [
        f"Design v{saved.version} is {saved.status}. Package: {saved.package_path}",
        saved.change_summary,
    ]
    if error := state.get("error"):
        lines.append(f"The run ended early, so this package is partial: {error}")
        if thread_id:
            lines.append(f"Resume from the failed stage with: csa resume --thread {thread_id}")
    if cost := state.get("cost"):
        lines.append(f"Expected monthly cost: ${expected_monthly_usd(cost):,.2f}.")
    lines.append(f"This run used {spend['calls']} model calls costing ${spend['usd']:,.4f}.")
    if next_project:
        lines.append(f"Next planned project in the program: {next_project}.")
    return "\n".join([*lines, *impact])


async def _write_partial_files(
    store: BaseStore, org: str, thread: str, run_seq: int | str, out: Path
) -> list[str]:
    """Copy the failed stage's checkpointed design files (finished specialists' decisions and
    artefacts) under `out/partial/`, so an incomplete package keeps the work done so far."""
    files = await load_design_files_checkpoint(store, org_id=org, thread_id=thread, run_seq=run_seq)
    root = (out / PARTIAL_DIR).resolve()
    written: list[str] = []
    for name, content in sorted(files.items()):
        try:
            target = (root / name.lstrip("/")).resolve()
            if target == root or not target.is_relative_to(root):
                continue  # a stored path must not escape the package
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except (OSError, ValueError):
            continue  # one unwritable path must not cost the rest of the partial package
        written.append(target.relative_to(out.resolve()).as_posix())
    return written


async def composer_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    store, org, project = get_store(), state["org_id"], state["project_id"]
    thread = get_config()["configurable"]["thread_id"]
    run_key = f"{thread}:{state['run_seq']}"
    replayed = await version_for_run(store, org, project, run_key)
    number = replayed.version if replayed else await next_version_number(store, org, project)
    earlier = [v for v in await list_versions(store, org, project) if v.version < number]
    records = all_records(state)
    changed = record_diff(read_decisions(earlier[-1].package_path) if earlier else [], records)
    out = Path(ctx.settings.output_dir) / project / f"v{number}"
    status = design_status(state)
    draft = DesignVersion(
        version=number,
        created_at=datetime.now(UTC),
        trigger=_trigger(state),
        change_summary=_change_summary(not earlier, len(records), changed),
        changed_record_ids=changed,
        package_path=str(out),
        status=status,
        # a replay rewrites the files of a version already saved: keep its committed manifest
        manifest=replayed.manifest if replayed else await build_manifest(ctx, state),
        conformance=list(state.get("assessments") or []),
    )
    program, flags = await _update_program(ctx, state, number, status, changed)
    packaged: DesignState = {
        **state,
        "status": status,
        "version": draft,
        "manifest": draft.manifest,
    }
    if program is not None:
        base = state.get("design") or CloudDesign(
            cloud=design_cloud(state), records=all_records(state)
        )
        views = [*base.views, program_view(program, project)]
        packaged = {**packaged, "design": base.model_copy(update={"views": views})}
    write_package(packaged, out)
    if program is not None:
        (out / PROGRAM_FILE).write_text(program_markdown(program, project, flags), "utf-8")
    notes: list[str] = []
    if status == "incomplete":
        partial = await _write_partial_files(store, org, thread, state["run_seq"], out)
        (out / "status.json").write_text(
            json.dumps(
                {
                    "status": "incomplete",
                    "error": state.get("error"),
                    "failed_stage": state.get("failed_stage"),
                    "partial_files": partial,
                    "project_id": project,
                    "thread_id": thread,
                    "resume_command": f"csa resume --thread {thread}",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if template := missing_template(ctx.settings):
        notes.append(f"composer: DOCX template {template} not found; Word uses default styling")
    try:
        export_package(out, ctx.settings)
    except (OSError, RuntimeError) as e:
        notes.append(f"composer: document export failed: {e}")
    saved = await save_version(store, org, project, draft, run_key)
    await _store_summary(state, saved)
    spend = await ctx.budget.summary(store, org, thread, state["run_seq"])
    impact = _impact_lines(program, flags) if program else []
    text = _chat_summary(
        state, saved, spend, _next_project(program, project), impact, thread_id=thread
    )
    update: dict[str, Any] = {
        "version": saved,
        "package_path": saved.package_path,
        "manifest": saved.manifest,
        "status": saved.status,
        "messages": [AIMessage(content=text)],
    }
    return {**update, "stage_notes": notes} if notes else update
