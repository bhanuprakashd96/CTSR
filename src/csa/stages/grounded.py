"""Shared machinery of the grounded pre-design stages: the role's tools and system prompt, and
the checks that run on every decision record before a stage returns."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from langchain_core.tools import BaseTool
from langgraph.config import get_store
from pydantic import BaseModel

from csa.cloud.pack import pack_section, stage_pack, synthesis
from csa.cloud.profiles import (
    cloud_section,
    library_for_cloud,
    role_skill_paths,
    source_map_for,
    tools_for,
)
from csa.context import RunContext
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.grounding.checks import evidence_defects
from csa.runtime.stage_cache import cached_run, payload_hash, write_intermediate
from csa.schemas.decision import DecisionRecord
from csa.schemas.profile import OrgProfile
from csa.skills.registry import load_skill_tool, skills_prompt_section
from csa.standards.guardrails import check_hard_guardrails, guardrails_for
from csa.standards.model import StandardsPack

GROUNDING_RULES_PROMPT = "grounding_rules"
REVISION = (
    "{user}\n\n## Revision required\nYour previous answer failed these checks:\n{defects}\n\n"
    "Previous answer:\n{previous}\n\n"
    "Return a corrected answer that fixes every listed defect and keeps the rest."
)

T = TypeVar("T", bound=BaseModel)


async def _library(ctx: RunContext, state: DesignState, profile: OrgProfile) -> list[StandardsPack]:
    loaded = ctx.library_for(get_store(), profile, state["org_id"])
    packs = list(await loaded if inspect.isawaitable(loaded) else loaded)
    return library_for_cloud(packs, design_cloud(state))


def _tools(ctx: RunContext, state: DesignState, role: str) -> list[BaseTool]:
    tools: list[BaseTool] = list(tools_for(ctx, design_cloud(state)).as_langchain_tools(role))
    paths = role_skill_paths(ctx, role, design_cloud(state))
    return [*tools, load_skill_tool(paths)] if paths else tools


def _system(
    ctx: RunContext, state: DesignState, role: str, library: Sequence[StandardsPack]
) -> str:
    cloud = design_cloud(state)
    sections = [
        ctx.prompts.get(role).text,
        cloud_section(cloud),
        ctx.prompts.get(GROUNDING_RULES_PROMPT).text,
        guardrails_for(library, stage=role, areas=()),
        skills_prompt_section(role_skill_paths(ctx, role, cloud)),
    ]
    return "\n\n".join(s for s in sections if s)


def requirement_lines(state: DesignState) -> str:
    """The registered requirements, one per line, for a stage's user prompt."""
    lines = [
        f"- {r.id}: {r.text}" if hasattr(r, "id") and hasattr(r, "text") else f"- {r}"
        for r in state.get("requirements", [])
    ]
    return "\n".join(lines) or "- (none registered)"


def duplicate_ids(records: Sequence[DecisionRecord]) -> list[str]:
    ids = [r.id for r in records]
    return [f"{i}: duplicate record id" for i in sorted({i for i in ids if ids.count(i) > 1})]


async def run_grounded(
    ctx: RunContext,
    state: DesignState,
    *,
    role: str,
    user: str,
    schema: type[T],
    records_of: Callable[[T], Sequence[DecisionRecord]],
    extra_defects: Callable[[T], list[str]],
) -> tuple[T, list[str]]:
    """Run the role's agent, check its records against the hard guardrails and the evidence
    rules (plus the stage's own `extra_defects`), and allow one revision that is told every
    defect. Returns the final output and the defects still left, which the caller records as
    stage notes."""
    profile = effective_profile(state)
    library = await _library(ctx, state, profile)
    system, store = _system(ctx, state, role, library), get_store()
    tools = [] if synthesis(ctx) else _tools(ctx, state, role)
    if synthesis(ctx):
        pages = await stage_pack(ctx, state)
        chars = ctx.settings.grounding.page_passage_chars
        user = f"{user}\n\n{pack_section(pages, page_chars=chars)}"
    exceptions = state.get("exceptions", [])

    async def defects(out: T) -> list[str]:
        found = extra_defects(out)
        for rec in records_of(out):
            found += [
                f"{rec.id}: {v}" for v in check_hard_guardrails(rec, library, profile, exceptions)
            ]
            found += await evidence_defects(
                rec,
                source_map_for(ctx, design_cloud(state)),
                profile,
                ctx.settings,
                store=store,
                org_id=state["org_id"],
                project_id=state["project_id"],
                docs_map=ctx.docs_map,
            )
        return found

    out = await cached_run(
        ctx,
        role,
        unit_key=f"grounded:{role}:{schema.__name__}:{payload_hash(user)[:12]}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=schema,
        extra_fingerprint=[t.name for t in tools],
        run_fn=lambda: ctx.runner.run(role, system=system, user=user, schema=schema, tools=tools),
    )
    found = await defects(out)
    if found:
        write_intermediate(
            ctx.settings,
            state["project_id"],
            state.get("run_seq", 0),
            f"grounded_rev_{role}_{schema.__name__}_defects.json",
            found,
        )
        allowed = ctx.settings.resilience.revision_tools
        rev_tools = tools if allowed is None else [t for t in tools if t.name in allowed]
        revision = REVISION.format(
            user=user,
            defects="\n".join(f"- {d}" for d in found),
            previous=out.model_dump_json(),
        )
        out = await cached_run(
            ctx,
            role,
            unit_key=f"grounded_rev:{role}:{schema.__name__}:{payload_hash(revision)[:12]}",
            project_id=state["project_id"],
            org_id=state["org_id"],
            system=system,
            user=revision,
            schema=schema,
            extra_fingerprint=[t.name for t in rev_tools],
            run_fn=lambda: ctx.runner.run(
                role, system=system, user=revision, schema=schema, tools=rev_tools
            ),
        )
        found = await defects(out)
    return out, found


def with_stage(record: DecisionRecord, stage: str) -> DecisionRecord:
    """The record pinned to the stage that produced it; pre-design records have no layer."""
    return record.model_copy(update={"stage": stage, "layer": None})


def as_notes(stage: str, defects: Sequence[Any]) -> list[str]:
    return [f"{stage}: unresolved check: {d}" for d in defects]
