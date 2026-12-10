"""Coverage-group specialists of the cloud design Deep Agent, and the pieces they share with the
lead: prompt sections, skills as virtual files, and the per-role middleware stack."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from deepagents import SubAgent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from csa.cloud.profiles import cloud_section, profile_for, source_map_for, tools_for
from csa.config import model_for
from csa.context import RunContext
from csa.grounding.evidence import all_vendor_hosts, load_vendors
from csa.grounding.source_map import SourceMap
from csa.hooks.compaction import compaction_for
from csa.hooks.stack import middleware_for
from csa.program.model import SharedDecision
from csa.runtime.attempts import (
    AllModelsFailed,
    AttemptBudgetMiddleware,
    QuotaSpent,
    build_model,
    error_chain,
)
from csa.runtime.stage_cache import IntermediateFilesMiddleware
from csa.schemas.cloud import Cloud
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import guardrails_for
from csa.standards.model import StandardsPack

STAGE = "cloud_design"
RESEARCH_SKILL = "official-source-research"
SPECIALIST_SKILLS = (RESEARCH_SKILL, "decision-record-writing")
SKILLS_ROOT = "/skills"
TASK_TOOL = "task"
ERROR_CHARS = 300


def specialist_groups(
    merges: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, tuple[CoverageArea, ...]]:
    """The specialists to run and the areas each designs: one per coverage group, except that
    a group named in `merges` also designs the areas of the groups it absorbs."""
    merges = merges or {}
    absorbed = {g for groups in merges.values() for g in groups}
    return {
        g: tuple(a for m in (g, *merges.get(g, ())) for a in COVERAGE_GROUPS[m])
        for g in COVERAGE_GROUPS
        if g not in absorbed
    }


def design_groups(ctx: RunContext) -> dict[str, tuple[CoverageArea, ...]]:
    return specialist_groups(ctx.settings.design.specialist_merges)


def groups_for(
    areas: Iterable[CoverageArea | str] | None,
    groups: Mapping[str, Sequence[CoverageArea]] = COVERAGE_GROUPS,
) -> list[str]:
    """Groups touching `areas`, in canonical order; every group when `areas` is None."""
    if areas is None:
        return list(groups)
    wanted = {CoverageArea(a) for a in areas}
    return [g for g, members in groups.items() if wanted & set(members)]


def agent_middleware(ctx: RunContext, role: str, tier: str) -> list[AgentMiddleware]:
    """The attempt budget first, the role's hook stack, outbound ToolMessage compaction, and
    optional incremental design file checkpointing."""
    vendors = all_vendor_hosts(load_vendors(ctx.settings.paths.vendors))
    compaction = compaction_for(ctx.settings.cache)
    extra: list[AgentMiddleware] = (
        [IntermediateFilesMiddleware(ctx.settings)] if ctx.settings.cache.save_intermediate else []
    )
    cache = ctx.settings.cache
    if cache.summarize_trigger_tokens is not None:
        extra.append(
            SummarizationMiddleware(
                role_model(ctx, role, "fast"),
                trigger=("tokens", cache.summarize_trigger_tokens),
                keep=("messages", cache.summarize_keep_messages),
            )
        )
    return [
        AttemptBudgetMiddleware(ctx.settings, tier, role=role),
        *middleware_for(role, ctx, vendor_hosts=vendors),
        compaction,
        *extra,
    ]


class SpecialistFailureMiddleware(AgentMiddleware):
    """On the lead: a specialist whose model requests all failed comes back as an error tool
    result, so the lead keeps the other groups' work and can delegate that group again. Any
    other failure, a spent provider quota included, still ends the design."""

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        try:
            return await handler(request)
        except Exception as err:
            chain = list(error_chain(err))
            spent = any(isinstance(e, QuotaSpent) for e in chain)
            if (
                call["name"] != TASK_TOOL
                or spent
                or not any(isinstance(e, AllModelsFailed) for e in chain)
            ):
                raise
            group = call["args"].get("subagent_type", "specialist")
            return ToolMessage(
                content=f"Specialist {group} failed before finishing ({str(err)[:ERROR_CHARS]}). "
                f"Its finished decision files are kept: delegate {group} again now, once, for "
                "only the areas that have no decision file yet.",
                tool_call_id=call["id"],
                name=TASK_TOOL,
                status="error",
            )


def role_model(ctx: RunContext, role: str, tier: str) -> Any:
    """The role's chat model, built with the configured request timeout."""
    return build_model(ctx.settings, model_for(ctx.settings, role, tier), role=role, tier=tier)


def role_skills(ctx: RunContext, role: str, base: Sequence[str]) -> list[Path]:
    """`base` skills (always including official-source-research), then the role's configured
    and enterprise skills, without duplicates."""
    paths = [ctx.skills.path(name) for name in dict.fromkeys([RESEARCH_SKILL, *base])]
    return list(dict.fromkeys([*paths, *ctx.skills.skills_for(role)]))


def skill_source(role: str) -> str:
    return f"{SKILLS_ROOT}/{role}/"


def skill_files(skills: dict[str, list[Path]]) -> dict[str, str]:
    """Each role's skill directories as virtual files under `/skills/<role>/<skill>/`, the
    source the role's Deep Agent loads skills from."""
    files: dict[str, str] = {}
    for role, paths in skills.items():
        for root in paths:
            for f in sorted(p for p in root.rglob("*") if p.is_file()):
                rel = f.relative_to(root).as_posix()
                files[f"{skill_source(role)}{root.name}/{rel}"] = f.read_text(encoding="utf-8")
    return files


def sources_section(
    source_map: SourceMap, areas: Iterable[CoverageArea], *, compact: bool = False
) -> str:
    """Each area's official pages. In full, with the tool, the facts each holds and the evidence
    kind to cite; `compact` lists only the pages and leaves the rest to `source_map_lookup`."""
    if compact:
        return "\n".join(
            [
                "## Official sources: read these pages; source_map_lookup(area) gives the tool, "
                "the facts each holds and the evidence kind to cite"
            ]
            + [
                f"- {area.value}: "
                + "; ".join(
                    dict.fromkeys(
                        e.url_pattern + (f" (surface {e.surface})" if e.surface else "")
                        for e in source_map.entries_for(area)
                    )
                )
                for area in areas
            ]
        )
    lines = ["## Official sources: read these pages for these facts"]
    for area in areas:
        for e in source_map.entries_for(area):
            surface = f", surface {e.surface}" if e.surface else ""
            lines.append(
                f"- {area.value}: {e.url_pattern} ({e.name}, via {e.tool}) holds {e.holds}; "
                f"cite as `{e.evidence_kind}` evidence{surface}"
            )
    return "\n".join(lines)


def profile_section(profile: OrgProfile) -> str:
    data = profile.model_dump(mode="json", exclude_defaults=True)
    body = json.dumps(data, separators=(",", ":"))
    return f"## Organisation profile (effective)\n{body}"


def _shared_line(shared: Any) -> str:
    if isinstance(shared, SharedDecision):
        r = shared.record
        area = r.layer.value if r.layer else r.id
        return (
            f"{area}: {r.chosen} (owned by project {shared.owner_project_id}; to deviate, the "
            f"record lists controls_deviated `{shared.control_id}` with the reason)"
        )
    return shared.model_dump_json() if hasattr(shared, "model_dump_json") else str(shared)


def shared_section(shared: Sequence[Any]) -> str:
    if not shared:
        return ""
    return (
        "## Program shared decisions (stay consistent with these)\n"
        "A deviation needs a decision record arguing why, and the enterprise architect must "
        "sign it off.\n" + "\n".join(f"- {_shared_line(s)}" for s in shared)
    )


def design_sections(
    ctx: RunContext,
    areas: Sequence[CoverageArea],
    *,
    profile: OrgProfile,
    library: Sequence[StandardsPack],
    shared: Sequence[Any],
) -> list[str]:
    return [
        ctx.prompts.get("grounding_rules").text,
        guardrails_for(library, stage=STAGE, areas=areas),
        profile_section(profile),
        shared_section(shared),
    ]


def specialist_specs(
    ctx: RunContext,
    cloud: Cloud,
    areas: Iterable[CoverageArea | str] | None,
    *,
    profile: OrgProfile,
    library: Sequence[StandardsPack],
    shared: Sequence[Any] = (),
    revising: bool = False,
    outline: str | None = None,
) -> list[SubAgent]:
    """One Deep Agents subagent per specialist group touching `areas` (all groups when None).
    When `revising` and `resilience.revision_tools` is set, specialists only get those tools:
    a revision re-checks claims against the earlier records' evidence rather than researching
    again."""
    source_map = source_map_for(ctx, cloud)
    tools = tools_for(ctx, cloud)
    display_name = profile_for(cloud).display_name
    groups = design_groups(ctx)
    allowed = ctx.settings.resilience.revision_tools if revising else None
    specs: list[SubAgent] = []
    for group in groups_for(areas, groups):
        members = groups[group]
        granted = tools.as_langchain_tools(group)
        # Sections identical for every group first, so specialists share a cacheable prefix.
        sections = [
            ctx.prompts.get("specialist").text,
            cloud_section(cloud),
            ctx.prompts.get("grounding_rules").text,
            profile_section(profile),
            shared_section(shared),
            outline or "",
            f"## Your coverage group: {group}\nAreas: {', '.join(a.value for a in members)}",
            sources_section(source_map, members, compact=ctx.settings.design.compact_sources),
            guardrails_for(library, stage=STAGE, areas=members),
        ]
        specs.append(
            {
                "name": group,
                "description": f"{display_name} specialist for the {group} coverage group: designs "
                f"{', '.join(a.value for a in members)} and writes their decision records.",
                "system_prompt": "\n\n".join(s for s in sections if s),
                "tools": granted if allowed is None else [t for t in granted if t.name in allowed],
                "model": role_model(ctx, group, "fast"),
                "skills": [skill_source(group)],
                "middleware": agent_middleware(ctx, group, "fast"),
            }
        )
    return specs
