"""Dedicated solution-architecture diagrammer: translates a `DiagramPlan` and settled
`CloudDesign` into rich `DiagramView`s and Draw.io `<mxfile>` XML via `@drawio/mcp`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from pydantic import Field

from csa.context import RunContext
from csa.deliverables.diagram_planner import DiagramPlan, plan_diagrams, planning_context_json
from csa.deliverables.diagram_views import fallback_views_from_plan, repair_views
from csa.deliverables.drawio import drawio_mismatches, to_drawio
from csa.graph.state import DesignState
from csa.grounding.mcp_tools import load_drawio_mcp_tools
from csa.runtime.stage_cache import cached_run, intermediate_dir, payload_hash, write_intermediate
from csa.schemas.base import Frozen
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramView
from csa.skills.registry import load_skill_tool, skills_prompt_section

log = logging.getLogger(__name__)

DIAGRAMMER_ROLE = "diagrammer"


class DiagrammerOutput(Frozen):
    """Structured output returned by the diagrammer agent."""

    views: list[DiagramView] = Field(min_length=1)
    drawio_xml: str | None = None


@dataclass(frozen=True)
class DiagramGenerationResult:
    plan: DiagramPlan
    views: list[DiagramView]
    drawio_xml: str
    used_mcp: bool
    gaps: tuple[str, ...] = ()


def is_valid_drawio_xml(xml_text: str | None) -> bool:
    """Validate that XML parses cleanly as a Draw.io `<mxfile>` with at least one `<diagram>`."""
    if not xml_text or "<mxfile" not in xml_text:
        return False
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return False
    return root.tag == "mxfile" and bool(root.findall("diagram"))


async def _resolve_drawio_tools(ctx: RunContext) -> list[Any]:
    tools: list[Any] = list(ctx.drawio_mcp_tools)
    if not tools and ctx.settings.diagramming.use_mcp:
        tools = await load_drawio_mcp_tools(
            ctx.settings.diagramming.mcp_command,
            ctx.settings.diagramming.mcp_args,
        )
    if ctx.skills is not None:
        try:
            paths = list(dict.fromkeys(ctx.skills.skills_for(DIAGRAMMER_ROLE)))
            if paths:
                tools.append(load_skill_tool(paths))
        except (AttributeError, KeyError):
            pass
    return tools


def _diagrammer_system(ctx: RunContext) -> str:
    prompt_text = ctx.prompts.get(DIAGRAMMER_ROLE).text if ctx.prompts else ""
    skill_text = ""
    if ctx.skills is not None:
        try:
            skill_text = skills_prompt_section(ctx.skills.skills_for(DIAGRAMMER_ROLE))
        except (AttributeError, KeyError):
            skill_text = ""
    return "\n\n".join(part for part in (prompt_text, skill_text) if part)


async def generate_design_diagrams(
    ctx: RunContext,
    design: CloudDesign,
    *,
    state: DesignState | None = None,
) -> DiagramGenerationResult:
    """Two-step diagram pipeline:
    1. Plan required views & presentation zones (`plan_diagrams`).
    2. Invoke `diagrammer` agent with `@drawio/mcp` tools (if available) to generate views +
       rich `<mxfile>` XML, repairing invariants and falling back cleanly when offline."""
    plan = await plan_diagrams(ctx, design, state=state)
    project_id = (state or {}).get("project_id", "unscoped")
    org_id = (state or {}).get("org_id", ctx.settings.org_id)
    run_seq = (state or {}).get("run_seq", 0)
    write_intermediate(ctx.settings, project_id, run_seq, "05_diagram_plan.json", plan)

    if ctx.runner is None or ctx.prompts is None or not ctx.settings.diagramming.use_agent:
        return _from_views(plan, *fallback_views_from_plan(plan, design), used_mcp=False)

    tools = await _resolve_drawio_tools(ctx)
    has_mcp = any(t.name in {"create_drawio_file", "search_shapes"} for t in tools)
    target_path = intermediate_dir(ctx.settings, project_id, run_seq) / "agent_diagrams.drawio"
    context_json = planning_context_json(design, state)
    plan_json = plan.model_dump_json()
    mcp_note = (
        f"\n@drawio/mcp tools are loaded. You may inspect shapes with `search_shapes` and "
        f"optionally write the multi-page Draw.io file to `{target_path}` via "
        "`create_drawio_file` (`postLayout='auto'`)."
        if has_mcp
        else ""
    )
    user = (
        f"Generate all {len(plan.diagrams)} planned diagrams matching this DiagramPlan and design."
        f"{mcp_note}\n\n## DiagramPlan\n{plan_json}\n\n## Design summary\n{context_json}"
    )
    system = _diagrammer_system(ctx)
    # Only a file this invocation writes may be delivered.
    target_path.unlink(missing_ok=True)

    try:
        out = await cached_run(
            ctx,
            DIAGRAMMER_ROLE,
            unit_key="diagrams",
            project_id=project_id,
            org_id=org_id,
            system=system,
            user=user,
            schema=DiagrammerOutput,
            tier=ctx.settings.diagramming.tier,
            extra_fingerprint=payload_hash({"plan": plan_json, "mcp": has_mcp}),
            run_fn=lambda: ctx.runner.run(
                DIAGRAMMER_ROLE,
                system=system,
                user=user,
                schema=DiagrammerOutput,
                tools=tools,
                tier=ctx.settings.diagramming.tier,
            ),
        )
        agent_xml = out.drawio_xml
        if not is_valid_drawio_xml(agent_xml) and Path(target_path).is_file():
            agent_xml = Path(target_path).read_text(encoding="utf-8")
        if is_valid_drawio_xml(agent_xml) and not Path(target_path).is_file():
            Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            Path(target_path).write_text(agent_xml or "", encoding="utf-8")
        views, gaps = repair_views(out.views, design)
        off_plan = plan_mismatches(plan, views)
        if off_plan:
            views, gaps = fallback_views_from_plan(plan, design)
            gaps = [*gaps, f"diagram agent views not used: {off_plan[0]}"]
            return _from_views(plan, views, gaps, used_mcp=False)
        return _from_views(plan, views, gaps, used_mcp=has_mcp, agent_xml=agent_xml)
    except Exception as exc:
        log.warning("diagrammer agent failed (%s); falling back to plan-driven views", exc)
        return _from_views(plan, *fallback_views_from_plan(plan, design), used_mcp=False)


def plan_mismatches(plan: DiagramPlan, views: Sequence[DiagramView]) -> list[str]:
    """How the views differ from the approved plan: each planned view, by id and kind, and no
    other."""
    wanted = {d.id: d.kind for d in plan.diagrams}
    got = {v.id: v.kind for v in views}
    out = [f"planned view {i} ({k}) is missing" for i, k in wanted.items() if i not in got]
    out += [f"view {i} is not in the plan" for i in got if i not in wanted]
    out += [
        f"view {i} is a {got[i]} view, planned as {k}"
        for i, k in wanted.items()
        if i in got and got[i] != k
    ]
    return out


def _from_views(
    plan: DiagramPlan,
    views: list[DiagramView],
    gaps: list[str],
    *,
    used_mcp: bool,
    agent_xml: str | None = None,
) -> DiagramGenerationResult:
    """The result for views already repaired. The agent's draw.io file (laid out with the
    draw.io MCP) is delivered only when it shows exactly these views; otherwise the file is
    drawn from the views, so every format carries the same architecture."""
    mismatches = drawio_mismatches(agent_xml, views) if agent_xml else ["no agent file"]
    if agent_xml and mismatches:
        gaps = [*gaps, f"draw.io file from the diagram agent not used: {mismatches[0]}"]
    chosen = agent_xml if agent_xml and not mismatches else to_drawio(views)
    return DiagramGenerationResult(
        plan=plan,
        views=views,
        drawio_xml=chosen,
        used_mcp=used_mcp and not mismatches,
        gaps=tuple(dict.fromkeys(gaps)),
    )
