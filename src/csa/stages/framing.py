"""Framing: requirement text -> brief and scope, then the routing through the framing gates; and
the non-LLM node that registers the brief's requirements once those gates have passed."""

from __future__ import annotations

import inspect
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore
from langgraph.types import Command

from csa.cloud.pack import synthesis
from csa.cloud.profiles import cloud_agnostic_library, library_for_cloud
from csa.context import RunContext
from csa.graph.routing import cloud_note, select_cloud
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.memory.store import NS
from csa.requirements.model import (
    RequirementKind,
    RequirementPriority,
    VerificationMethod,
)
from csa.requirements.registry import RequirementRegistry, normalise_text
from csa.schemas.base import Frozen
from csa.schemas.brief import Assumption, RequirementBrief, RequirementSpec, ScopeAssessment
from csa.schemas.cloud import Cloud
from csa.schemas.profile import OrgProfile
from csa.skills.registry import load_skill_tool, skills_prompt_section
from csa.standards.guardrails import guardrails_for, violation_rule
from csa.standards.model import StandardsPack

ROLE = "framing"
OPTIONAL_TOOLS = ("search_documents", "search_standards")
PREVIOUS_BRIEF_HEADER = (
    "## Previous brief\nUpdate this brief with the clarification above; research is done."
)
REQUIREMENT_SOURCE = "chat"
PROHIBITED_RULE = "eu-ai-act:art5"
HIGH_RISK_REGIME = "EU AI Act high-risk"  # switches the eu-ai-act-high-risk pack on
PAST_DESIGNS_HEADER = "## Past designs (context only: learn from them, never a template to copy)"


class FramingOutput(Frozen):
    brief: RequirementBrief
    scope: ScopeAssessment
    compliance_conflicts: list[str] = []


async def _library(
    ctx: RunContext, store: BaseStore, profile: OrgProfile, org_id: str, cloud: Cloud | None
) -> list[StandardsPack]:
    """Until a cloud is set, only cloud-agnostic packs: no cloud's framework applies yet."""
    packs = ctx.library_for(store, profile, org_id)
    packs = await packs if inspect.isawaitable(packs) else packs
    return library_for_cloud(packs, cloud) if cloud else cloud_agnostic_library(packs)


async def _past_designs(store: BaseStore, ctx: RunContext, org_id: str, text: str) -> list[str]:
    hits = await store.asearch(
        NS.design_summaries(org_id), query=text, limit=ctx.settings.memory.search_limit
    )
    return [s for h in hits if (s := str(h.value.get("summary", "")).strip())]


def _user_message(requirement: str, profile: OrgProfile, past: list[str]) -> str:
    parts = [
        f"## Requirement\n{requirement}",
        f"## Organisation profile\n{profile.model_dump_json(indent=2, exclude_defaults=True)}",
    ]
    if past:
        parts.append(PAST_DESIGNS_HEADER + "\n" + "\n".join(f"- {s}" for s in past))
    return "\n\n".join(parts)


def _banned_products(brief: RequirementBrief, profile: OrgProfile) -> list[str]:
    products = {p.strip().casefold() for p in brief.named_products}
    return [
        f"banned_service:{b}: {b} is banned by the organisation profile"
        for b in profile.banned_services
        if b.strip().casefold() in products
    ]


def _prohibited_use(brief: RequirementBrief) -> list[str]:
    if brief.ai_risk_tier != "prohibited":
        return []
    return [f"{PROHIBITED_RULE}: prohibited AI practice: {brief.ai_risk_reason or 'unstated'}"]


def _risk_tier_overrides(brief: RequirementBrief, state: DesignState) -> dict[str, Any] | None:
    """A high-risk use case adds the EU AI Act high-risk regime, so its controls become `must`;
    a re-frame to a lower tier takes it out again unless the organisation profile lists it."""
    overrides = state.get("profile_overrides") or {}
    current = list(overrides.get("compliance", state["profile"].compliance))
    if brief.ai_risk_tier == "high":
        wanted = current if HIGH_RISK_REGIME in current else [*current, HIGH_RISK_REGIME]
    elif HIGH_RISK_REGIME in state["profile"].compliance:
        wanted = current
    else:
        wanted = [c for c in current if c != HIGH_RISK_REGIME]
    return None if wanted == current else {**overrides, "compliance": wanted}


def _compliance_block(
    out: FramingOutput, profile: OrgProfile, state: DesignState
) -> dict[str, Any] | None:
    approved = {e.rule for e in state.get("exceptions", [])}
    found = [
        *out.compliance_conflicts,
        *_banned_products(out.brief, profile),
        *_prohibited_use(out.brief),
    ]
    violations = [v for v in dict.fromkeys(found) if violation_rule(v) not in approved]
    return {"origin": "framing", "violations": violations} if violations else None


def _at_cap(brief: RequirementBrief) -> RequirementBrief:
    """Gaps still open at the clarification limit become critical assumptions."""
    gaps = [Assumption(text=gap, critical=True) for gap in brief.missing_critical]
    return brief.model_copy(
        update={"assumptions": [*brief.assumptions, *gaps], "missing_critical": []}
    )


def _next_node(scope: ScopeAssessment, block: dict[str, Any] | None, asking: bool) -> str:
    if asking:
        return "ask_missing_facts"
    if not scope.fits_one_design:
        return "decomposition_gate"
    return "compliance_gate" if block else "register_requirements"


async def framing_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    store = get_store()
    org_id = state["org_id"]
    profile = effective_profile(state)
    requirement = state["requirement"]
    library = await _library(ctx, store, profile, org_id, state.get("cloud"))
    skill_paths = ctx.skills.skills_for(ROLE)
    system = "\n\n".join(
        part
        for part in (
            ctx.prompts.get(ROLE).text,
            guardrails_for(library, stage=ROLE, areas=()),
            skills_prompt_section(skill_paths),
        )
        if part
    )
    previous = state.get("brief") if state.get("clarified") else None
    tools: list[BaseTool] = []
    # a re-frame after a clarification only folds the answer in; synthesis frames without tools
    if previous is None and not synthesis(ctx):
        tools = [load_skill_tool(skill_paths)] if skill_paths else []
        box = ctx.tools.get(design_cloud(state))
        tools += [box[name] for name in OPTIONAL_TOOLS if box is not None and name in box]
    past = await _past_designs(store, ctx, org_id, requirement)
    user = _user_message(requirement, profile, past)
    if previous is not None:
        user += f"\n\n{PREVIOUS_BRIEF_HEADER}\n{previous.model_dump_json(exclude_defaults=True)}"
    out = await ctx.runner.run(ROLE, system=system, user=user, schema=FramingOutput, tools=tools)

    asking = bool(out.brief.missing_critical) and (
        state.get("clarification_round", 0) < ctx.settings.review.max_clarification_rounds
    )
    brief = out.brief if asking or not out.brief.missing_critical else _at_cap(out.brief)
    block = _compliance_block(out, profile, state)
    update: dict[str, Any] = {
        "brief": brief,
        "scope": out.scope,
        "compliance_block": block,
        "cloud": select_cloud(brief.named_clouds),
        "clarified": False,
    }
    if overrides := _risk_tier_overrides(brief, state):
        update["profile_overrides"] = overrides
    note = cloud_note(brief.named_clouds)
    if note and note not in state.get("stage_notes", []):
        update["stage_notes"] = [note]
    return Command(update=update, goto=_next_node(out.scope, block, asking))


_NFR_METHODS: dict[str, VerificationMethod] = {
    "scale": "load",
    "latency": "load",
    "availability": "dr",
    "rto": "dr",
    "rpo": "dr",
    "compliance": "security",
    "security": "security",
    "budget": "inspection",
    "residency": "inspection",
    "team_skills": "inspection",
    "ai_risk_tier": "inspection",
}


def _spec_for(
    text: str, kind: RequirementKind, nfr_key: str | None, by_text: dict[str, RequirementSpec]
) -> tuple[RequirementPriority, str, VerificationMethod]:
    if hit := by_text.get(normalise_text(text)):
        return hit.priority, hit.acceptance_criteria, hit.verification_method
    if nfr_key:
        if hit := by_text.get(normalise_text(nfr_key)):
            return hit.priority, hit.acceptance_criteria, hit.verification_method
        method = _NFR_METHODS.get(nfr_key.strip().lower(), "integration")
        return "must", text, method
    return "must", text, "integration"


async def register_requirements_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    brief = state["brief"]
    thread_id = get_config()["configurable"]["thread_id"]
    by_text = {normalise_text(s.text): s for s in brief.requirement_specs}
    items: list[tuple[str, RequirementKind, str | None]] = [
        *((text, "functional", None) for text in brief.functional),
        *(
            (f"{name}: {target}", "non_functional", name)
            for name, target in brief.non_functional.items()
        ),
    ]
    if brief.ai_risk_tier != "none":
        tier = f"ai_risk_tier: {brief.ai_risk_tier}: {brief.ai_risk_reason}".rstrip(": ")
        items.append((tier, "non_functional", "ai_risk_tier"))
    request = str(state.get("requirement") or "").strip()
    if not items and request:  # every design must trace to something: at least the request itself
        items = [(request, "functional", None)]
    registry = RequirementRegistry(state["org_id"])
    store = get_store()
    registered = []
    for index, (text, kind, nfr_key) in enumerate(items):
        priority, criteria, method = _spec_for(text, kind, nfr_key, by_text)
        registered.append(
            await registry.register(
                store,
                text,
                kind,
                state["project_id"],
                REQUIREMENT_SOURCE,
                idem_key=f"{thread_id}:{state['run_seq']}:{index}",
                program_id=state.get("program_id"),
                priority=priority,
                acceptance_criteria=criteria,
                verification_method=method,
            )
        )
    return {"requirements": registered}
