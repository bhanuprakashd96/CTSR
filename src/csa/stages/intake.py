"""Intake: the first node of every turn. Owns identity, project id and run sequence, and decides
whether the turn is a first run or a refinement of an existing package. A first run in an org
that already has other projects' requirements is classified and placed before framing."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.config import get_config, get_store
from langgraph.types import Command

from csa.context import RunContext
from csa.graph.state import DesignState
from csa.memory.store import NS
from csa.requirements.intake import classify_intake
from csa.requirements.registry import RequirementRegistry
from csa.schemas.profile import OrgProfile

PROFILE_KEY = "current"
DEFAULT_USER = "local"


def latest_human_text(state: DesignState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.text)
    raise ValueError("intake needs a human message")


async def _load_profile(org_id: str) -> OrgProfile:
    item = await get_store().aget(NS.profile(org_id), PROFILE_KEY)
    return OrgProfile.model_validate(item.value) if item else OrgProfile()


async def intake_node(state: DesignState, *, ctx: RunContext) -> Command[Any]:
    org_id = ctx.settings.org_id
    review = ctx.settings.review
    update: dict[str, Any] = {
        "org_id": org_id,
        "user_id": get_config().get("configurable", {}).get("user_id", DEFAULT_USER),
        "project_id": state.get("project_id") or str(uuid.uuid4()),
        "run_seq": state.get("run_seq", 0) + 1,
        "profile": await _load_profile(org_id),
        "external_review": state.get("external_review", review.external_review_default),
        "review_gates": state.get("review_gates", list(review.review_gates_default)),
    }
    if state.get("package_path"):
        return Command(update=update, goto="refine")
    text = latest_human_text(state)
    update |= {"requirement": text, "clarification_round": 0}
    registry = RequirementRegistry(org_id)
    store, project_id = get_store(), update["project_id"]
    if not any(r.is_live and r.project_id != project_id for r in await registry.list(store)):
        return Command(update=update, goto="framing")
    result = await classify_intake(text, registry, ctx, store=store, project_id=project_id)
    update |= {"intake_result": result, "requirements": []}
    return Command(update=update, goto="requirement_placement")
