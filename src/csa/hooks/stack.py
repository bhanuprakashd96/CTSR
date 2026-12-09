"""The per-role middleware stack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from csa.context import RunContext
from csa.hooks.audit import AuditMiddleware
from csa.hooks.cache import ToolCacheMiddleware
from csa.hooks.evidence import EvidenceStampMiddleware
from csa.hooks.page_query import PageQueryMiddleware
from csa.hooks.policy import (
    BudgetMiddleware,
    ToolPolicyMiddleware,
    ToolTurnLimitMiddleware,
    host_allowed,
)
from csa.hooks.validation import OutputValidationMiddleware, Validator
from csa.schemas.decision import COVERAGE_GROUPS

LEAD_TURNS_PER_GROUP = 2


def lead_min_workspace_turns(extra_turns: int) -> int:
    """Tool turns a delegating lead needs: two per coverage group plus `extra_turns`."""
    return len(COVERAGE_GROUPS) * LEAD_TURNS_PER_GROUP + extra_turns


def official_hosts(source_maps: Any) -> frozenset[str]:
    """Official hosts from `ctx.source_maps`: one object exposing `official_hosts()`, or a
    mapping of such objects."""
    if source_maps is None:
        return frozenset()
    maps = source_maps.values() if isinstance(source_maps, dict) else [source_maps]
    return frozenset(h for m in maps for h in m.official_hosts())


def _tier(url: str, official: frozenset[str], vendor: frozenset[str]) -> str:
    if host_allowed(url, official):
        return "official"
    return "vendor" if host_allowed(url, vendor) else "community"


def middleware_for(
    role: str,
    ctx: RunContext,
    validators: Sequence[Validator] = (),
    vendor_hosts: frozenset[str] = frozenset(),
) -> list[AgentMiddleware]:
    """Audit, budget, policy, turn limit, page query, cache, evidence, validation, outermost
    first. A role with no policy entry gets no tools. `vendor_hosts` are the third-party/OSS
    source domains from the vendor registry; with the official hosts they form the fetch
    allow-list."""
    official = official_hosts(ctx.source_maps)
    allowed_hosts = official | vendor_hosts
    allowed = set(ctx.settings.hooks.tool_policy.get(role, ()))
    resilience = ctx.settings.resilience
    max_turns = resilience.role_tool_turns.get(role, resilience.max_tool_turns)
    lead_turns = lead_min_workspace_turns(ctx.settings.resilience.lead_extra_tool_turns)
    max_total = max(2 * max_turns, lead_turns) if "task" in allowed else None
    return [
        AuditMiddleware(role),
        BudgetMiddleware(ctx.budget, role, ctx.settings.resilience.model_usd_per_mtok),
        ToolPolicyMiddleware(role, allowed, allowed_hosts),
        ToolTurnLimitMiddleware(max_turns, max_total_turns=max_total),
        PageQueryMiddleware(),
        ToolCacheMiddleware(
            ctx.settings.cache.tool_ttl_s,
            max_output_chars=ctx.settings.cache.tool_output_max_chars,
        ),
        EvidenceStampMiddleware(
            ctx.settings.grounding.strip_query_params,
            lambda url: _tier(url, official, vendor_hosts),
        ),
        OutputValidationMiddleware(validators),
    ]
