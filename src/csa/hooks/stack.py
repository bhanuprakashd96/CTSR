"""The per-role middleware stack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from csa.context import RunContext
from csa.hooks.audit import AuditMiddleware
from csa.hooks.cache import ToolCacheMiddleware
from csa.hooks.evidence import EvidenceStampMiddleware
from csa.hooks.policy import BudgetMiddleware, ToolPolicyMiddleware, host_allowed
from csa.hooks.validation import OutputValidationMiddleware, Validator


def official_hosts(source_maps: Any) -> frozenset[str]:
    """Official and vendor hosts from `ctx.source_maps`: one object exposing
    `official_hosts()`, or a mapping of such objects."""
    if source_maps is None:
        return frozenset()
    maps = source_maps.values() if isinstance(source_maps, dict) else [source_maps]
    return frozenset(h for m in maps for h in m.official_hosts())


def middleware_for(
    role: str, ctx: RunContext, validators: Sequence[Validator] = ()
) -> list[AgentMiddleware]:
    """Audit, budget, policy, cache, evidence, validation, outermost first. A role with no
    policy entry gets no tools."""
    hosts = official_hosts(ctx.source_maps)
    return [
        AuditMiddleware(role),
        BudgetMiddleware(ctx.budget, role),
        ToolPolicyMiddleware(role, set(ctx.settings.hooks.tool_policy.get(role, ())), hosts),
        ToolCacheMiddleware(ctx.settings.cache.tool_ttl_s),
        EvidenceStampMiddleware(
            ctx.settings.grounding.strip_query_params,
            lambda url: "official" if host_allowed(url, hosts) else "community",
        ),
        OutputValidationMiddleware(validators),
    ]
