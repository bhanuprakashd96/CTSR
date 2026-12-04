from __future__ import annotations

from functools import partial
from typing import Any

from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from csa.config import Settings
from csa.context import build_context
from csa.grounding.evidence import all_vendor_hosts
from csa.grounding.source_map import SourceMap
from csa.hooks.policy import ToolPolicyMiddleware
from csa.hooks.stack import middleware_for
from tests.grounding.conftest import RUN_PAGE, VENDORS


async def fetch_status(policy: ToolPolicyMiddleware, url: str) -> str | None:
    request = ToolCallRequest(
        tool_call={"name": "fetch_official_page", "args": {"url": url}, "id": "c1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )

    async def handler(_: Any) -> ToolMessage:
        return ToolMessage(content="ok", tool_call_id="c1")

    result = await policy.awrap_tool_call(request, handler)
    return result.status if isinstance(result, ToolMessage) else None


async def test_registry_vendor_hosts_reach_the_hook_stack(
    s: Settings, source_maps: dict[str, SourceMap]
) -> None:
    factory = partial(middleware_for, vendor_hosts=all_vendor_hosts(VENDORS))
    ctx = build_context(s, middleware_for=factory, source_maps={"gcp": source_maps["gcp"]})
    [policy] = [m for m in factory("ciso", ctx) if isinstance(m, ToolPolicyMiddleware)]
    assert await fetch_status(policy, "https://docs.grafana.com/intro") == "success"
    assert await fetch_status(policy, RUN_PAGE) == "success"
    assert await fetch_status(policy, "https://medium.com/p") == "error"
    assert await fetch_status(policy, "https://docs.aws.amazon.com/x") == "error"
