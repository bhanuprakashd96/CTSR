from typing import Any

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore
from pydantic import BaseModel

from csa.config import Settings
from csa.context import RunContext
from csa.hooks.audit import AuditMiddleware
from csa.hooks.cache import ToolCacheMiddleware
from csa.hooks.evidence import EvidenceStampMiddleware, canonical_url, cited_ok
from csa.hooks.page_query import PageQueryMiddleware
from csa.hooks.policy import BudgetMiddleware, ToolPolicyMiddleware, ToolTurnLimitMiddleware
from csa.hooks.stack import middleware_for
from csa.hooks.validation import OutputInvalid, OutputValidationMiddleware
from csa.runtime.budget import BudgetExceeded, CallBudget
from csa.runtime.runner import LangChainAgentRunner, MalformedModelOutput
from csa.schemas.decision import Evidence
from tests.fakes import FakeAgentRunner, ScriptedChatModel, tool_call
from tests.hooks.conftest import (
    DONE,
    PAGE,
    Calls,
    Clock,
    config,
    run_agent,
    tool_messages,
    values,
)

OFFICIAL = frozenset({"cloud.google.com"})
STRIP = ["utm_*", "gclid"]


def official_tier(url: str) -> str:
    return "official" if "cloud.google.com" in url else "community"


def policy(allowed: set[str]) -> ToolPolicyMiddleware:
    return ToolPolicyMiddleware("ciso", allowed, OFFICIAL)


async def test_critic_cannot_call_write_tool(
    store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    script = [tool_call("write_file", {"path": "/x", "content": "y"}), DONE]
    messages = await run_agent(
        store, tools, [AuditMiddleware("ciso"), policy({"fetch_official_page"})], script
    )
    [denied] = tool_messages(messages)
    assert denied.status == "error" and "not permitted for role 'ciso'" in str(denied.text)
    assert calls.write == 0
    audit = await values(store, "default", "audit", "t1")
    ends = [a for a in audit if a["event"] == "tool_end"]
    assert [(a["tool"], a["status"]) for a in ends] == [("write_file", "error")]
    assert {a["event"] for a in audit} >= {"agent_start", "agent_end", "tool_start"}


async def test_official_fetch_to_blog_host_is_denied(
    store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    script = [
        tool_call("fetch_official_page", {"url": "https://medium.com/some-post"}, "c1"),
        tool_call("fetch_official_page", {"url": "https://cloud.google.com/run/docs"}, "c2"),
        tool_call("fetch_official_page", {"url": "https://docs.cloud.google.com/x"}, "c3"),
        DONE,
    ]
    messages = await run_agent(store, tools, [policy({"fetch_official_page"})], script)
    blog, official, sub = tool_messages(messages)
    assert blog.status == "error" and "medium.com" in str(blog.text)
    assert official.status == "success" and sub.status == "success"
    assert calls.fetch == 2


def test_policy_shows_the_model_only_its_own_tools(tools: list[BaseTool]) -> None:
    from langchain.agents.middleware.types import ModelRequest

    seen: list[str] = []

    async def handler(req: Any) -> Any:
        seen.extend(t.name for t in req.tools)

    request = ModelRequest(model=ScriptedChatModel(script=[]), messages=[], tools=tools)
    import asyncio

    asyncio.run(policy({"fetch_official_page"}).awrap_model_call(request, handler))
    assert seen == ["fetch_official_page"]


def fetch(n: int) -> AIMessage:
    return tool_call("fetch_official_page", {"url": PAGE}, f"f{n}")


def write(n: int) -> AIMessage:
    return tool_call("write_file", {"path": f"/d{n}", "content": "x"}, f"w{n}")


async def test_research_tools_are_hidden_after_the_turn_limit_and_all_tools_at_twice_it(
    tools: list[BaseTool],
) -> None:
    from langchain.agents.middleware.types import ModelRequest, ModelResponse

    seen: list[list[str]] = []

    async def handler(req: Any) -> Any:
        seen.append(sorted(t.name for t in req.tools))
        return ModelResponse(result=[AIMessage("ok")])

    limit = ToolTurnLimitMiddleware(2)
    for turns in (1, 2, 4):
        history = [HumanMessage("go"), *(fetch(n) for n in range(turns))]
        request = ModelRequest(model=ScriptedChatModel(script=[]), messages=history, tools=tools)
        await limit.awrap_model_call(request, handler)
    assert seen == [
        ["fetch_official_page", "gcp_price_lookup", "write_file"],
        ["write_file"],
        [],
    ]


async def test_an_agent_that_never_stops_researching_ends_at_the_turn_limit(
    store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    endless = [fetch(n) for n in range(50)]
    messages = await run_agent(store, tools, [ToolTurnLimitMiddleware(3)], endless)
    assert calls.fetch == 3
    assert not messages[-1].tool_calls


async def test_workspace_tools_keep_working_until_twice_the_turn_limit(
    store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    script = [fetch(0), fetch(1), *(write(n) for n in range(50))]
    messages = await run_agent(store, tools, [ToolTurnLimitMiddleware(2)], script)
    assert (calls.fetch, calls.write) == (2, 2)
    assert not messages[-1].tool_calls


async def test_workspace_turns_do_not_use_up_the_research_budget(
    store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    script = [write(0), write(1), fetch(0), fetch(1), fetch(2), write(2), write(3)]
    messages = await run_agent(store, tools, [ToolTurnLimitMiddleware(3)], script)
    assert (calls.fetch, calls.write) == (3, 3)
    assert not messages[-1].tool_calls


async def test_cache_hit_is_recorded_in_evidence_ledger(
    store: BaseStore, tools: list[BaseTool], clock: Clock
) -> None:
    mw: list[AgentMiddleware] = [
        ToolCacheMiddleware({"docs": 100}, clock),
        EvidenceStampMiddleware(STRIP, official_tier, clock),
    ]
    script = [tool_call("fetch_official_page", {"url": PAGE + "?utm_source=x#frag"}), DONE]
    await run_agent(store, tools, [policy({"fetch_official_page"}), *mw], script, config("p1"))
    clock.advance(10)
    await run_agent(store, tools, [policy({"fetch_official_page"}), *mw], script, config("p2"))
    [entry] = await values(store, "default", "evidence", "p2")
    assert entry["url"] == PAGE
    assert entry["tier"] == "official"
    assert entry["retrieved_at"].startswith("2026-12-04T12:00:00")


async def test_cache_hit_skips_tool_and_keeps_original_retrieved_at(
    store: BaseStore, tools: list[BaseTool], calls: Calls, clock: Clock
) -> None:
    mw: list[AgentMiddleware] = [
        ToolCacheMiddleware({"docs": 100}, clock),
        EvidenceStampMiddleware(STRIP, official_tier, clock),
    ]
    script = [tool_call("fetch_official_page", {"url": PAGE}), DONE]
    first = await run_agent(store, tools, mw, script)
    clock.advance(50)
    second = await run_agent(store, tools, mw, script)
    assert calls.fetch == 1
    [a], [b] = tool_messages(first), tool_messages(second)
    assert a.text == b.text
    assert b.additional_kwargs["cache_hit"] is True
    assert b.additional_kwargs["evidence"] == a.additional_kwargs["evidence"]
    assert b.additional_kwargs["evidence"][0]["retrieved_at"].startswith("2026-12-04T12:00:00")


async def test_cache_expires_by_kind_ttl(
    store: BaseStore, tools: list[BaseTool], calls: Calls, clock: Clock
) -> None:
    mw: list[AgentMiddleware] = [
        ToolCacheMiddleware({"docs": 100, "price": 5}, clock),
        EvidenceStampMiddleware(STRIP, official_tier, clock),
    ]
    fetch = [tool_call("fetch_official_page", {"url": PAGE}), DONE]
    price = [tool_call("gcp_price_lookup", {"sku": "a"}), DONE]
    await run_agent(store, tools, mw, fetch)
    await run_agent(store, tools, mw, price)
    clock.advance(50)
    await run_agent(store, tools, mw, fetch)
    assert calls.fetch == 1
    spend_before = await values(store, "cache", "gcp_price_lookup")
    await run_agent(store, tools, mw, price)
    refreshed = await values(store, "cache", "gcp_price_lookup")
    assert refreshed[0]["stored_at"] > spend_before[0]["stored_at"]
    clock.advance(60)
    await run_agent(store, tools, mw, fetch)
    assert calls.fetch == 2


async def test_cache_never_wraps_write_tools(
    store: BaseStore, tools: list[BaseTool], calls: Calls, clock: Clock
) -> None:
    script = [tool_call("write_file", {"path": "/x", "content": "y"}), DONE]
    mw: list[AgentMiddleware] = [ToolCacheMiddleware({"docs": 100}, clock)]
    await run_agent(store, tools, mw, script)
    await run_agent(store, tools, mw, script)
    assert calls.write == 2
    assert await values(store, "cache", "write_file") == []


async def test_cited_ok_false_for_unfetched_url_true_for_ledgered_or_unverified(
    store: BaseStore, tools: list[BaseTool], clock: Clock
) -> None:
    def ev(url: str) -> Evidence:
        return Evidence.model_validate(
            {"claim": "c", "source_url": url, "retrieved_at": clock(), "kind": "docs"}
        )

    mw: list[AgentMiddleware] = [EvidenceStampMiddleware(STRIP, official_tier, clock)]
    script = [tool_call("fetch_official_page", {"url": PAGE + "?gclid=abc"}), DONE]
    await run_agent(store, tools, mw, script)

    assert await cited_ok(ev(PAGE), store, "default", "p1") is True
    assert await cited_ok(ev("https://cloud.google.com/other"), store, "default", "p1") is False
    assert await cited_ok(ev(PAGE), store, "default", "other-project") is False
    assert await cited_ok(ev("UNVERIFIED"), store, "default", "other-project") is True


async def test_paid_tool_call_is_charged_to_budget(
    s: Settings, store: BaseStore, tools: list[BaseTool], clock: Clock
) -> None:
    budget = CallBudget(s)
    mw: list[AgentMiddleware] = [
        BudgetMiddleware(budget, "finops"),
        ToolCacheMiddleware({"price": 100}, clock),
    ]
    script = [tool_call("gcp_price_lookup", {"sku": "a"}), DONE]
    await run_agent(store, tools, mw, script)
    await run_agent(store, tools, mw, script)
    summary = await budget.summary(store, "default", "t1", 1)
    assert summary["by_role"]["finops"]["calls"] == 4
    assert summary["usd"] == pytest.approx(0.05)


async def test_model_calls_past_the_ceiling_raise(
    s: Settings, store: BaseStore, tools: list[BaseTool]
) -> None:
    tight = s.model_copy(
        update={
            "resilience": s.resilience.model_copy(update={"run_model_call_ceiling": 1}),
        }
    )
    script = [tool_call("gcp_price_lookup", {"sku": "a"}), DONE]
    with pytest.raises(BudgetExceeded):
        await run_agent(store, tools, [BudgetMiddleware(CallBudget(tight))], script)


async def test_model_token_usage_is_priced_and_charged(
    s: Settings, store: BaseStore, tools: list[BaseTool]
) -> None:
    budget = CallBudget(s)
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "total_tokens": 1_100_000}
    script = [AIMessage(content="done", usage_metadata=usage)]
    rates = {"input": 2.0, "output": 10.0}
    await run_agent(store, tools, [BudgetMiddleware(budget, "ciso", rates)], script)
    summary = await budget.summary(store, "default", "t1", 1)
    assert summary["usd"] == pytest.approx(3.0)
    assert summary["by_role"]["ciso"]["calls"] == 1


async def test_cached_input_is_priced_at_cache_rates_and_tokens_are_recorded(
    s: Settings, store: BaseStore, tools: list[BaseTool]
) -> None:
    budget = CallBudget(s)
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 0,
        "total_tokens": 1_000_000,
        "input_token_details": {"cache_read": 600_000, "cache_creation": 200_000},
    }
    script = [AIMessage(content="done", usage_metadata=usage)]
    await run_agent(store, tools, [BudgetMiddleware(budget, "ciso", {"input": 1.0})], script)
    summary = await budget.summary(store, "default", "t1", 1)
    # 200k uncached at 1.0 + 600k read at 0.1 + 200k written at 1.25 (per MTok)
    assert summary["usd"] == pytest.approx(0.2 + 0.06 + 0.25)
    expected = {"input": 1_000_000, "cache_read": 600_000, "cache_write": 200_000, "output": 0}
    assert summary["tokens"] == expected
    assert summary["by_role"]["ciso"]["tokens"] == expected


async def test_deepseek_cache_hits_in_the_raw_usage_are_counted(
    s: Settings, store: BaseStore, tools: list[BaseTool]
) -> None:
    budget = CallBudget(s)
    usage = {"input_tokens": 1000, "output_tokens": 0, "total_tokens": 1000}
    raw = {"token_usage": {"prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 200}}
    script = [AIMessage(content="done", usage_metadata=usage, response_metadata=raw)]
    await run_agent(store, tools, [BudgetMiddleware(budget, "ciso", {"input": 1.0})], script)
    summary = await budget.summary(store, "default", "t1", 1)
    assert summary["tokens"]["cache_read"] == 800


async def test_model_spend_past_the_limit_raises(
    s: Settings, store: BaseStore, tools: list[BaseTool]
) -> None:
    capped = s.model_copy(
        update={"resilience": s.resilience.model_copy(update={"run_spend_limit_usd": 1.0})}
    )
    usage = {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}
    script = [AIMessage(content="done", usage_metadata=usage)]
    mw: list[AgentMiddleware] = [BudgetMiddleware(CallBudget(capped), "ciso", {"input": 2.0})]
    with pytest.raises(BudgetExceeded):
        await run_agent(store, tools, mw, script)


class Source:
    def official_hosts(self) -> frozenset[str]:
        return OFFICIAL


def make_ctx(s: Settings, source_maps: Any = None) -> RunContext:
    return RunContext(
        settings=s,
        runner=FakeAgentRunner({}),
        budget=CallBudget(s),
        tools={},
        design_agent_factory=None,
        library_for=None,
        skills=None,
        prompts=None,
        source_maps=source_maps,
    )


def test_stack_order(s: Settings) -> None:
    stack = middleware_for("ciso", make_ctx(s, Source()))
    assert [type(m) for m in stack] == [
        AuditMiddleware,
        BudgetMiddleware,
        ToolPolicyMiddleware,
        ToolTurnLimitMiddleware,
        PageQueryMiddleware,
        ToolCacheMiddleware,
        EvidenceStampMiddleware,
        OutputValidationMiddleware,
    ]


async def test_stack_denies_by_default_and_uses_source_map_hosts(
    s: Settings, store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    ctx = make_ctx(s, {"gcp": Source()})
    script = [
        tool_call("write_file", {"path": "/x", "content": "y"}, "c1"),
        tool_call("fetch_official_page", {"url": "https://medium.com/p"}, "c2"),
        tool_call("fetch_official_page", {"url": PAGE}, "c3"),
        DONE,
    ]
    messages = await run_agent(store, tools, middleware_for("ciso", ctx), script)
    statuses = [m.status for m in tool_messages(messages)]
    assert statuses == ["error", "error", "success"]
    assert (calls.write, calls.fetch) == (0, 1)
    [entry] = await values(store, "default", "evidence", "p1")
    assert entry["url"] == PAGE
    unknown = await run_agent(
        store,
        tools,
        middleware_for("no_such_role", ctx),
        [tool_call("fetch_official_page", {"url": PAGE}), DONE],
    )
    assert [m.status for m in tool_messages(unknown)] == ["error"]


class Out(BaseModel):
    answer: str


def no_forbidden_word(out: BaseModel) -> list[str]:
    return ["answer contains 'maybe'"] if "maybe" in getattr(out, "answer", "") else []


def runner_with_validator(s: Settings, monkeypatch: pytest.MonkeyPatch, model: Any) -> Any:
    from csa.runtime import attempts

    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: model)
    return LangChainAgentRunner(s, lambda role: [OutputValidationMiddleware([no_forbidden_word])])


async def test_validator_failure_is_revised_once_then_succeeds(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(
        script=[tool_call("Out", {"answer": "maybe"}), tool_call("Out", {"answer": "yes"})]
    )
    runner = runner_with_validator(s, monkeypatch, model)
    assert await runner.run("lead", system="s", user="q", schema=Out) == Out(answer="yes")
    assert model.requests == 2


async def test_validator_failure_after_every_revision_raises_malformed_output(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[tool_call("Out", {"answer": "maybe"})] * 3)
    runner = runner_with_validator(s, monkeypatch, model)
    with pytest.raises(MalformedModelOutput, match="maybe"):
        await runner.run("lead", system="s", user="q", schema=Out)
    assert model.requests == 1 + s.resilience.max_schema_revisions


def test_output_invalid_carries_every_violation() -> None:
    err = OutputInvalid(["a", "b"])
    assert err.violations == ["a", "b"] and "a; b" in str(err)


def test_canonical_url_lowercases_host_drops_fragment_and_tracking_params() -> None:
    url = "https://Cloud.Google.com/run?utm_source=x&keep=1&gclid=z#top"
    assert canonical_url(url, STRIP) == "https://cloud.google.com/run?keep=1"
    assert canonical_url("https://cloud.google.com", STRIP) == "https://cloud.google.com/"


async def test_vendor_host_is_allowed_and_ledgered_as_vendor(
    s: Settings, store: BaseStore, tools: list[BaseTool], calls: Calls
) -> None:
    ctx = make_ctx(s, Source())
    vendor_page = "https://docs.grafana.com/intro"
    script = [
        tool_call("fetch_official_page", {"url": vendor_page}, "c1"),
        tool_call("fetch_official_page", {"url": "https://medium.com/p"}, "c2"),
        DONE,
    ]
    mw = middleware_for("ciso", ctx, vendor_hosts=frozenset({"grafana.com"}))
    messages = await run_agent(store, tools, mw, script)
    assert [m.status for m in tool_messages(messages)] == ["success", "error"]
    [entry] = await values(store, "default", "evidence", "p1")
    assert (entry["url"], entry["tier"]) == (vendor_page, "vendor")


async def test_redirected_fetch_records_both_requested_and_final_urls(
    store: BaseStore, clock: Clock
) -> None:
    import json

    from langchain_core.tools import tool

    requested = "https://cloud.google.com/run/short"
    final = "https://cloud.google.com/run/docs/final"

    @tool
    def fetch_official_page(url: str) -> str:
        """Fetch an official page."""
        return json.dumps({"url": final, "title": "Cloud Run", "text": f"fetched {url}"})

    mw = [policy({"fetch_official_page"}), EvidenceStampMiddleware(STRIP, official_tier, clock)]
    script = [tool_call("fetch_official_page", {"url": requested}, "c1"), DONE]
    await run_agent(store, [fetch_official_page], mw, script)
    entries = await values(store, "default", "evidence", "p1")
    assert {entry["url"] for entry in entries} == {requested, final}


async def test_turn_limit_uses_system_notice_and_allows_provider_final_turn(
    s: Settings, tools: list[BaseTool]
) -> None:
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_core.messages import SystemMessage

    from csa.hooks.policy import WRAP_UP_NOTICE

    seen_requests: list[ModelRequest] = []

    async def handler(request: ModelRequest) -> ModelResponse:
        seen_requests.append(request)
        return ModelResponse(result=[DONE])

    limit = ToolTurnLimitMiddleware(max_turns=1, max_total_turns=2)
    at_limit = ModelRequest(
        model=ScriptedChatModel(script=[]),
        messages=[HumanMessage("go"), fetch(0), write(0)],
        system_message=SystemMessage("sys"),
        tools=tools,
    )
    await limit.awrap_model_call(at_limit, handler)
    assert seen_requests[-1].tools == []
    assert seen_requests[-1].messages == at_limit.messages
    assert seen_requests[-1].system_message is not None
    assert WRAP_UP_NOTICE in str(seen_requests[-1].system_message.content)

    # Provider structured-output final step runs with tools=[] and must never be blocked.
    provider_final = ModelRequest(
        model=ScriptedChatModel(script=[]),
        messages=[HumanMessage("go"), fetch(0), fetch(1), write(0), write(1)],
        tools=[],
    )
    await limit.awrap_model_call(provider_final, handler)
    assert len(seen_requests) == 2

    from csa.hooks.stack import lead_min_workspace_turns

    lead_limit = next(
        m for m in middleware_for("gcp_lead", make_ctx(s)) if isinstance(m, ToolTurnLimitMiddleware)
    )
    assert lead_limit._max_total == lead_min_workspace_turns(s.resilience.lead_extra_tool_turns)


async def test_policy_blocks_general_purpose_subagent(s: Settings) -> None:
    from langchain_core.messages import ToolMessage

    policy = next(
        m for m in middleware_for("gcp_lead", make_ctx(s)) if isinstance(m, ToolPolicyMiddleware)
    )

    class Req:
        def __init__(self, args: dict[str, Any]) -> None:
            self.tool_call = {"name": "task", "args": args, "id": "t1"}

    async def ok(_: Any) -> ToolMessage:
        return ToolMessage(content="ok", tool_call_id="t1", name="task")

    blocked = await policy.awrap_tool_call(Req({"subagent_type": "general-purpose"}), ok)  # type: ignore[arg-type]
    assert isinstance(blocked, ToolMessage) and blocked.status == "error"
    allowed = await policy.awrap_tool_call(Req({"subagent_type": "edge"}), ok)  # type: ignore[arg-type]
    assert isinstance(allowed, ToolMessage) and allowed.content == "ok"


def test_a_role_gets_its_own_research_turn_cap(default_yaml: Any, full_env: dict[str, str]) -> None:
    from csa.config import load_settings

    s = load_settings(
        default_yaml,
        {**full_env, "CSA__RESILIENCE__ROLE_TOOL_TURNS__IDEATION": "5",
         "CSA__RESILIENCE__MAX_TOOL_TURNS": "12"},
    )  # fmt: skip

    def cap(role: str) -> int:
        stack = middleware_for(role, make_ctx(s, Source()))
        return next(m for m in stack if isinstance(m, ToolTurnLimitMiddleware))._max_turns

    assert (cap("ideation"), cap("ciso")) == (5, 12)


def test_shipped_research_turn_caps(default_yaml: Any, full_env: dict[str, str]) -> None:
    from csa.cloud.specialists import specialist_groups
    from csa.config import load_settings

    settings = load_settings(default_yaml, full_env)
    turns = settings.resilience.role_tool_turns
    assert (turns["framing"], turns["ideation"], turns["feasibility"]) == (3, 5, 6)
    groups = specialist_groups(settings.design.specialist_merges)
    assert {turns[g] for g in groups} == {3, 4}
    assert (turns["delivery"], turns["compute_infra"]) == (4, 4)
