from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai.chat_models import GoogleInvalidRequestError, GoogleRateLimitError
from pydantic import BaseModel

from csa.config import ConfigError, Settings, load_settings
from csa.runtime import attempts
from csa.runtime.attempts import AllModelsFailed, AttemptBudgetMiddleware, run_config
from tests.fakes import ScriptedChatModel, tool_call

CONFIG = {
    "configurable": {
        "thread_id": "t1",
        "org_id": "default",
        "project_id": "p1",
        "run_seq": 3,
        "role": "lead",
    }
}
FALLBACK_ID = "google_genai:fallback-x"


class Out(BaseModel):
    answer: str


@tool
def step() -> str:
    """One tool step."""
    return "ok"


@pytest.fixture
def with_fallback(default_yaml: Any, full_env: dict[str, str]) -> Settings:
    return load_settings(
        default_yaml, {**full_env, "CSA__MODELS__FALLBACKS__REASONING": f"[{FALLBACK_ID}]"}
    )


def make_agent(model: ScriptedChatModel, settings: Settings, extra: list[Any] | None = None) -> Any:
    return create_agent(
        model=model,
        tools=[step],
        response_format=ToolStrategy(Out, handle_errors=False),
        middleware=[AttemptBudgetMiddleware(settings), *(extra or [])],
    )


async def invoke(agent: Any) -> dict[str, Any]:
    return await agent.ainvoke({"messages": [HumanMessage("hi")]}, config=CONFIG)  # type: ignore[no-any-return]


FINAL = tool_call("Out", {"answer": "done"})


async def test_fallback_model_used_on_second_attempt(
    with_fallback: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = ScriptedChatModel(script=[TimeoutError("slow")])
    fallback = ScriptedChatModel(script=[FINAL])
    built: list[str] = []

    def fake_init(model_id: str, **kwargs: Any) -> ScriptedChatModel:
        built.append(model_id)
        assert kwargs["max_retries"] == 0 and kwargs["timeout"] == 300
        return fallback

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    result = await invoke(make_agent(primary, with_fallback))
    assert result["structured_response"] == Out(answer="done")
    assert (primary.requests, fallback.requests, built) == (1, 1, [FALLBACK_ID])


async def test_retries_primary_when_no_fallback_configured(s: Settings) -> None:
    primary = ScriptedChatModel(script=[TimeoutError(), FINAL])
    result = await invoke(make_agent(primary, s))
    assert result["structured_response"].answer == "done"
    assert primary.requests == 2


async def test_two_transient_failures_make_exactly_two_transport_calls(
    with_fallback: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = ScriptedChatModel(script=[TimeoutError("p")])
    fallback = ScriptedChatModel(script=[TimeoutError("f")])
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: fallback)
    with pytest.raises(AllModelsFailed) as e:
        await invoke(make_agent(primary, with_fallback))
    assert (primary.requests, fallback.requests) == (1, 1)
    assert e.value.role == "lead"
    assert "TimeoutError: p" in e.value.detail and "TimeoutError: f" in e.value.detail


async def test_non_transient_error_is_not_retried(s: Settings) -> None:
    primary = ScriptedChatModel(script=[ValueError("bad request")])
    with pytest.raises(ValueError, match="bad request"):
        await invoke(make_agent(primary, s))
    assert primary.requests == 1


class Status(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"http {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("code, retried", [(429, True), (503, True), (400, False), (404, False)])
async def test_http_status_classification(s: Settings, code: int, retried: bool) -> None:
    primary = ScriptedChatModel(script=[Status(code), FINAL])
    if retried:
        await invoke(make_agent(primary, s))
        assert primary.requests == 2
    else:
        with pytest.raises(Status):
            await invoke(make_agent(primary, s))
        assert primary.requests == 1


async def test_gemini_rate_limit_falls_back(
    with_fallback: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = ScriptedChatModel(script=[GoogleRateLimitError("Error calling model (429)")])
    fallback = ScriptedChatModel(script=[FINAL])
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: fallback)
    result = await invoke(make_agent(primary, with_fallback))
    assert result["structured_response"].answer == "done"
    assert (primary.requests, fallback.requests) == (1, 1)


def _wrapped(cause: BaseException) -> RuntimeError:
    try:
        raise RuntimeError("provider wrapper") from cause
    except RuntimeError as e:
        return e


@pytest.mark.parametrize(
    "error, transient",
    [
        (GoogleRateLimitError("429"), True),
        (GoogleInvalidRequestError("400"), False),
        (_wrapped(Status(429)), True),
        (_wrapped(Status(400)), False),
        (_wrapped(_wrapped(TimeoutError())), True),
    ],
)
def test_is_transient_honours_is_retryable_and_cause_chain(
    error: BaseException, transient: bool
) -> None:
    assert attempts.is_transient(error) is transient


async def test_each_model_request_in_a_tool_loop_has_its_own_budget(s: Settings) -> None:
    script: list[Any] = []
    for i in range(5):
        if i in (1, 3, 4):  # three separate requests each fail once, then succeed
            script.append(TimeoutError())
        script.append(tool_call("step", {}, f"s{i}"))
    script.append(FINAL)
    model = ScriptedChatModel(script=script)
    result = await invoke(make_agent(model, s))
    assert result["structured_response"].answer == "done"
    assert model.requests == 6 + 3


async def test_middleware_reads_run_identity_from_runnable_config(s: Settings) -> None:
    seen: list[dict[str, Any]] = []

    class Spy(AgentMiddleware):  # type: ignore[type-arg]
        async def awrap_model_call(  # type: ignore[override]
            self,
            request: ModelRequest[Any],
            handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
        ) -> ModelResponse[Any]:
            seen.append(run_config())
            return await handler(request)

    await invoke(make_agent(ScriptedChatModel(script=[FINAL]), s, [Spy()]))
    assert seen[0]["project_id"] == "p1" and seen[0]["run_seq"] == 3 and seen[0]["role"] == "lead"


def test_run_config_outside_a_run_is_empty() -> None:
    assert run_config() == {}


async def test_failure_names_the_role_given_to_the_middleware(s: Settings) -> None:
    primary = ScriptedChatModel(script=[TimeoutError("p"), TimeoutError("p")])
    agent = create_agent(
        model=primary,
        tools=[step],
        response_format=ToolStrategy(Out, handle_errors=False),
        middleware=[AttemptBudgetMiddleware(s, role="feasibility")],
    )
    with pytest.raises(AllModelsFailed) as e:
        await agent.ainvoke({"messages": [HumanMessage("hi")]})
    assert e.value.role == "feasibility"


def test_build_model_routes_deeprelay_to_openai_compatible_endpoint(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_init(model_id: str, **kwargs: Any) -> ScriptedChatModel:
        calls.append((model_id, kwargs))
        return ScriptedChatModel(script=[])

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    settings = load_settings(
        default_yaml,
        {**full_env, "DEEPRELAY_API_KEY": "deeprelay_live_test"},
    )
    attempts.build_model(settings, "deeprelay/deepseek-v4.1-flash")
    assert calls == [
        (
            "deeprelay/deepseek-v4.1-flash",
            {
                "timeout": 300.0,
                "max_retries": 0,
                "model_provider": "openai",
                "base_url": attempts.DEEPRELAY_BASE_URL,
                "api_key": "deeprelay_live_test",
            },
        )
    ]


def test_build_model_routes_opencode_to_go_with_a_session_header(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_init(model_id: str, **kwargs: Any) -> ScriptedChatModel:
        calls.append((model_id, kwargs))
        return ScriptedChatModel(script=[])

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    env = {**full_env, "OPENCODE_API_KEY": "oc_test", "OPENCODE_SESSION_ID": "csa-run-1"}
    attempts.build_model(load_settings(default_yaml, env), "opencode:deepseek-v4.1-flash")
    assert calls == [
        (
            "deepseek-v4.1-flash",
            {
                "timeout": 300.0,
                "max_retries": 0,
                "model_provider": "openai",
                "base_url": attempts.OPENCODE_BASE_URL,
                "api_key": "oc_test",
                "default_headers": {attempts.OPENCODE_SESSION_HEADER: "csa-run-1"},
            },
        )
    ]


@pytest.mark.parametrize(
    ("model_id", "key_var"),
    [("opencode:glm-5.3-flash", "OPENCODE_API_KEY"), ("deeprelay:x", "DEEPRELAY_API_KEY")],
)
def test_build_model_refuses_a_relay_without_its_own_key(
    default_yaml: Any,
    full_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    key_var: str,
) -> None:
    monkeypatch.setattr(attempts, "init_chat_model", lambda *a, **k: pytest.fail("built"))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    env = {k: v for k, v in full_env.items() if k != key_var}
    with pytest.raises(ConfigError, match=key_var):
        attempts.build_model(load_settings(default_yaml, env), model_id)


def test_build_model_gives_opencode_a_session_id_when_none_is_configured(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        attempts,
        "init_chat_model",
        lambda model_id, **kw: calls.append(kw) or ScriptedChatModel(script=[]),
    )
    settings = load_settings(default_yaml, {**full_env, "OPENCODE_API_KEY": "oc_test"})
    attempts.build_model(settings, "opencode:glm-5.3-flash")
    attempts.build_model(settings, "opencode:glm-5.3-flash")
    sessions = [c["default_headers"][attempts.OPENCODE_SESSION_HEADER] for c in calls]
    assert sessions[0] and sessions[0] == sessions[1]


async def test_multi_fallback_chain_tries_all_fallbacks_and_role_timeout(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__MODELS__FALLBACKS__REASONING": "[fb-1, fb-2]",
            "CSA__RESILIENCE__ROLE_TIMEOUTS__FEASIBILITY": "0.05",
        },
    )
    primary = ScriptedChatModel(script=[TimeoutError("p")])
    fb1 = ScriptedChatModel(script=[TimeoutError("f1")])
    fb2 = ScriptedChatModel(script=[FINAL])
    built: list[str] = []

    def fake_init(model_id: str, **_: Any) -> ScriptedChatModel:
        built.append(model_id)
        return fb1 if model_id == "fb-1" else fb2

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    agent = create_agent(
        model=primary,
        tools=[step],
        response_format=ToolStrategy(Out, handle_errors=False),
        middleware=[AttemptBudgetMiddleware(settings, role="feasibility")],
    )
    result = await agent.ainvoke({"messages": [HumanMessage("hi")]})
    assert result["structured_response"] == Out(answer="done")
    assert built == ["fb-1", "fb-2"]
    assert (primary.requests, fb1.requests, fb2.requests) == (1, 1, 1)


async def test_max_concurrent_model_calls_caps_parallel_requests(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    import asyncio

    settings = load_settings(
        default_yaml,
        {**full_env, "CSA__RESILIENCE__MAX_CONCURRENT_MODEL_CALLS": "2"},
    )
    mw = AttemptBudgetMiddleware(settings)
    active = 0
    peak = 0

    async def slow_handler(_: Any) -> Any:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return "ok"

    got = await asyncio.gather(*(mw.awrap_model_call(None, slow_handler) for _ in range(5)))  # type: ignore[arg-type]
    assert got == ["ok"] * 5 and peak == 2


async def test_max_model_retries_caps_fallbacks_and_zero_disables_retries(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__MODELS__FALLBACKS__REASONING": "[fb-1, fb-2]",
            "CSA__RESILIENCE__MAX_MODEL_RETRIES": "1",
        },
    )
    built: list[str] = []
    primary = ScriptedChatModel(script=[TimeoutError("p")])
    fb1 = ScriptedChatModel(script=[TimeoutError("f1")])
    monkeypatch.setattr(
        attempts,
        "init_chat_model",
        lambda model_id, **_: built.append(model_id) or fb1,
    )
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(primary, capped))
    assert built == ["fb-1"] and (primary.requests, fb1.requests) == (1, 1)

    no_retry = load_settings(
        default_yaml,
        {**full_env, "CSA__RESILIENCE__MAX_MODEL_RETRIES": "0"},
    )
    once = ScriptedChatModel(script=[TimeoutError("p"), FINAL])
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(once, no_retry))
    assert once.requests == 1


def test_role_timeout_propagates_to_build_model(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts: list[float] = []

    def fake_init(model_id: str, **kwargs: Any) -> ScriptedChatModel:
        timeouts.append(kwargs["timeout"])
        return ScriptedChatModel(script=[])

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__RESILIENCE__MODEL_TIMEOUT_S": "90",
            "CSA__RESILIENCE__ROLE_TIMEOUTS__FEASIBILITY": "400",
            "CSA__RESILIENCE__MAX_MODEL_TIMEOUT_S": "200",
        },
    )
    attempts.build_model(settings, "google_genai:x", role="feasibility")
    attempts.build_model(settings, "google_genai:y", role="framing")
    assert timeouts == [400.0, 200.0]  # the client allows the longest attempt


async def test_openai_connection_error_is_transient_and_retried(
    with_fallback: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx as _httpx
    from langchain_openai.chat_models.base import OpenAIConnectionError, OpenAITimeoutError

    req = _httpx.Request("POST", "https://api.example.com")
    err = OpenAIConnectionError(message="Connection error.", request=req)
    assert attempts.is_transient(err) is True
    assert attempts.is_transient(OpenAITimeoutError(request=req)) is True
    primary = ScriptedChatModel(script=[err])
    fallback = ScriptedChatModel(script=[FINAL])
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: fallback)
    result = await invoke(make_agent(primary, with_fallback))
    assert result["structured_response"] == Out(answer="done")
    assert (primary.requests, fallback.requests) == (1, 1)


class Throttled(Exception):
    def __init__(self, status_code: int = 429, retry_after: str | None = None) -> None:
        super().__init__(f"http {status_code} overloaded")
        self.status_code = status_code
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = type("Resp", (), {"status_code": status_code, "headers": headers})()


def throttle_settings(
    default_yaml: Any, full_env: dict[str, str], retries: int, backoff: str = "0"
) -> Settings:
    return load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__RESILIENCE__RATE_LIMIT_RETRIES": str(retries),
            "CSA__RESILIENCE__RETRY_BACKOFF_S": backoff,
            "CSA__RESILIENCE__MAX_ATTEMPTS_PER_REQUEST": "10",
        },
    )


@pytest.mark.parametrize("code", [429, 503])
async def test_an_overloaded_provider_is_retried_beyond_the_normal_budget(
    default_yaml: Any, full_env: dict[str, str], code: int
) -> None:
    settings = throttle_settings(default_yaml, full_env, retries=3)
    primary = ScriptedChatModel(script=[Throttled(code)] * 3 + [FINAL])
    result = await invoke(make_agent(primary, settings))
    assert result["structured_response"].answer == "done"
    assert primary.requests == 4


async def test_overload_retries_are_bounded(default_yaml: Any, full_env: dict[str, str]) -> None:
    settings = throttle_settings(default_yaml, full_env, retries=2)
    primary = ScriptedChatModel(script=[Throttled()] * 10)
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(primary, settings))
    assert primary.requests == 4  # 2 normal attempts + 2 overload retries


class QuotaSpent(Throttled):
    def __str__(self) -> str:
        return "Error code: 429 - OpenCode Go usage limit reached (5-hour, resets in 1h 1m)"


@pytest.mark.parametrize("fail_fast, requests", [("true", 1), ("false", 4)])
async def test_a_spent_quota_ends_the_request_at_once_when_configured(
    default_yaml: Any, full_env: dict[str, str], fail_fast: str, requests: int
) -> None:
    env = {**full_env, "CSA__RESILIENCE__FAIL_FAST_ON_QUOTA": fail_fast}
    settings = throttle_settings(default_yaml, env, retries=2)
    primary = ScriptedChatModel(script=[QuotaSpent()] * 10)
    with pytest.raises(AllModelsFailed, match="usage limit"):
        await invoke(make_agent(primary, settings))
    assert primary.requests == requests


async def test_overload_retry_honours_retry_after_and_backs_off_exponentially(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[float] = []

    async def no_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(attempts.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(attempts.random, "random", lambda: 0.0)
    settings = throttle_settings(default_yaml, full_env, retries=3, backoff="2")
    script = [Throttled(retry_after="7"), Throttled(), Throttled(retry_after="999"), FINAL]
    primary = ScriptedChatModel(script=script)
    await invoke(make_agent(primary, settings))
    assert delays == [7.0, 4.0, attempts.MAX_RETRY_BACKOFF_S]


async def test_each_model_call_logs_its_latency(
    s: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    primary = ScriptedChatModel(script=[TimeoutError("slow"), FINAL])
    await invoke(make_agent(primary, s))
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    calls = [x for x in lines if x["event"] == "model_call"]
    assert [c["role"] for c in calls] == ["lead", "lead"]
    assert calls[0]["error"].startswith("TimeoutError") and calls[1]["error"] is None
    assert all(c["thread_id"] == "t1" and c["latency_ms"] >= 0 for c in calls)


async def test_retry_after_on_a_wrapped_cause_is_honoured(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[float] = []

    async def no_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(attempts.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(attempts.random, "random", lambda: 0.0)
    wrapped = RuntimeError("provider wrapper")
    wrapped.__cause__ = Throttled(retry_after="30")
    settings = throttle_settings(default_yaml, full_env, retries=1, backoff="2")
    await invoke(make_agent(ScriptedChatModel(script=[wrapped, FINAL]), settings))
    assert delays == [30.0]


def test_retry_after_ignores_unparsable_values_and_keeps_walking_the_chain() -> None:
    outer = Throttled(retry_after="Wed, 21 Oct 2026 07:28:00 GMT")
    outer.__cause__ = Throttled(retry_after="12")
    assert attempts.retry_after_s(outer) == 12.0
    assert attempts.retry_after_s(Throttled(retry_after="nan")) is None


async def test_disabling_model_retries_also_disables_overload_retries(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__RESILIENCE__MAX_MODEL_RETRIES": "0",
            "CSA__RESILIENCE__RATE_LIMIT_RETRIES": "4",
        },
    )
    primary = ScriptedChatModel(script=[Throttled()] * 5)
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(primary, settings))
    assert primary.requests == 1


async def test_a_fallback_model_starts_its_backoff_afresh(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[float] = []

    async def no_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(attempts.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(attempts.random, "random", lambda: 0.0)
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__MODELS__FALLBACKS__REASONING": f"[{FALLBACK_ID}]",
            "CSA__RESILIENCE__RATE_LIMIT_RETRIES": "2",
            "CSA__RESILIENCE__RETRY_BACKOFF_S": "2",
            "CSA__RESILIENCE__MAX_ATTEMPTS_PER_REQUEST": "10",
        },
    )
    fallback = ScriptedChatModel(script=[FINAL])
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: fallback)
    await invoke(make_agent(ScriptedChatModel(script=[Throttled()] * 3), settings))
    assert delays == [2.0, 4.0, 2.0] and fallback.requests == 1


def attempt_settings(default_yaml: Any, full_env: dict[str, str], **values: str) -> Settings:
    env = {f"CSA__RESILIENCE__{k.upper()}": v for k, v in values.items()}
    return load_settings(default_yaml, {**full_env, **env})


async def test_a_timed_out_attempt_is_retried_with_a_longer_timeout(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    import asyncio

    settings = attempt_settings(
        default_yaml, full_env, model_timeout_s="0.05", timeout_escalation="4",
        max_model_timeout_s="1",
    )  # fmt: skip
    mw = AttemptBudgetMiddleware(settings)
    started: list[float] = []

    async def slow_handler(_: Any) -> Any:
        started.append(asyncio.get_running_loop().time())
        await asyncio.sleep(0.1)  # longer than the first limit, inside the escalated one
        return "ok"

    assert await mw.awrap_model_call(None, slow_handler) == "ok"  # type: ignore[arg-type]
    assert len(started) == 2


async def test_escalated_timeouts_stop_at_the_ceiling(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    settings = attempt_settings(
        default_yaml, full_env, model_timeout_s="10", timeout_escalation="4",
        max_model_timeout_s="25",
    )  # fmt: skip
    mw = AttemptBudgetMiddleware(settings)
    assert [mw._attempt_timeout(10.0, n) for n in range(3)] == [10.0, 25.0, 25.0]


async def test_a_role_timeout_above_the_ceiling_is_kept(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    settings = attempt_settings(default_yaml, full_env, max_model_timeout_s="25")
    mw = AttemptBudgetMiddleware(settings)
    assert mw._attempt_timeout(60.0, 0) == 60.0 and mw._attempt_timeout(60.0, 2) == 60.0


async def test_every_model_request_makes_at_most_max_attempts(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    settings = attempt_settings(
        default_yaml, full_env, rate_limit_retries="4", max_attempts_per_request="3"
    )
    primary = ScriptedChatModel(script=[Throttled()] * 10)
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(primary, settings))
    assert primary.requests == 3


async def test_max_attempts_also_caps_a_fallback_chain(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__RESILIENCE__MAX_ATTEMPTS_PER_REQUEST": "2",
            "CSA__MODELS__FALLBACKS__REASONING": "[fb-1, fb-2]",
        },
    )
    built: list[str] = []

    def fake_init(model_id: str, **_: Any) -> ScriptedChatModel:
        built.append(model_id)
        return ScriptedChatModel(script=[TimeoutError(model_id)])

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    with pytest.raises(AllModelsFailed):
        await invoke(make_agent(ScriptedChatModel(script=[TimeoutError("p")]), settings))
    assert built == ["fb-1"]


def test_shipped_config_allows_three_attempts_per_request(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    assert load_settings(default_yaml, full_env).resilience.max_attempts_per_request == 3


async def test_overload_retries_leave_an_attempt_for_the_fallback(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__MODELS__FALLBACKS__REASONING": f"[{FALLBACK_ID}]",
            "CSA__RESILIENCE__RATE_LIMIT_RETRIES": "4",
            "CSA__RESILIENCE__MAX_ATTEMPTS_PER_REQUEST": "3",
        },
    )
    fallback = ScriptedChatModel(script=[FINAL])
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_a, **_k: fallback)
    primary = ScriptedChatModel(script=[Throttled()] * 5)
    result = await invoke(make_agent(primary, settings))
    assert result["structured_response"].answer == "done"
    assert (primary.requests, fallback.requests) == (2, 1)


def test_an_explicit_client_timeout_overrides_the_ceiling(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    monkeypatch.setattr(
        attempts, "init_chat_model", lambda _m, **kw: seen.append(kw["timeout"]) or None
    )
    attempts.build_model(load_settings(default_yaml, full_env), "google_genai:x", timeout_s=30)
    assert seen == [30]


def test_a_relay_model_gets_its_tiers_reasoning_effort(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(attempts, "init_chat_model", lambda _m, **kw: seen.append(kw))
    env = {**full_env, "OPENCODE_API_KEY": "oc_test",
           "CSA__MODELS__REASONING_EFFORT__FAST": "none"}  # fmt: skip
    settings = load_settings(default_yaml, env)
    attempts.build_model(settings, "opencode:m", tier="fast")
    attempts.build_model(settings, "opencode:m")
    attempts.build_model(settings, "google_genai:g", tier="fast")
    assert seen[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in seen[1] and "reasoning_effort" not in seen[2]


def test_shipped_modes_pick_fast_models_for_smart_and_strong_ones_for_deep(
    default_yaml: Any,
) -> None:
    off = {"CSA__MODELS__CLAUDE_CODE": "false"}  # the mode files' own models, not Claude Code
    smart = load_settings(default_yaml, off).models
    deep = load_settings(default_yaml, {**off, "CSA_RUN_MODE": "deep"}).models
    assert smart.reasoning == "opencode:gpt-6-luna"
    assert smart.fast == "opencode:claude-haiku-5-5"
    assert smart.reasoning_effort == {"reasoning": "low", "fast": "none"}
    assert deep.reasoning == "opencode:gpt-6-luna" and deep.reasoning_effort == {}


async def test_each_model_call_logs_its_tokens_and_queue_wait(
    s: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from langchain_core.messages import AIMessage

    usage = {"input_tokens": 900, "output_tokens": 120, "total_tokens": 1020,
             "input_token_details": {"cache_read": 700},
             "output_token_details": {"reasoning": 80}}  # fmt: skip

    async def handler(_: Any) -> ModelResponse[Any]:
        return ModelResponse(result=[AIMessage(content="ok", usage_metadata=usage)])

    await AttemptBudgetMiddleware(s).awrap_model_call(None, handler)  # type: ignore[arg-type]
    [line] = [json.loads(x) for x in capsys.readouterr().out.splitlines() if "model_call" in x]
    assert (line["input_tokens"], line["output_tokens"], line["reasoning_tokens"]) == (900, 120, 80)
    assert line["cache_read_tokens"] == 700
    assert line["wait_ms"] >= 0


async def test_model_calls_carry_no_participant_names(s: Settings) -> None:
    """Anthropic models behind the relay reject a message that has a `name`."""
    sent: list[Any] = []

    class Capture(AgentMiddleware):
        async def awrap_model_call(
            self,
            request: ModelRequest[Any],
            handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
        ) -> ModelResponse[Any]:
            sent.extend(request.messages)
            return await handler(request)

    named = HumanMessage("hi", name="gcp_lead")
    agent = make_agent(ScriptedChatModel(script=[FINAL]), s, extra=[Capture()])
    await agent.ainvoke({"messages": [named]}, config=CONFIG)
    assert sent and all(m.name is None for m in sent)
    assert named.name == "gcp_lead"


def test_per_minute_quota_throttling_is_not_a_spent_quota() -> None:
    per_minute = Throttled()
    per_minute.args = ("429 Quota exceeded for requests per minute; retry after 1s",)
    assert attempts.is_quota_spent(QuotaSpent()) is True
    assert attempts.is_quota_spent(per_minute) is False


async def test_a_spent_quota_is_never_turned_into_a_redelegation() -> None:
    from csa.cloud.specialists import SpecialistFailureMiddleware
    from tests.cloud.test_specialists import _task_request

    async def failing(_: Any) -> Any:
        raise attempts.QuotaSpent("resilience", "usage limit reached")

    with pytest.raises(attempts.QuotaSpent):
        await SpecialistFailureMiddleware().awrap_tool_call(_task_request(), failing)
