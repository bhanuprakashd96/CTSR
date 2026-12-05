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

from csa.config import Settings, load_settings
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
        assert kwargs["max_retries"] == 0 and kwargs["timeout"] == 120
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
