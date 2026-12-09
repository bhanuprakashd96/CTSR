from typing import Any

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import BaseModel

from csa.config import Settings
from csa.runtime import attempts
from csa.runtime.runner import FINAL_ANSWER_PROMPT, LangChainAgentRunner, MalformedModelOutput
from tests.fakes import FakeAgentRunner, FakeDesignAgent, ScriptedChatModel, tool_call


class Out(BaseModel):
    answer: str


@tool
def lookup() -> str:
    """Look something up."""
    return "found"


GOOD = tool_call("Out", {"answer": "done"})
BAD = tool_call("Out", {"wrong": 1})


def runner_with(
    s: Settings, monkeypatch: pytest.MonkeyPatch, model: ScriptedChatModel, factory: Any = None
) -> LangChainAgentRunner:
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: model)
    return LangChainAgentRunner(s, factory or (lambda role: []))


async def test_returns_the_parsed_schema_instance(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[tool_call("lookup", {}), GOOD])
    runner = runner_with(s, monkeypatch, model)
    out = await runner.run("lead", system="sys", user="q", schema=Out, tools=[lookup])
    assert out == Out(answer="done")
    assert model.requests == 2


async def test_validation_error_is_revised_once_then_succeeds(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[BAD, GOOD])
    out = await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert out.answer == "done" and model.requests == 2


async def test_failure_after_every_revision_raises_malformed_output(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[BAD, BAD, BAD, GOOD])
    with pytest.raises(MalformedModelOutput) as e:
        await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert e.value.role == "lead" and model.requests == 3 == 1 + s.resilience.max_schema_revisions


async def test_the_revision_shows_the_model_its_rejected_answer(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[BAD, GOOD])
    await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert '"wrong": 1' in model.last_prompt and "answer" in model.last_prompt
    assert "keep everything else" in model.last_prompt


async def test_duplicate_answers_that_cannot_be_merged_ask_for_exactly_one(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    twice = AIMessage(content="", tool_calls=[
        {"name": "Out", "args": {"wrong": 1}, "id": "a"},
        {"name": "Out", "args": {"wrong": 2}, "id": "b"},
    ])  # fmt: skip
    model = ScriptedChatModel(script=[twice, GOOD])
    out = await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert out == Out(answer="done") and "exactly once" in model.last_prompt


def invalid_call(name: str, args: str) -> AIMessage:
    bad = {"type": "invalid_tool_call", "name": name, "args": args, "id": "c1", "error": None}
    return AIMessage(content="", invalid_tool_calls=[bad])


async def test_structured_call_with_trailing_junk_is_salvaged_without_a_retry(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[invalid_call("Out", '{"answer": "done"}}')])
    out = await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert out == Out(answer="done") and model.requests == 1


async def test_unsalvageable_invalid_call_is_revised(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[invalid_call("Out", '{"answer": '), GOOD])
    out = await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert out.answer == "done" and model.requests == 2


def provider_mode(s: Settings) -> Settings:
    return s.model_copy(
        update={"models": s.models.model_copy(update={"structured_output": "provider"})}
    )


async def test_provider_mode_gathers_with_tools_then_answers_without_them(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[Any]] = []

    class Recording(ScriptedChatModel):
        def _generate(self, messages: list[Any], *a: Any, **k: Any) -> Any:
            seen.append(messages)
            return super()._generate(messages, *a, **k)

    model = Recording(
        script=[tool_call("lookup", {}), AIMessage("notes"), AIMessage('{"answer": "done"}')]
    )
    out = await runner_with(provider_mode(s), monkeypatch, model).run(
        "lead", system="s", user="q", schema=Out, tools=[lookup]
    )
    assert out == Out(answer="done") and model.requests == 3
    final_turn = seen[-1][-1].content
    assert final_turn == FINAL_ANSWER_PROMPT and "notes" in [m.content for m in seen[-1]]


async def test_provider_mode_without_tools_answers_in_one_request(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[AIMessage('{"answer": "done"}')])
    out = await runner_with(provider_mode(s), monkeypatch, model).run(
        "lead", system="s", user="q", schema=Out
    )
    assert out == Out(answer="done") and model.requests == 1


@tool
def broken_lookup() -> str:
    """Look something up, badly."""
    raise KeyError("missing-key")


async def test_unrelated_key_error_from_a_tool_propagates_without_a_retry(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[tool_call("broken_lookup", {}), GOOD, GOOD])
    runner = runner_with(s, monkeypatch, model)
    with pytest.raises(KeyError, match="missing-key"):
        await runner.run("lead", system="s", user="q", schema=Out, tools=[broken_lookup])
    assert model.requests == 1


async def test_prior_messages_precede_the_user_turn(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    class Spy(ScriptedChatModel):
        def _generate(self, messages: Any, *a: Any, **k: Any) -> Any:
            seen.append([str(m.content) for m in messages])
            return super()._generate(messages, *a, **k)

    model = Spy(script=[GOOD])
    await runner_with(s, monkeypatch, model).run(
        "lead", system="SYS", user="now", schema=Out, messages=[HumanMessage("before")]
    )
    assert seen[0] == ["SYS", "before", "now"]


async def test_middleware_factory_is_resolved_per_run_and_sees_the_role(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles: list[str] = []

    def factory(role: str) -> list[AgentMiddleware]:  # type: ignore[type-arg]
        roles.append(role)
        return []

    model = ScriptedChatModel(script=[GOOD, GOOD])
    runner = runner_with(s, monkeypatch, model, factory)
    await runner.run("a", system="s", user="q", schema=Out)
    await runner.run("b", system="s", user="q", schema=Out)
    assert roles == ["a", "b"]


async def test_run_inherits_the_callers_runnable_config(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[TimeoutError("a"), TimeoutError("b")])
    runner = runner_with(s, monkeypatch, model)

    async def call(_: Any) -> Out:
        return await runner.run("lead", system="s", user="q", schema=Out)

    with pytest.raises(attempts.AllModelsFailed) as e:
        await RunnableLambda(call).ainvoke(
            None, config={"configurable": {"role": "from-config", "run_seq": 1}}
        )
    assert e.value.role == "from-config"


async def test_fake_runner_returns_scripted_outputs_and_records_tool_names() -> None:
    boom = RuntimeError("boom")
    fake = FakeAgentRunner({"lead": [Out(answer="1"), boom]})
    assert (await fake.run("lead", system="S", user="U", schema=Out, tools=[lookup])).answer == "1"
    with pytest.raises(RuntimeError):
        await fake.run("lead", system="S2", user="U2", schema=Out)
    assert fake.calls[0] == ("lead", "S", "U", Out, ["lookup"])
    assert fake.calls[1][4] == []
    with pytest.raises(AssertionError, match="no scripted output"):
        await fake.run("lead", system="", user="", schema=Out)


async def test_fake_design_agent_returns_its_files() -> None:
    agent = FakeDesignAgent({"/a.md": "x"})
    got = await agent.ainvoke({"messages": []})
    assert got["files"] == {"/a.md": "x"} and len(agent.inputs) == 1


async def test_plain_json_content_is_salvaged_without_retry(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[AIMessage('```json\n{"answer": "done"}\n```')])
    out = await runner_with(s, monkeypatch, model).run("lead", system="s", user="q", schema=Out)
    assert out == Out(answer="done") and model.requests == 1


async def test_missing_structured_call_retries_without_research_tools(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedChatModel(script=[AIMessage("I should check docs."), GOOD])
    out = await runner_with(s, monkeypatch, model).run(
        "lead", system="s", user="q", schema=Out, tools=[lookup]
    )
    assert out == Out(answer="done") and model.requests == 2


async def test_max_schema_revisions_zero_skips_revision_call(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from csa.config import load_settings

    settings = load_settings(
        default_yaml, {**full_env, "CSA__RESILIENCE__MAX_SCHEMA_REVISIONS": "0"}
    )
    model = ScriptedChatModel(script=[BAD, GOOD])
    with pytest.raises(MalformedModelOutput):
        await runner_with(settings, monkeypatch, model).run(
            "lead", system="s", user="q", schema=Out
        )
    assert model.requests == 1


async def test_schema_revision_uses_fallback_and_strips_input_value(
    default_yaml: Any, full_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from csa.config import load_settings
    from csa.runtime.runner import _clean_schema_error

    cleaned = _clean_schema_error(
        ValueError("missing scope [type=missing, input_value={'brief': {}}, input_type=dict]")
    )
    assert "input_value=" not in cleaned and "input_type=dict" in cleaned

    settings = load_settings(
        default_yaml,
        {**full_env, "CSA__MODELS__FALLBACKS__REASONING": "[fallback-schema-m]"},
    )
    primary = ScriptedChatModel(script=[BAD])
    fallback = ScriptedChatModel(script=[GOOD])
    seen: list[str] = []

    def fake_init(model_id: str, **_: Any) -> ScriptedChatModel:
        seen.append(model_id)
        return fallback if model_id == "fallback-schema-m" else primary

    monkeypatch.setattr(attempts, "init_chat_model", fake_init)
    out = await LangChainAgentRunner(settings, lambda _r: []).run(
        "lead", system="s", user="q", schema=Out
    )
    assert out == Out(answer="done")
    assert seen == ["google_genai:reasoning-x", "fallback-schema-m"]

    two = load_settings(
        default_yaml,
        {**full_env, "CSA__MODELS__FALLBACKS__REASONING": "[fb-1, fb-2]"},
    )
    calls: list[str] = []
    p2 = ScriptedChatModel(script=[BAD])
    f1 = ScriptedChatModel(script=[TimeoutError("slow")])
    f2 = ScriptedChatModel(script=[GOOD])

    def fake_two(model_id: str, **_: Any) -> ScriptedChatModel:
        calls.append(model_id)
        return {"fb-1": f1, "fb-2": f2}.get(model_id, p2)

    monkeypatch.setattr(attempts, "init_chat_model", fake_two)
    out2 = await LangChainAgentRunner(two, lambda _r: []).run(
        "lead", system="s", user="q", schema=Out
    )
    assert out2 == Out(answer="done")
    assert calls == ["google_genai:reasoning-x", "fb-1", "fb-2"]
    assert f1.requests == 1 and f2.requests == 1


async def test_multiple_structured_calls_are_merged_without_retry(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MultiOut(BaseModel):
        items: list[str] = []
        notes: list[str] = []

    msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "MultiOut",
                "args": {"items": ["a"], "notes": []},
                "id": "c1",
                "type": "tool_call",
            },
            {
                "name": "MultiOut",
                "args": {"items": ["b"], "notes": ["n1"]},
                "id": "c2",
                "type": "tool_call",
            },
        ],
    )
    model = ScriptedChatModel(script=[msg])
    out = await runner_with(s, monkeypatch, model).run(
        "lead", system="s", user="q", schema=MultiOut
    )
    assert out == MultiOut(items=["a", "b"], notes=["n1"]) and model.requests == 1


async def test_prompt_caching_is_the_innermost_middleware(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

    from csa.runtime import runner as runner_module

    stacks: list[list[Any]] = []
    real = runner_module.create_agent

    def spy(**kwargs: Any) -> Any:
        stacks.append(kwargs["middleware"])
        return real(**kwargs)

    monkeypatch.setattr(runner_module, "create_agent", spy)
    runner = runner_with(s, monkeypatch, ScriptedChatModel(script=[GOOD]))
    await runner.run("a", system="s", user="q", schema=Out)
    assert isinstance(stacks[0][-1], AnthropicPromptCachingMiddleware)
