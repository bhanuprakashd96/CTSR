import json
import sys
from pathlib import Path

import pytest
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from csa.config import Settings
from csa.runtime.attempts import build_model
from csa.runtime.claude_code import ClaudeCodeChatModel, ClaudeCodeError

FAKE = """#!{python}
import json, sys
args, prompt = sys.argv[1:], sys.stdin.read()
with open({log!r}, "a") as f:
    system = (open(args[args.index("--system-prompt-file") + 1]).read()
              if "--system-prompt-file" in args else None)
    f.write(json.dumps({{"args": args, "prompt": prompt, "system": system}}) + "\\n")
schema = json.loads(args[args.index("--json-schema") + 1]) if "--json-schema" in args else None
if "BREAK" in prompt:
    out = {{"is_error": True, "result": "quota reached"}}
elif schema and "tool_calls" in schema.get("properties", {{}}):
    call = (["Answer", {{"total": 3}}] if "Result of tool call" in prompt
            else ["add", {{"a": 1, "b": 2}}])
    out = {{"result": "", "structured_output": {{"tool_calls": [
        {{"name": call[0], "args": call[1]}}]}}}}
elif schema:
    out = {{"result": "", "structured_output": {{"total": 7}}}}
else:
    out = {{"result": "hi"}}
print(json.dumps({{"is_error": False, "usage": {{"input_tokens": 5, "output_tokens": 2}}, **out}}))
"""


class Answer(BaseModel):
    total: int


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@pytest.fixture
def cli(tmp_path: Path) -> tuple[str, Path]:
    log = tmp_path / "calls.jsonl"
    script = tmp_path / "claude"
    script.write_text(FAKE.format(python=sys.executable, log=str(log)))
    script.chmod(0o755)
    return str(script), log


def calls(log: Path) -> list[dict]:  # type: ignore[type-arg]
    return [json.loads(line) for line in log.read_text().splitlines()]


async def test_agent_loop_calls_a_tool_then_answers_in_the_schema(cli: tuple[str, Path]) -> None:
    path, log = cli
    agent = create_agent(
        model=ClaudeCodeChatModel(cli=path),
        tools=[add],
        system_prompt="You add.",
        response_format=ToolStrategy(Answer),
    )
    result = await agent.ainvoke({"messages": [HumanMessage("1+2?")]})
    assert result["structured_response"] == Answer(total=3)
    first, second = calls(log)
    args = first["args"]
    assert args[args.index("--model") + 1] == "claude-sonnet-5-5"
    assert first["system"] == "You add."
    assert args[args.index("--tools") + 1] == "" and "--strict-mcp-config" in args
    assert first["prompt"] == "1+2?"
    assert "Result of tool call" in second["prompt"] and "3" in second["prompt"]
    schema = json.loads(args[args.index("--json-schema") + 1])
    assert schema["properties"]["tool_calls"]["minItems"] == 1


async def test_provider_strategy_passes_the_schema_and_plain_calls_return_text(
    cli: tuple[str, Path],
) -> None:
    path, log = cli
    agent = create_agent(model=ClaudeCodeChatModel(cli=path),
                         response_format=ProviderStrategy(Answer))  # fmt: skip
    result = await agent.ainvoke({"messages": [HumanMessage("seven")]})
    assert result["structured_response"] == Answer(total=7)
    args = calls(log)[0]["args"]
    assert json.loads(args[args.index("--json-schema") + 1])["required"] == ["total"]
    reply = await ClaudeCodeChatModel(cli=path).ainvoke("hello")
    assert reply.content == "hi" and reply.usage_metadata["total_tokens"] == 7  # type: ignore[index]


async def test_an_error_answer_or_missing_cli_raises(cli: tuple[str, Path]) -> None:
    path, _ = cli
    with pytest.raises(ClaudeCodeError, match="quota reached"):
        await ClaudeCodeChatModel(cli=path).ainvoke("BREAK")
    with pytest.raises(Exception, match="not on PATH"):
        await ClaudeCodeChatModel(cli="no-such-claude-cli").ainvoke("hi")


def test_build_model_routes_the_prefix_with_sonnet_as_default(s: Settings) -> None:
    default = build_model(s, "claude-code")
    assert build_model(s, "claude-code:").model == "claude-sonnet-5-5"  # type: ignore[attr-defined]
    named = build_model(s, "claude-code:claude-opus-5-5")
    assert isinstance(default, ClaudeCodeChatModel) and default.model == "claude-sonnet-5-5"
    assert isinstance(named, ClaudeCodeChatModel) and named.model == "claude-opus-5-5"
