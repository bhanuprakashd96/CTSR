"""A chat model served by the local Claude Code CLI (`claude -p`), so runs use the signed-in
Claude Code account instead of an API key. Each model turn is one stateless `claude -p` call
with Claude Code's own tools, settings, hooks, MCP servers and skills switched off; bound tools
and structured output travel as a JSON schema the CLI enforces, so the agent loop, its
middleware and the call budget work unchanged."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from csa.config import ConfigError

PREFIX = "claude-code:"
DEFAULT_MODEL = "claude-sonnet-5-5"
CLI = "claude"
FORCED = ("any", "required")
# isolation: no built-in tools, no user/project settings (hence no hooks or plugins), no MCP
ISOLATION = ("--tools", "", "--setting-sources", "", "--strict-mcp-config",
             "--disable-slash-commands", "--no-session-persistence")  # fmt: skip
USAGE_IN = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


class ClaudeCodeError(RuntimeError):
    """The CLI failed or answered with an error."""


def is_claude_code(model_id: str) -> bool:
    """`claude-code`, `claude-code:` or `claude-code:<model>`."""
    return model_id == PREFIX[:-1] or model_id.startswith(PREFIX)


def model_name(model_id: str) -> str:
    """The model after the prefix; the prefix alone means the default model."""
    return model_id.removeprefix(PREFIX[:-1]).removeprefix(":") or DEFAULT_MODEL


def _tool_spec(tool: Any) -> dict[str, Any]:
    fn = convert_to_openai_tool(tool)["function"]
    return {"name": fn["name"], "description": fn.get("description", ""),
            "parameters": fn.get("parameters") or {"type": "object"}}  # fmt: skip


def _calls_schema(tools: Sequence[dict[str, Any]], forced: bool) -> dict[str, Any]:
    """An answer that is text, tool calls, or both; `forced` requires at least one call."""
    call = {
        "anyOf": [
            {"type": "object", "properties": {"name": {"const": t["name"]},
             "args": t["parameters"]}, "required": ["name", "args"]}
            for t in tools
        ]
    }  # fmt: skip
    calls: dict[str, Any] = {"type": "array", "items": call, **({"minItems": 1} if forced else {})}
    return {
        "type": "object",
        "properties": {"content": {"type": "string"}, "tool_calls": calls},
        "required": ["tool_calls"],
    }


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)


def _transcript(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """The system prompt, and the rest of the conversation as one prompt."""
    system = "\n\n".join(_text(m) for m in messages if isinstance(m, SystemMessage))
    turns = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(turns) == 1 and turns[0].type == "human":
        return system, _text(turns[0])
    parts = []
    for m in turns:
        if isinstance(m, ToolMessage):
            parts.append(f"## Result of tool call {m.tool_call_id}\n{_text(m)}")
        elif isinstance(m, AIMessage):
            calls = [{"name": c["name"], "args": c["args"], "id": c["id"]} for c in m.tool_calls]
            body = _text(m) + (f"\nTool calls: {json.dumps(calls)}" if calls else "")
            parts.append(f"## You (earlier turn)\n{body}")
        else:
            parts.append(f"## User\n{_text(m)}")
    return system, "\n\n".join(parts)


class ClaudeCodeChatModel(BaseChatModel):
    model: str = DEFAULT_MODEL
    timeout: float = 600.0
    cli: str = CLI
    tools: list[dict[str, Any]] = []
    tool_choice: str | None = None
    answer_schema: dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
        **_: Any,
    ) -> ClaudeCodeChatModel:
        schema = (response_format or {}).get("json_schema", {}).get("schema")
        return self.model_copy(
            update={
                "tools": [_tool_spec(t) for t in tools],
                "tool_choice": tool_choice,
                "answer_schema": schema,
            }  # fmt: skip
        )

    def _schema(self) -> dict[str, Any] | None:
        if self.answer_schema is not None:
            return self.answer_schema
        if self.tools:
            return _calls_schema(self.tools, self.tool_choice in FORCED)
        return None

    def _command(self, system: str, cwd: str) -> list[str]:
        cli = shutil.which(self.cli)
        if cli is None:
            raise ConfigError(f"the Claude Code CLI ({self.cli!r}) is not on PATH")
        cmd = [cli, "-p", "--output-format", "json", "--model", self.model, *ISOLATION]
        if system:  # a file: a long prompt would pass the OS limit on one argument
            path = Path(cwd, "system.md")
            path.write_text(system)
            cmd += ["--system-prompt-file", str(path)]
        if schema := self._schema():
            cmd += ["--json-schema", json.dumps(schema, separators=(",", ":"))]
        return cmd

    def _result(self, raw: bytes, err: bytes, code: int | None) -> ChatResult:
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if not isinstance(data, dict) or code or data.get("is_error"):
            detail = data.get("result") if isinstance(data, dict) else err.decode()[-500:]
            raise ClaudeCodeError(f"claude -p failed (exit {code}): {detail}")
        message = self._message(data)
        usage = data.get("usage") or {}
        tokens_in = sum(int(usage.get(k) or 0) for k in USAGE_IN)
        tokens_out = int(usage.get("output_tokens") or 0)
        message.usage_metadata = {
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        }
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _message(self, data: dict[str, Any]) -> AIMessage:
        out = data.get("structured_output")
        if self.answer_schema is not None:
            return AIMessage(content=json.dumps(out) if out is not None else str(data["result"]))
        if not self.tools:
            return AIMessage(content=str(data.get("result") or ""))
        if not isinstance(out, dict):
            raise ClaudeCodeError("claude -p returned no structured answer")
        calls = [
            {"name": c["name"], "args": c.get("args") or {}, "id": f"call_{uuid.uuid4().hex[:12]}"}
            for c in out.get("tool_calls") or []
        ]
        return AIMessage(content=str(out.get("content") or ""), tool_calls=calls)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = _transcript(messages)
        with tempfile.TemporaryDirectory() as cwd:  # so no project CLAUDE.md is read
            done = subprocess.run(
                self._command(system, cwd), input=prompt.encode(), capture_output=True,
                cwd=cwd, timeout=self.timeout, check=False,
            )  # fmt: skip
        return self._result(done.stdout, done.stderr, done.returncode)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = _transcript(messages)
        with tempfile.TemporaryDirectory() as cwd:
            proc = await asyncio.create_subprocess_exec(
                *self._command(system, cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), self.timeout)
            except BaseException:  # a timeout or cancellation must not leave the CLI running
                proc.kill()
                await proc.wait()
                raise
        return self._result(out, err, proc.returncode)
