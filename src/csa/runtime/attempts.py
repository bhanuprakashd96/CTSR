"""Per-model-request attempt budget: primary, then configured fallbacks or retries, then fail."""

from __future__ import annotations

import asyncio
import random
import uuid
import weakref
from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import httpx
import openai
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langgraph.config import get_config, get_stream_writer
from pydantic import SecretStr

from csa.config import ConfigError, Settings

MAX_RETRY_BACKOFF_S = 10.0
UNKNOWN_ROLE = "unknown"
DEFAULT_ORG_ID = "default"
DEFAULT_THREAD_ID = "local"
DEFAULT_PROJECT_ID = "unscoped"
SERVER_ERROR_FLOOR = 500
RATE_LIMITED = 429
DEEPRELAY_BASE_URL = "https://api.deeprelay.ai/v1"
OPENCODE_BASE_URL = "https://opencode.ai/inference/go/v1"
OPENCODE_SESSION_HEADER = "x-opencode-session"
_PROCESS_SESSION_ID = f"csa-{uuid.uuid4().hex}"
_STREAM_WRITER: ContextVar[Callable[[Any], None] | None] = ContextVar(
    "_STREAM_WRITER", default=None
)
_SemMap = weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]]
_SEM_BY_LOOP: _SemMap = weakref.WeakKeyDictionary()


def _loop_semaphore(limit: int) -> asyncio.Semaphore:
    """Per-event-loop semaphore capping concurrent model requests to avoid provider throttling."""
    loop = asyncio.get_running_loop()
    cached = _SEM_BY_LOOP.get(loop)
    if cached is not None and cached[0] == limit:
        return cached[1]
    sem = asyncio.Semaphore(limit)
    _SEM_BY_LOOP[loop] = (limit, sem)
    return sem


def bind_stream_writer(writer: Callable[[Any], None] | None) -> Any:
    """Bind the outer graph node's stream writer so inner agent middleware can emit events."""
    return _STREAM_WRITER.set(writer)


def reset_stream_writer(token: Any) -> None:
    """Restore the previous bound stream writer."""
    _STREAM_WRITER.reset(token)


def emit_activity(role: str, status: str, detail: str) -> None:
    """Emit fine-grained tool/model progress without colliding with node lifecycle events."""
    writer = _STREAM_WRITER.get()
    if writer is not None:
        writer({"type": "activity", "role": role, "status": status, "detail": detail})
        return
    try:
        get_stream_writer()({"type": "activity", "role": role, "status": status, "detail": detail})
    except RuntimeError:
        pass


class AllModelsFailed(Exception):
    """Every attempt for one model request failed with a transient error."""

    def __init__(self, role: str, detail: str) -> None:
        super().__init__(f"all models failed for role {role!r}: {detail}")
        self.role = role
        self.detail = detail


def timeout_for(settings: Settings, role: str | None = None) -> float:
    """Role-specific request timeout if configured, else the global model timeout."""
    if role:
        return settings.resilience.role_timeouts.get(role, settings.resilience.model_timeout_s)
    return settings.resilience.model_timeout_s


def build_model(
    settings: Settings,
    model_id: str,
    *,
    role: str | None = None,
    timeout_s: float | None = None,
) -> BaseChatModel:
    """Chat model with the configured timeout and no provider-level retries, so the attempt
    budget is the only retry layer."""
    timeout = timeout_for(settings, role) if timeout_s is None else timeout_s
    secrets = settings.secrets
    if model_id.startswith("opencode:"):
        # Go routes requests by session and rejects any without the session header.
        session = secrets.opencode_session_id or _PROCESS_SESSION_ID
        return _relay_model(
            model_id.removeprefix("opencode:"),
            base_url=secrets.opencode_base_url or OPENCODE_BASE_URL,
            key=secrets.opencode_api_key,
            key_var="OPENCODE_API_KEY",
            timeout=timeout,
            default_headers={OPENCODE_SESSION_HEADER: session},
        )
    if model_id.startswith("deeprelay:") or model_id.startswith("deeprelay/"):
        return _relay_model(
            model_id.removeprefix("deeprelay:"),
            base_url=secrets.deeprelay_base_url or DEEPRELAY_BASE_URL,
            key=secrets.deeprelay_api_key,
            key_var="DEEPRELAY_API_KEY",
            timeout=timeout,
        )
    return init_chat_model(model_id, timeout=timeout, max_retries=0)


def _relay_model(
    model: str,
    *,
    base_url: str,
    key: SecretStr | None,
    key_var: str,
    timeout: float,
    **extra: Any,
) -> BaseChatModel:
    """A model behind an OpenAI-compatible relay. The relay's own key is required: without one
    the OpenAI client would fall back to `OPENAI_API_KEY` and send it to the relay."""
    if key is None:
        raise ConfigError(f"{key_var} is not set for model {model!r}")
    built: BaseChatModel = init_chat_model(
        model,
        model_provider="openai",
        base_url=base_url,
        api_key=key.get_secret_value(),
        timeout=timeout,
        max_retries=0,
        **extra,
    )
    return built


def run_config() -> dict[str, Any]:
    """The `configurable` mapping of the current runnable config ({} outside a run)."""
    try:
        return dict(get_config().get("configurable") or {})
    except RuntimeError:
        return {}


@dataclass(frozen=True)
class RunIdentity:
    org_id: str
    thread_id: str
    project_id: str
    run_seq: int | str
    role: str


def run_identity() -> RunIdentity:
    """Who the current run belongs to, from the runnable config, with POC defaults."""
    cfg = run_config()
    return RunIdentity(
        org_id=str(cfg.get("org_id", DEFAULT_ORG_ID)),
        thread_id=str(cfg.get("thread_id", DEFAULT_THREAD_ID)),
        project_id=str(cfg.get("project_id", DEFAULT_PROJECT_ID)),
        run_seq=cfg.get("run_seq", 0),
        role=str(cfg.get("role", UNKNOWN_ROLE)),
    )


def is_transient(error: BaseException) -> bool:
    """Timeouts, connection failures, HTTP 429 and 5xx, anywhere in the exception's
    __cause__/__context__ chain (providers wrap SDK errors), or any langchain_core
    ModelError marked is_retryable."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if _is_transient_one(current):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _is_transient_one(error: BaseException) -> bool:
    if getattr(error, "is_retryable", False) is True:
        return True
    if isinstance(
        error,
        TimeoutError
        | ConnectionError
        | httpx.TransportError
        | openai.APIConnectionError
        | openai.APITimeoutError,
    ):
        return True
    if type(error).__name__ in {
        "OpenAIConnectionError",
        "OpenAITimeoutError",
        "APIConnectionError",
        "APITimeoutError",
    }:
        return True
    code = (
        getattr(error, "status_code", None)
        or getattr(error, "code", None)
        or getattr(getattr(error, "response", None), "status_code", None)
    )
    return isinstance(code, int) and (code == RATE_LIMITED or code >= SERVER_ERROR_FLOOR)


class AttemptBudgetMiddleware(AgentMiddleware):
    """Replaces model retry and fallback middleware. Each model request runs the primary model
    followed by configured fallbacks (or jittered retries of the primary when no fallback is
    configured), bounded by `max_model_retries`. Only async invocation is supported."""

    def __init__(
        self,
        settings: Settings,
        tier: str = "reasoning",
        role: str | None = None,
        *,
        fallbacks: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._role = role
        self._fallbacks = tuple(
            settings.models.fallbacks.get(tier, ()) if fallbacks is None else fallbacks
        )

    def _targets(self) -> tuple[str | None, ...]:
        limit = self._settings.resilience.max_model_retries
        if limit == 0:
            return (None,)
        if self._fallbacks:
            retries = self._fallbacks if limit is None else self._fallbacks[:limit]
            return (None, *retries)
        count = 1 if limit is None else limit
        return (None,) * (1 + count)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        role = run_config().get("role") or self._role or UNKNOWN_ROLE
        timeout = timeout_for(self._settings, role)
        backoff = self._settings.resilience.retry_backoff_s
        targets = self._targets()
        errors: list[str] = []
        last_error: Exception | None = None
        emit_activity(role, "model", "Reasoning...")
        for idx, model_id in enumerate(targets):
            if idx > 0:
                if backoff > 0:
                    delay = min(backoff * (2 ** (idx - 1)), MAX_RETRY_BACKOFF_S)
                    await asyncio.sleep(delay * (1 + 0.25 * random.random()))  # noqa: S311
                emit_activity(
                    role,
                    "fallback",
                    f"{type(last_error).__name__} — retrying with {model_id or 'primary'}",
                )
            attempt_req = (
                request.override(
                    model=build_model(self._settings, model_id, role=role, timeout_s=timeout)
                )
                if model_id is not None
                else request
            )
            limit = self._settings.resilience.max_concurrent_model_calls
            sem = _loop_semaphore(limit) if limit > 0 else None
            try:
                async with sem if sem is not None else nullcontext():
                    return await asyncio.wait_for(handler(attempt_req), timeout)
            except Exception as err:
                if not is_transient(err):
                    raise
                last_error = err
                errors.append(f"{type(err).__name__}: {err}")
        raise AllModelsFailed(role, "; ".join(errors)) from last_error
