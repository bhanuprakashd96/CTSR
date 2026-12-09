"""Per-model-request attempt budget: primary, then configured fallbacks or retries, then fail."""

from __future__ import annotations

import asyncio
import math
import random
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterator, Sequence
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

MAX_RETRY_BACKOFF_S = 60.0
UNKNOWN_ROLE = "unknown"
DEFAULT_ORG_ID = "default"
DEFAULT_THREAD_ID = "local"
DEFAULT_PROJECT_ID = "unscoped"
SERVER_ERROR_FLOOR = 500
RATE_LIMITED = 429
OVERLOADED = 503
MS_PER_SECOND = 1000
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


def error_chain(error: BaseException) -> Iterator[BaseException]:
    """The error and its __cause__/__context__ chain (providers wrap SDK errors)."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = current.__cause__ or current.__context__


def _status(error: BaseException) -> int | None:
    code = (
        getattr(error, "status_code", None)
        or getattr(error, "code", None)
        or getattr(getattr(error, "response", None), "status_code", None)
    )
    return code if isinstance(code, int) else None


def is_transient(error: BaseException) -> bool:
    """Timeouts, connection failures, HTTP 429 and 5xx, anywhere in the exception's chain, or
    any langchain_core ModelError marked is_retryable."""
    return any(_is_transient_one(e) for e in error_chain(error))


def is_throttled(error: BaseException) -> bool:
    """The provider is rate limiting or overloaded (HTTP 429 or 503): worth waiting out."""
    return any(_status(e) in {RATE_LIMITED, OVERLOADED} for e in error_chain(error))


def retry_after_s(error: BaseException) -> float | None:
    """Seconds from the first numeric `Retry-After` header anywhere in the error's chain."""
    for e in error_chain(error):
        headers = getattr(getattr(e, "response", None), "headers", None) or {}
        value = headers.get("retry-after") or headers.get("Retry-After")
        if value is None:
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds):
            return max(seconds, 0.0)
    return None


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
    code = _status(error)
    return code is not None and (code == RATE_LIMITED or code >= SERVER_ERROR_FLOOR)


class AttemptBudgetMiddleware(AgentMiddleware):
    """Replaces model retry and fallback middleware. Each model request runs the primary model
    followed by configured fallbacks (or jittered retries of the primary when no fallback is
    configured), bounded by `max_model_retries`. A rate-limited or overloaded provider gets up
    to `rate_limit_retries` more tries of the same model. Retries back off exponentially from
    `retry_backoff_s`, or wait the provider's `Retry-After`. Only async invocation is
    supported."""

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
        targets = self._targets()
        resilience = self._settings.resilience
        throttle_budget = 0 if resilience.max_model_retries == 0 else resilience.rate_limit_retries
        errors: list[str] = []
        last_error: Exception | None = None
        emit_activity(role, "model", "Reasoning...")
        idx, attempt = 0, 0
        while idx < len(targets):
            model_id = targets[idx]
            if last_error is not None:
                await asyncio.sleep(self._delay(max(attempt, 1), last_error))
                emit_activity(
                    role,
                    "fallback",
                    f"{type(last_error).__name__} — retrying with {model_id or 'primary'}",
                )
            attempt += 1
            try:
                return await self._call(request, handler, model_id, role, timeout)
            except Exception as err:
                if not is_transient(err):
                    raise
                last_error = err
                errors.append(f"{type(err).__name__}: {err}")
                if is_throttled(err) and throttle_budget > 0:
                    throttle_budget -= 1
                else:
                    idx += 1
                    if idx < len(targets) and targets[idx] != model_id:
                        attempt = 0  # a different model starts its backoff afresh
        raise AllModelsFailed(role, "; ".join(errors)) from last_error

    def _delay(self, attempt: int, error: BaseException) -> float:
        """Seconds before retry number `attempt`: the longer of the provider's Retry-After and
        exponential backoff, with jitter, capped at MAX_RETRY_BACKOFF_S."""
        base = self._settings.resilience.retry_backoff_s * 2.0 ** (attempt - 1)
        wait = max(retry_after_s(error) or 0.0, base)
        # Jitter spreads retries so concurrent callers told the same Retry-After do not collide.
        return min(wait * (1 + 0.25 * random.random()), MAX_RETRY_BACKOFF_S)  # noqa: S311

    async def _call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
        model_id: str | None,
        role: str,
        timeout: float,
    ) -> ModelResponse[Any]:
        """One attempt under the concurrency cap, logged with its latency."""
        from csa.observability import log_event  # avoids an import cycle

        attempt_req = (
            request.override(
                model=build_model(self._settings, model_id, role=role, timeout_s=timeout)
            )
            if model_id is not None
            else request
        )
        limit = self._settings.resilience.max_concurrent_model_calls
        sem = _loop_semaphore(limit) if limit > 0 else None
        async with sem if sem is not None else nullcontext():
            start = time.perf_counter()
            error: str | None = None
            try:
                return await asyncio.wait_for(handler(attempt_req), timeout)
            except BaseException as err:
                error = f"{type(err).__name__}: {err}"[:300] or "cancelled"
                raise
            finally:
                log_event(
                    "model_call",
                    thread_id=run_identity().thread_id,
                    role=role,
                    latency_ms=round((time.perf_counter() - start) * MS_PER_SECOND),
                    error=error,
                )
