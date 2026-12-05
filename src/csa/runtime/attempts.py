"""Per-model-request attempt budget: primary, then one fallback, then fail."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langgraph.config import get_config

from csa.config import Settings

ATTEMPTS_PER_REQUEST = 2
UNKNOWN_ROLE = "unknown"
DEFAULT_ORG_ID = "default"
DEFAULT_THREAD_ID = "local"
DEFAULT_PROJECT_ID = "unscoped"
SERVER_ERROR_FLOOR = 500
RATE_LIMITED = 429


class AllModelsFailed(Exception):
    """Every attempt for one model request failed with a transient error."""

    def __init__(self, role: str, detail: str) -> None:
        super().__init__(f"all models failed for role {role!r}: {detail}")
        self.role = role
        self.detail = detail


def build_model(settings: Settings, model_id: str) -> BaseChatModel:
    """Chat model with the configured timeout and no provider-level retries, so the attempt
    budget is the only retry layer."""
    return init_chat_model(model_id, timeout=settings.resilience.model_timeout_s, max_retries=0)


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
    if isinstance(error, TimeoutError | ConnectionError | httpx.TransportError):
        return True
    code = (
        getattr(error, "status_code", None)
        or getattr(error, "code", None)
        or getattr(getattr(error, "response", None), "status_code", None)
    )
    return isinstance(code, int) and (code == RATE_LIMITED or code >= SERVER_ERROR_FLOOR)


class AttemptBudgetMiddleware(AgentMiddleware):
    """Replaces model retry and fallback middleware. Each model request gets
    ATTEMPTS_PER_REQUEST attempts: the primary model, then the first configured fallback for
    `tier` (or the primary again when none is configured). Only async invocation is supported."""

    def __init__(
        self, settings: Settings, tier: str = "reasoning", role: str | None = None
    ) -> None:
        super().__init__()
        self._settings = settings
        self._role = role
        fallbacks = settings.models.fallbacks.get(tier, ())
        self._fallback_id = fallbacks[0] if fallbacks else None

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        timeout = self._settings.resilience.model_timeout_s
        try:
            return await asyncio.wait_for(handler(request), timeout)
        except Exception as first:
            if not is_transient(first):
                raise
            retry = request
            if self._fallback_id:
                retry = request.override(model=build_model(self._settings, self._fallback_id))
            try:
                return await asyncio.wait_for(handler(retry), timeout)
            except Exception as second:
                if not is_transient(second):
                    raise
                role = run_config().get("role") or self._role or UNKNOWN_ROLE
                detail = f"{type(first).__name__}: {first}; {type(second).__name__}: {second}"
                raise AllModelsFailed(role, detail) from second
