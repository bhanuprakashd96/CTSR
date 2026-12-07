"""The grounding retry rule: two transport attempts per claim, primary then fallback."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import httpx

from csa.grounding.evidence import unverified
from csa.schemas.base import Frozen
from csa.schemas.decision import Evidence, EvidenceKind

ATTEMPTS = 2
NOT_FOUND = 404
TRANSIENT_STATUSES = frozenset({408, 429})
SERVER_ERROR_FLOOR = 500
JITTER = 0.25
MAX_BACKOFF_S = 10.0

Source = Literal["primary", "fallback", "unverified"]
Attempt = Callable[[], Awaitable[Any]]


class GroundedResult(Frozen):
    """`value` is what the attempt returned. When both attempts failed `value` is None,
    `source` is "unverified" and `evidence` is the `UNVERIFIED` marker for the claim."""

    value: Any = None
    source: Source
    attempts: int
    error: str | None = None
    evidence: Evidence | None = None

    @property
    def verified(self) -> bool:
        return self.source != "unverified"


def is_transient_failure(error: BaseException) -> bool:
    """Timeouts, connection errors, 408, 429 and 5xx."""
    if isinstance(error, TimeoutError | httpx.TransportError):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        return code in TRANSIENT_STATUSES or code >= SERVER_ERROR_FLOOR
    return False


async def _call_bounded(attempt: Attempt, timeout_s: float | None) -> Any:
    if timeout_s is None:
        return await attempt()
    async with asyncio.timeout(timeout_s):
        return await attempt()


async def with_fallback(
    primary: Attempt,
    fallback: Attempt | None,
    claim: str,
    kind: EvidenceKind,
    *,
    backoff_s: float = 0.0,
    retry_attempts: int = 1,
    timeout_s: float | None = None,
) -> GroundedResult:
    """Run `primary` once. On failure, perform up to `retry_attempts` retries (`fallback` first
    when provided, else retrying `primary` with exponential jittered backoff); permanent failures
    without a fallback stop after one attempt. Never raises: exhaustion yields `UNVERIFIED`."""
    try:
        return GroundedResult(
            value=await _call_bounded(primary, timeout_s), source="primary", attempts=1
        )
    except Exception as first:
        max_retries = max(0, retry_attempts)
        if max_retries == 0 or (fallback is None and not is_transient_failure(first)):
            return _gave_up(claim, kind, 1, first)
        last_error: Exception = first
        for attempt_num in range(2, max_retries + 2):
            use_fallback = fallback is not None and attempt_num == 2
            target = fallback if use_fallback else (fallback or primary)
            assert target is not None
            if not use_fallback and backoff_s > 0:
                delay = min(backoff_s * (2 ** (attempt_num - 2)), MAX_BACKOFF_S)
                await asyncio.sleep(delay * (1 + JITTER * random.random()))  # noqa: S311
            try:
                value = await _call_bounded(target, timeout_s)
                return GroundedResult(
                    value=value,
                    source="fallback" if fallback is not None else "primary",
                    attempts=attempt_num,
                )
            except Exception as err:
                last_error = err
                if not is_transient_failure(err) and (fallback is None or use_fallback):
                    return _gave_up(claim, kind, attempt_num, err)
        return _gave_up(claim, kind, max_retries + 1, last_error)


def _gave_up(claim: str, kind: EvidenceKind, attempts: int, error: BaseException) -> GroundedResult:
    return GroundedResult(
        source="unverified",
        attempts=attempts,
        error=f"{type(error).__name__}: {error}",
        evidence=unverified(claim, kind),
    )
