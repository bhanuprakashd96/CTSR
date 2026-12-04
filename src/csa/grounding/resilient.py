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


async def with_fallback(
    primary: Attempt,
    fallback: Attempt | None,
    claim: str,
    kind: EvidenceKind,
    *,
    backoff_s: float = 0.0,
) -> GroundedResult:
    """Run `primary` once. If it fails, run `fallback` once instead (a transient failure with
    no fallback retries `primary` once; a 404 or other permanent failure with no fallback
    gives up). Never raises: after two failed attempts the result is `UNVERIFIED`. This is
    the only tool-retry layer, so grounding stays inside the 2x retry budget."""
    try:
        return GroundedResult(value=await primary(), source="primary", attempts=1)
    except Exception as first:
        transient = is_transient_failure(first)
        if fallback is None and not transient:
            return _gave_up(claim, kind, 1, first)
        second_try = fallback or primary
        if fallback is None and backoff_s > 0:
            await asyncio.sleep(backoff_s * (1 + JITTER * random.random()))  # noqa: S311
        try:
            value = await second_try()
        except Exception as second:
            return _gave_up(claim, kind, ATTEMPTS, second)
        return GroundedResult(
            value=value, source="fallback" if fallback else "primary", attempts=ATTEMPTS
        )


def _gave_up(claim: str, kind: EvidenceKind, attempts: int, error: BaseException) -> GroundedResult:
    return GroundedResult(
        source="unverified",
        attempts=attempts,
        error=f"{type(error).__name__}: {error}",
        evidence=unverified(claim, kind),
    )
