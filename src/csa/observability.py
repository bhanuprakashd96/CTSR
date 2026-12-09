"""Tracing callbacks, structured JSON logs on stdout and the end-of-run summary."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.errors import GraphBubbleUp

from csa.config import Settings
from csa.deliverables.package import all_records
from csa.graph.state import DesignState
from csa.schemas.decision import UNVERIFIED, Evidence

LANGSMITH_FLAG = "LANGSMITH_TRACING"
EVIDENCE_TIERS = ("official", "vendor", "community")
VERIFICATION_OUTCOMES = ("verified", "community_unverified", "conflicts_official")
MS_PER_SECOND = 1000


def tracing_callbacks(settings: Settings, env: Mapping[str, str] = os.environ) -> list[Any]:
    """Callbacks for the configured tracers: Langfuse only when its public key, secret key and
    host are all set, LangSmith only when `LANGSMITH_TRACING` is `true`. None by default."""
    handlers: list[BaseCallbackHandler] = []
    secrets = settings.secrets
    if secrets.langfuse_public_key and secrets.langfuse_secret_key and secrets.langfuse_host:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        public_key = secrets.langfuse_public_key.get_secret_value()
        Langfuse(
            public_key=public_key,
            secret_key=secrets.langfuse_secret_key.get_secret_value(),
            host=secrets.langfuse_host,
        )
        handlers.append(CallbackHandler(public_key=public_key))
    if env.get(LANGSMITH_FLAG, "").lower() == "true":
        handlers.append(LangChainTracer())
    return handlers


def log_event(
    event: str,
    *,
    thread_id: str | None = None,
    stage: str | None = None,
    role: str | None = None,
    latency_ms: float | None = None,
    error: str | None = None,
    **fields: Any,
) -> None:
    """Write one JSON log line to stdout; `fields` are event-specific extras."""
    line = {
        "event": event,
        "thread_id": thread_id,
        "stage": stage,
        "role": role,
        "latency_ms": latency_ms,
        "error": error,
        **fields,
    }
    sys.stdout.write(json.dumps(line) + "\n")
    sys.stdout.flush()


@contextmanager
def timed_stage(thread_id: str, stage: str, role: str | None = None) -> Iterator[None]:
    """Log `stage_end` with the elapsed milliseconds, `stage_paused` when the stage waits for
    the architect, or `stage_error` (re-raising) on failure."""
    start = time.perf_counter()

    def elapsed() -> float:
        return round((time.perf_counter() - start) * MS_PER_SECOND)

    try:
        yield
    except GraphBubbleUp:
        log_event("stage_paused", thread_id=thread_id, stage=stage, role=role, latency_ms=elapsed())
        raise
    except Exception as e:
        log_event(
            "stage_error",
            thread_id=thread_id,
            stage=stage,
            role=role,
            latency_ms=elapsed(),
            error=f"{type(e).__name__}: {e}",
        )
        raise
    log_event("stage_end", thread_id=thread_id, stage=stage, role=role, latency_ms=elapsed())


def _state_evidence(state: DesignState) -> list[Evidence]:
    """All evidence of the run, from the same places the package's sources and notes read."""
    design, cost = state.get("design"), state.get("cost")
    return [
        *(e for r in all_records(state) for e in r.evidence),
        *(e for f in (design.failure_modes if design else []) for e in f.evidence),
        *(cost.evidence if cost else []),
    ]


def run_summary(
    state: DesignState,
    spend: Mapping[str, Any] | None = None,
    stage_durations_ms: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run totals. `spend` is `CallBudget.summary(...)` and `stage_durations_ms` the timings
    collected with `timed_stage`'s log lines; neither lives in the state. Evidence is counted per
    tier from the state's decision records (`UNVERIFIED` markers have no source, so they are
    counted apart); community evidence is also counted per verification outcome."""
    spend = spend or {}
    by_role: Mapping[str, Mapping[str, Any]] = spend.get("by_role", {})
    evidence = _state_evidence(state)
    sourced = [e for e in evidence if e.source_url != UNVERIFIED]
    tiers: Counter[str] = Counter(e.tier for e in sourced)
    outcomes: Counter[str] = Counter(e.verification for e in sourced if e.tier == "community")
    return {
        "spend_usd": float(spend.get("usd", 0.0)),
        "model_calls": int(spend.get("calls", 0)),
        "calls_by_role": {role: int(row["calls"]) for role, row in by_role.items()},
        "tokens": dict(spend.get("tokens", {})),
        "tokens_by_role": {role: dict(row.get("tokens", {})) for role, row in by_role.items()},
        "stage_durations_ms": dict(stage_durations_ms or {}),
        "unverified_count": len(evidence) - len(sourced),
        "evidence_by_tier": {t: tiers[t] for t in EVIDENCE_TIERS},
        "community_verification": {o: outcomes[o] for o in VERIFICATION_OUTCOMES},
    }
