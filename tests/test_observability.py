import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tracers.langchain import LangChainTracer
from langfuse.langchain import CallbackHandler

from csa.config import Settings, load_settings
from csa.graph.state import DesignState
from csa.observability import log_event, run_summary, timed_stage, tracing_callbacks
from csa.schemas.decision import UNVERIFIED, DecisionRecord, Evidence
from csa.schemas.design import CloudDesign, CostEstimate
from csa.schemas.failure import FailureCategory, FailureMode

LANGFUSE_ENV = {
    "LANGFUSE_PUBLIC_KEY": "pk-test",
    "LANGFUSE_SECRET_KEY": "sk-test",
    "LANGFUSE_HOST": "http://localhost:9",
}
NOW = datetime(2026, 12, 4, tzinfo=UTC)


def test_no_tracing_by_default(s: Settings) -> None:
    assert tracing_callbacks(s, env={}) == []


@pytest.mark.parametrize("missing", list(LANGFUSE_ENV))
def test_langfuse_needs_all_three_keys(
    default_yaml: Path, full_env: dict[str, str], missing: str
) -> None:
    env = {k: v for k, v in LANGFUSE_ENV.items() if k != missing}
    assert tracing_callbacks(load_settings(default_yaml, {**full_env, **env}), env={}) == []


def test_langfuse_when_configured(default_yaml: Path, full_env: dict[str, str]) -> None:
    settings = load_settings(default_yaml, {**full_env, **LANGFUSE_ENV})
    handlers = tracing_callbacks(settings, env={})
    assert len(handlers) == 1 and isinstance(handlers[0], CallbackHandler)


@pytest.mark.parametrize("value, expected", [("true", 1), ("TRUE", 1), ("false", 0), ("", 0)])
def test_langsmith_only_with_tracing_true(s: Settings, value: str, expected: int) -> None:
    handlers = tracing_callbacks(s, env={"LANGSMITH_TRACING": value})
    assert len(handlers) == expected
    assert all(isinstance(h, LangChainTracer) for h in handlers)


def test_log_event_writes_one_json_line(capsys: pytest.CaptureFixture[str]) -> None:
    log_event("stage_end", thread_id="t1", stage="design", role="gcp_lead", latency_ms=12.5)
    out = capsys.readouterr().out
    assert json.loads(out) == {
        "event": "stage_end",
        "thread_id": "t1",
        "stage": "design",
        "role": "gcp_lead",
        "latency_ms": 12.5,
        "error": None,
    }
    assert out.count("\n") == 1


def test_timed_stage_logs_latency_and_error(capsys: pytest.CaptureFixture[str]) -> None:
    with timed_stage("t1", "framing"):
        pass
    with pytest.raises(ValueError), timed_stage("t1", "design", role="gcp_lead"):
        raise ValueError("boom")
    ok, failed = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert ok["event"] == "stage_end" and ok["error"] is None and ok["latency_ms"] >= 0
    assert failed["event"] == "stage_error" and failed["error"] == "ValueError: boom"
    assert failed["role"] == "gcp_lead"


def ev(tier: str = "official", verification: str = "verified", url: str | None = None) -> Evidence:
    extra: dict[str, Any] = (
        {"author": "a", "published_at": date(2026, 1, 1)} if tier == "community" else {}
    )
    return Evidence.model_validate(
        {
            "claim": "c",
            "source_url": url or "https://cloud.google.com/x",
            "retrieved_at": NOW,
            "kind": "docs",
            "tier": tier,
            "verification": verification,
            **extra,
        }
    )


def record(rid: str, evidence: list[Evidence]) -> DecisionRecord:
    return DecisionRecord(
        id=rid,
        stage="design",
        layer=None,
        question="q",
        chosen="x",
        provider="gcp",
        why="w",
        alternatives=[],
        flips_when="f",
        how="h",
        who="me",
        evidence=evidence,
        requirement_ids=["REQ-1"],
        not_needed=True,
    )


def test_run_summary_counts_evidence_and_unverified() -> None:
    state: DesignState = {
        "design": CloudDesign(
            cloud="gcp",
            records=[
                record("a", [ev(), ev("vendor"), ev(url=UNVERIFIED)]),
                record("b", [ev("community"), ev("community", "community_unverified")]),
            ],
        ),
        "feasibility_records": [record("c", [ev("community", "conflicts_official")])],
    }
    got = run_summary(state)
    assert got["unverified_count"] == 1
    assert got["evidence_by_tier"] == {"official": 1, "vendor": 1, "community": 3}
    assert got["community_verification"] == {
        "verified": 1,
        "community_unverified": 1,
        "conflicts_official": 1,
    }


def failure_mode(evidence: list[Evidence]) -> FailureMode:
    return FailureMode(
        id="FM-1", requirement_ids=["REQ-1"], target="a", target_kind="component",
        category=FailureCategory.dependency_outage, trigger="t", likelihood="low",
        blast_radius="b", detection="d", mitigation="m", recovery="r", test="x",
        evidence=evidence,
    )  # fmt: skip


def test_run_summary_counts_failure_mode_and_cost_evidence() -> None:
    state: DesignState = {
        "design": CloudDesign(
            cloud="gcp",
            records=[record("a", [ev()])],
            failure_modes=[failure_mode([ev("vendor"), ev(url=UNVERIFIED)])],
        ),
        "cost": CostEstimate(
            list_price_monthly_usd={"expected": 1.0},
            by_record={},
            evidence=[ev("community"), ev(url=UNVERIFIED)],
        ),
    }
    got = run_summary(state)
    assert got["evidence_by_tier"] == {"official": 1, "vendor": 1, "community": 1}
    assert got["unverified_count"] == 2
    assert got["community_verification"]["verified"] == 1


def test_run_summary_counts_approach_record() -> None:
    got = run_summary({"approach_record": record("ap", [ev("vendor")])})
    assert got["evidence_by_tier"]["vendor"] == 1


def test_run_summary_spend_roles_and_durations() -> None:
    spend = {
        "calls": 3,
        "usd": 0.5,
        "tokens": {"input": 10, "cache_read": 4},
        "by_role": {
            "gcp_lead": {"calls": 2, "usd": 0.4, "tokens": {"input": 10, "cache_read": 4}},
            "arbiter": {"calls": 1, "usd": 0.1},
        },
    }
    got = run_summary({}, spend=spend, stage_durations_ms={"design": 1200.0})
    assert got["spend_usd"] == 0.5
    assert got["model_calls"] == 3
    assert got["calls_by_role"] == {"gcp_lead": 2, "arbiter": 1}
    assert got["tokens"] == {"input": 10, "cache_read": 4}
    assert got["tokens_by_role"]["gcp_lead"] == {"input": 10, "cache_read": 4}
    assert got["stage_durations_ms"] == {"design": 1200.0}
    assert got["unverified_count"] == 0


def test_run_summary_empty_defaults() -> None:
    got = run_summary({})
    assert got["spend_usd"] == 0.0 and got["calls_by_role"] == {}
    assert got["evidence_by_tier"] == {"official": 0, "vendor": 0, "community": 0}
    assert got["community_verification"] == {
        "verified": 0,
        "community_unverified": 0,
        "conflicts_official": 0,
    }
