"""Failure modes, edge cases, resilience tests, threats and data classes."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from csa.schemas.base import Frozen
from csa.schemas.decision import Evidence


class FailureCategory(StrEnum):
    dependency_outage = "dependency_outage"
    dependency_slowness = "dependency_slowness"
    regional_zonal_outage = "regional_zonal_outage"
    quota_exhaustion = "quota_exhaustion"
    retry_storm_cascade = "retry_storm_cascade"
    duplicate_messages = "duplicate_messages"
    out_of_order_messages = "out_of_order_messages"
    poison_messages = "poison_messages"
    partial_workflow_failure = "partial_workflow_failure"
    data_corruption = "data_corruption"
    schema_drift = "schema_drift"
    data_loss = "data_loss"
    capacity_spike = "capacity_spike"
    cold_start = "cold_start"
    cost_runaway = "cost_runaway"
    secret_cert_expiry = "secret_cert_expiry"
    bad_deploy = "bad_deploy"
    config_drift = "config_drift"
    failed_rollback = "failed_rollback"
    model_provider_outage = "model_provider_outage"
    model_deprecation = "model_deprecation"
    hallucination = "hallucination"
    prompt_injection = "prompt_injection"
    unsafe_output = "unsafe_output"
    evaluation_drift = "evaluation_drift"
    credential_leak = "credential_leak"
    data_exfiltration = "data_exfiltration"
    edge_case_inputs = "edge_case_inputs"


class EdgeCase(Frozen):
    id: str
    scenario: str
    input_class: Literal[
        "empty", "oversized", "malformed", "multilingual", "adversarial",
        "concurrency", "boundary", "other",
    ]  # fmt: skip
    expected_behaviour: str
    record_ids: list[str]
    test: str


class ResilienceTest(Frozen):
    id: str
    kind: Literal["unit", "load", "chaos", "game_day", "failover", "restore"]
    target: str
    hypothesis: str
    method: str
    success_criteria: str
    failure_mode_ids: list[str]


class FailureMode(Frozen):
    id: str
    requirement_ids: list[str]
    target: str
    target_kind: Literal["component", "connection"]
    category: FailureCategory
    trigger: str
    likelihood: Literal["low", "medium", "high"]
    blast_radius: str
    detection: str
    mitigation: str
    recovery: str
    test: str
    evidence: list[Evidence]


class NotApplicable(Frozen):
    category: FailureCategory
    reason: str


class Threat(Frozen):
    id: str
    target: str
    stride: Literal["S", "T", "R", "I", "D", "E"]
    description: str
    mitigation: str
    record_ids: list[str]


class DataClass(Frozen):
    name: str
    classification: Literal["public", "internal", "confidential", "restricted"]
    stores: list[str]
    flows: list[str]
