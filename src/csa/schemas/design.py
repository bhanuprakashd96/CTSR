"""The assembled cloud design plus risk, exception and sign-off records."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea, DecisionRecord, Evidence
from csa.schemas.diagram import DiagramView
from csa.schemas.failure import (
    DataClass,
    EdgeCase,
    FailureMode,
    NotApplicable,
    ResilienceTest,
    Threat,
)
from csa.schemas.implementation import (
    ApiEndpoint,
    ComponentLink,
    DataStoreSpec,
    EventContract,
    IamBinding,
    SloTarget,
    StateTransition,
    VerificationCase,
)

RiskSource = Literal[
    "budget", "compliance", "standards", "human_open", "signoff_withheld", "fmea",
    "unresolved_must",
]  # fmt: skip
REVIEW_RISK_SOURCES = frozenset(
    {"signoff_withheld", "unresolved_must", "human_open", "standards", "fmea"}
)


class CostEstimate(Frozen):
    list_price_monthly_usd: dict[str, float]
    discounted_monthly_usd: dict[str, float] | None = None
    by_record: dict[str, dict[str, float]]
    evidence: list[Evidence]
    within_budget: bool | None = None


class PillarFinding(Frozen):
    pillar: Literal[
        "security", "reliability", "cost", "performance", "operations", "sustainability"
    ]
    finding: str
    record_ids: list[str]
    severity: Literal["info", "warn", "high"]


class CloudDesign(Frozen):
    cloud: Cloud
    records: list[DecisionRecord]
    views: list[DiagramView] = []
    failure_modes: list[FailureMode] = []
    not_applicable: list[NotApplicable] = []
    threats: list[Threat] = []
    data_classes: list[DataClass] = []
    edge_cases: list[EdgeCase] = []
    resilience_tests: list[ResilienceTest] = []
    api_endpoints: list[ApiEndpoint] = []
    event_contracts: list[EventContract] = []
    state_transitions: list[StateTransition] = []
    data_stores: list[DataStoreSpec] = []
    iam_bindings: list[IamBinding] = []
    links: list[ComponentLink] = []
    slo_targets: list[SloTarget] = []
    verification_cases: list[VerificationCase] = []
    drawio_xml: str | None = None
    diagram_gaps: list[str] = []

    def record(self, record_id: str) -> DecisionRecord:
        for r in self.records:
            if r.id == record_id:
                return r
        raise KeyError(record_id)

    def records_by_layer(self) -> dict[CoverageArea | None, list[DecisionRecord]]:
        grouped: dict[CoverageArea | None, list[DecisionRecord]] = {}
        for r in self.records:
            grouped.setdefault(r.layer, []).append(r)
        return grouped


class AcceptedRisk(Frozen):
    id: str
    text: str
    owner: str
    source: RiskSource
    record_ids: list[str]
    blocking: bool = False
    rule: str | None = None


class ExceptionApproval(Frozen):
    id: str
    rule: str
    approver: str
    reason: str
    at: datetime


class SignOff(Frozen):
    stakeholder: str
    stage: str
    status: Literal["signed", "withheld"]
    objection_ids: list[str]
    at: datetime
