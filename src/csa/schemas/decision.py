"""Evidence, coverage checklist and decision records."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import HttpUrl, field_serializer, model_validator

from csa.schemas.base import Frozen

EvidenceKind = Literal[
    "docs",
    "price",
    "quota",
    "sla",
    "launch_stage",
    "region",
    "release_notes",
    "model",
    "oss",
    "standard",
    "document",
]
ReviewStatus = Literal["pending", "passed", "revised", "arbiter_ruled", "human_open"]
UNVERIFIED = "UNVERIFIED"


class CoverageArea(StrEnum):
    scale_capacity = "scale_capacity"
    latency = "latency"
    availability_slo = "availability_slo"
    cost = "cost"
    resource_hierarchy = "resource_hierarchy"
    org_policies = "org_policies"
    environments = "environments"
    tagging_cost_governance = "tagging_cost_governance"
    authentication = "authentication"
    authorization = "authorization"
    access_control = "access_control"
    secrets = "secrets"
    api_gateway = "api_gateway"
    rate_limiting = "rate_limiting"
    waf_ddos = "waf_ddos"
    cdn = "cdn"
    compute_model = "compute_model"
    networking = "networking"
    regions_residency = "regions_residency"
    models = "models"
    agent_framework = "agent_framework"
    tool_mcp_layer = "tool_mcp_layer"
    skill_registry = "skill_registry"
    prompt_model_versioning = "prompt_model_versioning"
    ai_evaluation = "ai_evaluation"
    guardrails = "guardrails"
    ai_risk_management = "ai_risk_management"
    model_inventory = "model_inventory"
    explainability = "explainability"
    fairness_bias = "fairness_bias"
    human_oversight = "human_oversight"
    ai_monitoring = "ai_monitoring"
    ai_incident_response = "ai_incident_response"
    operational_db = "operational_db"
    analytical_db = "analytical_db"
    vector_db = "vector_db"
    caching = "caching"
    etl_elt = "etl_elt"
    storage = "storage"
    data_catalog_lineage = "data_catalog_lineage"
    backup_retention = "backup_retention"
    messaging_eventing = "messaging_eventing"
    api_integration = "api_integration"
    workflow_orchestration = "workflow_orchestration"
    encryption = "encryption"
    dlp = "dlp"
    audit_logging = "audit_logging"
    compliance_mapping = "compliance_mapping"
    ci_cd = "ci_cd"
    versioning = "versioning"
    release_strategy = "release_strategy"
    rollback = "rollback"
    monitoring = "monitoring"
    observability = "observability"
    alerting = "alerting"
    incident_management = "incident_management"
    runbooks = "runbooks"
    disaster_recovery = "disaster_recovery"
    testing_strategy = "testing_strategy"
    evaluation = "evaluation"
    output_delivery = "output_delivery"
    timeouts_retries = "timeouts_retries"
    circuit_breaking = "circuit_breaking"
    idempotency_dedup = "idempotency_dedup"
    backpressure_queueing = "backpressure_queueing"
    graceful_degradation = "graceful_degradation"
    quotas_limits = "quotas_limits"
    data_consistency = "data_consistency"
    multizone_failover = "multizone_failover"


def _areas(*names: str) -> tuple[CoverageArea, ...]:
    return tuple(CoverageArea(n) for n in names)


COVERAGE_GROUPS: dict[str, tuple[CoverageArea, ...]] = {
    "non_functional_targets": _areas("scale_capacity", "latency", "availability_slo", "cost"),
    "foundation": _areas(
        "resource_hierarchy", "org_policies", "environments", "tagging_cost_governance"
    ),
    "identity_access": _areas("authentication", "authorization", "access_control", "secrets"),
    "edge": _areas("api_gateway", "rate_limiting", "waf_ddos", "cdn"),
    "compute_infra": _areas("compute_model", "networking", "regions_residency"),
    "ai_platform": _areas(
        "models",
        "agent_framework",
        "tool_mcp_layer",
        "skill_registry",
        "prompt_model_versioning",
        "ai_evaluation",
        "guardrails",
    ),
    "ai_governance": _areas(
        "ai_risk_management",
        "model_inventory",
        "explainability",
        "fairness_bias",
        "human_oversight",
        "ai_monitoring",
        "ai_incident_response",
    ),
    "data": _areas(
        "operational_db",
        "analytical_db",
        "vector_db",
        "caching",
        "etl_elt",
        "storage",
        "data_catalog_lineage",
        "backup_retention",
    ),
    "integration": _areas("messaging_eventing", "api_integration", "workflow_orchestration"),
    "security_compliance": _areas("encryption", "dlp", "audit_logging", "compliance_mapping"),
    "delivery": _areas("ci_cd", "versioning", "release_strategy", "rollback"),
    "operations": _areas(
        "monitoring",
        "observability",
        "alerting",
        "incident_management",
        "runbooks",
        "disaster_recovery",
    ),
    "quality": _areas("testing_strategy", "evaluation"),
    "output": _areas("output_delivery"),
    "resilience": _areas(
        "timeouts_retries",
        "circuit_breaking",
        "idempotency_dedup",
        "backpressure_queueing",
        "graceful_degradation",
        "quotas_limits",
        "data_consistency",
        "multizone_failover",
    ),
}


class Evidence(Frozen):
    claim: str
    source_url: HttpUrl | Literal["UNVERIFIED"]
    retrieved_at: datetime
    kind: EvidenceKind
    sha256: str | None = None
    surface: str | None = None
    tier: Literal["official", "vendor", "community"] = "official"
    verification: Literal["verified", "community_unverified", "conflicts_official"] = "verified"
    author: str | None = None
    published_at: date | None = None
    corroborated_by: list[str] = []
    quote: str | None = None

    @field_serializer("source_url")
    def _url_text(self, url: HttpUrl | str) -> str:
        return str(url)

    @model_validator(mode="after")
    def _community_needs_provenance(self) -> Self:
        if self.tier == "community" and not (self.author and self.published_at):
            raise ValueError("community evidence requires author and published_at")
        return self


# Areas whose decisions set a target, policy or practice rather than choose a running part.
PRACTICE_AREAS = frozenset(
    {
        *COVERAGE_GROUPS["foundation"],
        *COVERAGE_GROUPS["non_functional_targets"],
        *COVERAGE_GROUPS["ai_governance"],
        *COVERAGE_GROUPS["quality"],
        CoverageArea.regions_residency,
        CoverageArea.authorization,
        CoverageArea.compliance_mapping,
        CoverageArea.versioning,
        CoverageArea.release_strategy,
        CoverageArea.rollback,
        CoverageArea.runbooks,
        CoverageArea.incident_management,
        CoverageArea.disaster_recovery,
        CoverageArea.backup_retention,
        CoverageArea.prompt_model_versioning,
        CoverageArea.ai_evaluation,
        CoverageArea.timeouts_retries,
        CoverageArea.circuit_breaking,
        CoverageArea.idempotency_dedup,
        CoverageArea.graceful_degradation,
        CoverageArea.quotas_limits,
        CoverageArea.data_consistency,
    }
)


# Fewest words a rejection reason needs to say which requirement, constraint or cost it fails.
MIN_REJECTION_WORDS = 4


class Alternative(Frozen):
    name: str
    why_rejected: str


class ControlDeviation(Frozen):
    control_id: str
    reason: str
    compensating_measure: str


class DecisionRecord(Frozen):
    id: str
    stage: str
    layer: CoverageArea | None
    question: str
    chosen: str
    provider: Literal["gcp", "aws", "azure", "third_party", "oss", "none"]
    vendor: str | None = None
    catalog_ids: list[str] = []
    launch_stage: Literal["ga", "preview", "n/a"] = "n/a"
    model_surface: Literal["vertex_ai", "gemini_api", "bedrock", "azure_foundry"] | None = None
    why: str
    alternatives: list[Alternative]
    flips_when: str
    how: str
    who: str
    cost_impact: str | None = None
    evidence: list[Evidence]
    requirement_ids: list[str]
    controls_satisfied: list[str] = []
    controls_deviated: list[ControlDeviation] = []
    review_status: ReviewStatus = "pending"
    dissent: list[str] = []
    not_needed: bool = False

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        if not self.not_needed and len(self.alternatives) < 2:
            raise ValueError("at least 2 alternatives are required unless not_needed")
        if self.provider in ("third_party", "oss") and not self.vendor:
            raise ValueError(f"vendor is required for provider={self.provider}")
        if not self.requirement_ids:
            raise ValueError("requirement_ids must not be empty")
        if self.layer == CoverageArea.models and not self.not_needed and not self.model_surface:
            raise ValueError("model_surface is required for a models record")
        return self
