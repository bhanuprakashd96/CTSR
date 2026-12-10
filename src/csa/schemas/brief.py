"""Requirement brief, approaches and scope assessment."""

from __future__ import annotations

from typing import Any, Literal

from csa.requirements.model import RequirementKind, RequirementPriority, VerificationMethod
from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud

ComplexityClass = Literal["simple", "moderate", "complex", "extreme"]


# EU AI Act risk classes; "none" when the system uses no AI.
AiRiskTier = Literal["none", "minimal", "limited", "high", "prohibited"]


class RequirementSpec(Frozen):
    text: str
    kind: RequirementKind = "functional"
    priority: RequirementPriority = "must"
    acceptance_criteria: str = ""
    verification_method: VerificationMethod = "integration"


class Assumption(Frozen):
    text: str
    critical: bool


class RequirementBrief(Frozen):
    goal: str
    functional: list[str]
    non_functional: dict[str, str]
    assumptions: list[Assumption]
    missing_critical: list[str]
    named_clouds: list[Cloud]
    named_products: list[str]
    usage_volumes: dict[str, str]
    requirement_specs: list[RequirementSpec] = []
    ai_risk_tier: AiRiskTier = "none"
    ai_risk_reason: str = ""


class Approach(Frozen):
    name: str
    summary: str
    kind: Literal["build", "buy", "dont_build"]


class ScopeAssessment(Frozen):
    fits_one_design: bool
    proposed_projects: list[dict[str, Any]]
    interfaces: list[dict[str, Any]]
    rationale: str
