"""Requirement brief, approaches and scope assessment."""

from __future__ import annotations

from typing import Any, Literal

from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud

ComplexityClass = Literal["simple", "moderate", "complex", "extreme"]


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


class Approach(Frozen):
    name: str
    summary: str
    kind: Literal["build", "buy", "dont_build"]


class ScopeAssessment(Frozen):
    fits_one_design: bool
    proposed_projects: list[dict[str, Any]]
    interfaces: list[dict[str, Any]]
    rationale: str
