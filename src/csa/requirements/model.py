"""Requirement and its append-only revision history."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from csa.schemas.base import Frozen

RequirementKind = Literal["functional", "non_functional"]
RequirementStatus = Literal["active", "changed", "withdrawn"]
RequirementPriority = Literal["must", "should", "could"]
VerificationMethod = Literal[
    "unit", "integration", "e2e", "load", "security", "dr", "ai_eval", "inspection"
]


class RequirementRevision(Frozen):
    version: int
    text: str
    reason: str
    source: str
    at: datetime


class Requirement(Frozen):
    id: str
    text: str
    kind: RequirementKind
    status: RequirementStatus
    project_id: str
    program_id: str | None = None
    history: list[RequirementRevision]
    priority: RequirementPriority = "must"
    acceptance_criteria: str = ""
    verification_method: VerificationMethod = "integration"

    @property
    def is_live(self) -> bool:
        """A requirement still drives the design unless it was withdrawn."""
        return self.status != "withdrawn"
