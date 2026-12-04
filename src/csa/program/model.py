"""Programs: a larger plan made of projects, with decisions shared across them and the
interfaces between them."""

from __future__ import annotations

from typing import Literal

from csa.schemas.base import Frozen
from csa.schemas.decision import DecisionRecord

ProjectStatus = Literal["planned", "designing", "draft", "final", "impacted"]
DEVIATION_PREFIX = "shared:"


class SharedDecision(Frozen):
    id: str
    record: DecisionRecord
    owner_project_id: str

    @property
    def control_id(self) -> str:
        """The `ControlDeviation.control_id` a record names to deviate from this decision."""
        return f"{DEVIATION_PREFIX}{self.id}"


class Interface(Frozen):
    id: str
    provider_project_id: str
    consumer_project_id: str
    description: str
    contract: str = ""


class ProgramProject(Frozen):
    project_id: str
    title: str
    scope: str
    status: ProjectStatus = "planned"
    depends_on: list[str] = []
    latest_version: int | None = None


class Program(Frozen):
    id: str
    org_id: str
    goal: str
    projects: list[ProgramProject] = []
    shared_decisions: list[SharedDecision] = []
    interfaces: list[Interface] = []

    def project(self, project_id: str) -> ProgramProject | None:
        return next((p for p in self.projects if p.project_id == project_id), None)
