"""Review objections, arbiter rulings and the run manifest."""

from __future__ import annotations

from typing import Literal

from csa.schemas.base import Frozen
from csa.schemas.decision import Evidence


class Objection(Frozen):
    id: str
    raised_by: str
    record_id: str | None = None
    target: str | None = None
    text: str
    evidence: list[Evidence]
    is_human: bool = False
    severity: Literal["must", "should"] = "should"


class Ruling(Frozen):
    objection_id: str
    outcome: Literal["upheld", "revise", "overruled"]
    reasoning: str
    rebuttal: str | None = None
    dissent: list[str] = []


class RunManifest(Frozen):
    models: dict[str, str]
    prompts: dict[str, str]
    skills: dict[str, str]
    standards: dict[str, str]
    source_maps: dict[str, str]
    config_hash: str
    packages: dict[str, str]
