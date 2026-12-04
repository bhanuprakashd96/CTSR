"""Standards pack schema: packs of controls, each cited to a source on a standards host."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import ValidationError, model_validator

from csa.schemas.base import Frozen
from csa.schemas.decision import CoverageArea

CHECK_TYPES = frozenset(
    {"banned_service", "banned_license", "region_in", "required_area", "launch_stage_ga"}
)


REQUIRED_CHECK_KEYS = {
    "banned_service": "services",
    "banned_license": "licenses",
    "required_area": "area",
}


class SourceDoc(Frozen):
    url: str
    retrieved_at: datetime
    sha256: str
    path: str
    media_type: str


class Control(Frozen):
    id: str
    title: str
    summary: str
    applies_to: list[CoverageArea]
    source_url: str
    severity: Literal["must", "should"] = "should"
    check: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_is_well_formed(self) -> Self:
        if self.check is None:
            return self
        kind = self.check.get("type")
        if kind not in CHECK_TYPES:
            raise ValueError(f"check type must be one of {sorted(CHECK_TYPES)}: {self.check}")
        key = REQUIRED_CHECK_KEYS.get(kind)
        if key and not self.check.get(key):
            raise ValueError(f"check {kind} requires {key!r}")
        if kind == "required_area":
            CoverageArea(self.check["area"])
        return self


class StandardsPack(Frozen):
    id: str
    name: str
    version: str
    pack_build: str
    scope: Literal["global", "enterprise"]
    owner_role: str
    stages: list[str]
    controls: list[Control]
    sources: list[SourceDoc]
    overrides: list[str] = []
    regime: str | None = None  # profile.compliance entry that switches a global pack on

    @model_validator(mode="after")
    def _control_ids_are_unique(self) -> Self:
        ids = [c.id for c in self.controls]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate control ids in pack {self.id}: {dupes}")
        return self


def load_pack(path: str | Path) -> StandardsPack:
    """Read one pack YAML; the error names the file."""
    p = Path(path)
    try:
        return StandardsPack.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
    except (ValidationError, yaml.YAMLError) as e:
        raise ValueError(f"invalid standards pack {p}: {e}") from e
