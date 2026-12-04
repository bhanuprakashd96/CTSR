"""Organization profile (guardrails) and its YAML/JSON loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from csa.schemas.base import Frozen


class OrgProfile(Frozen):
    identity_provider: str | None = None
    approved_regions: list[str] = []
    compliance: list[str] = []
    preferred_services: list[str] = []
    banned_services: list[str] = []
    banned_licenses: list[str] = []
    sops: list[str] = []
    budget_monthly_usd: float | None = None
    budget_one_time_usd: float | None = None
    discounts: dict[str, float] = {}
    team_skills: list[str] = []
    rto_rpo_standards: dict[str, str] = {}
    tagging_rules: list[str] = []
    external_stakeholder_title: str = "Client stakeholder"


def _inline_sop(entry: str, base: Path) -> str:
    if "\n" in entry:
        return entry
    try:
        candidate = base / entry
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except (OSError, ValueError):
        pass  # not a usable path (too long, NUL byte): treat as inline text
    return entry


def load_profile(path: str | Path) -> OrgProfile:
    """Load a YAML/JSON profile; SOP entries naming a file (relative to it) are inlined."""
    p = Path(path)
    raw: Any = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: profile must be a mapping")
    raw["sops"] = [_inline_sop(str(s), p.parent) for s in raw.get("sops") or []]
    return OrgProfile.model_validate(raw)
