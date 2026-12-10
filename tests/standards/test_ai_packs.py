"""The AI governance packs: on by default for AI areas, and the high-risk pack by regime."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.schemas.profile import OrgProfile
from csa.stages.framing import HIGH_RISK_REGIME
from csa.standards.conformance import ControlAssessment, validate_assessment
from csa.standards.guardrails import guardrails_for
from csa.standards.library import load_library

AI_PACKS = {"eu-ai-act", "nist-ai-rmf", "iso-42001", "owasp-llm-top10", "mitre-atlas"}


async def test_ai_packs_guard_ai_areas_and_stay_out_of_other_prompts(s: Settings) -> None:
    library = await load_library(s, OrgProfile(), InMemoryStore(), "default")
    assert AI_PACKS <= {p.id for p in library}
    assert "eu-ai-act-high-risk" not in {p.id for p in library}

    ai = guardrails_for(library, stage="cloud_design", areas=["human_oversight", "guardrails"])
    assert "owasp-llm:LLM01" in ai and "nist-ai-rmf:GAI-infosec" in ai
    plain = guardrails_for(library, stage="cloud_design", areas=["operational_db"])
    assert not any(f"{pid}:" in plain for pid in ("owasp-llm", "eu-ai-act", "nist-ai-rmf"))


async def test_high_risk_regime_switches_on_must_controls(s: Settings) -> None:
    profile = OrgProfile(compliance=[HIGH_RISK_REGIME])
    library = await load_library(s, profile, InMemoryStore(), "default")
    high = next(p for p in library if p.id == "eu-ai-act-high-risk")
    assert {c.severity for c in high.controls} == {"must"}
    section = guardrails_for(library, stage="cloud_design", areas=["human_oversight"])
    assert "[MUST] eu-ai-act-hr:art14" in section


def test_an_unassessed_must_control_does_not_count() -> None:
    met = ControlAssessment(pack_id="eu-ai-act-high-risk", control_id="eu-ai-act-hr:art14",
                            status="met")  # fmt: skip
    assert validate_assessment(met)
