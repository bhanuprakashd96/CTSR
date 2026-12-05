from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from langgraph.graph.state import CompiledStateGraph

from csa.cloud import gcp_agent
from csa.cloud.gcp_agent import LEAD, agent_skill_files, default_design_agent_factory
from csa.cloud.specialists import specialist_specs
from csa.config import Settings
from csa.context import RunContext
from csa.hooks.audit import AuditMiddleware
from csa.runtime.attempts import AttemptBudgetMiddleware
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea
from csa.schemas.profile import OrgProfile
from tests.standards.conftest import control, pack

PROFILE = OrgProfile(approved_regions=["europe-west1"], banned_services=["Cloud Functions"])
LIBRARY = [pack("wa", [control("wa:db", "must", applies_to=["operational_db"])], stages=[])]


def specs(ctx: RunContext, areas: Any = None, **kw: Any) -> list[dict[str, Any]]:
    return specialist_specs(ctx, areas, cloud="gcp", profile=PROFILE, library=LIBRARY, **kw)


def test_one_specialist_per_group_with_fast_model_skills_sources_and_guardrails(
    make_ctx: Callable[..., RunContext], s: Settings
) -> None:
    ctx = make_ctx()
    found = specs(ctx, shared=["program uses Cloud Run everywhere"])
    assert [sp["name"] for sp in found] == list(COVERAGE_GROUPS)
    data = next(sp for sp in found if sp["name"] == "data")
    assert data["model"].model == "fast-x"
    assert data["model"].timeout == s.resilience.model_timeout_s
    assert isinstance(data["middleware"][0], AttemptBudgetMiddleware)
    assert any(isinstance(m, AuditMiddleware) for m in data["middleware"])
    assert data["skills"] == ["/skills/data/"]
    names = {t.name for t in data["tools"]}
    assert {"verify_claim", "fetch_official_page"} <= names and "gcp_model_catalog" not in names
    prompt = data["system_prompt"]
    assert "Areas: operational_db, analytical_db" in prompt
    assert "https://cloud.google.com/{product}/docs" in prompt
    assert "wa:db" in prompt and "europe-west1" in prompt and "Cloud Functions" in prompt
    assert "program uses Cloud Run everywhere" in prompt
    assert "Model memory is never evidence" in prompt
    skill_paths = agent_skill_files(ctx, None)
    for group in COVERAGE_GROUPS:
        assert f"/skills/{group}/official-source-research/SKILL.md" in skill_paths
    assert f"/skills/{LEAD}/fmea/SKILL.md" in skill_paths


def test_models_specialist_prompt_lists_vertex_and_gemini_api_pages(
    make_ctx: Callable[..., RunContext],
) -> None:
    [ai] = specs(make_ctx(), ["models"])
    assert ai["name"] == "ai_platform"
    prompt = ai["system_prompt"]
    assert "https://cloud.google.com/vertex-ai/generative-ai/docs/models/{model_slug}" in prompt
    assert "https://ai.google.dev/gemini-api/docs/models" in prompt
    assert "surface vertex_ai" in prompt and "surface gemini_api" in prompt
    assert "gcp_model_catalog" in {t.name for t in ai["tools"]}


def test_rerun_limits_specialists_to_affected_groups(
    make_ctx: Callable[..., RunContext],
) -> None:
    ctx = make_ctx()
    found = specs(ctx, [CoverageArea.vector_db, "monitoring", "operational_db"])
    assert [sp["name"] for sp in found] == ["data", "operations"]
    skill_paths = agent_skill_files(ctx, [CoverageArea.vector_db])
    assert {p.split("/")[2] for p in skill_paths} == {LEAD, "data"}


def test_factory_builds_lead_without_checkpointer_and_with_budget_first(
    make_ctx: Callable[..., RunContext], s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(gcp_agent, "create_deep_agent", lambda **kw: seen.update(kw) or "agent")
    ctx = make_ctx()
    assert (
        default_design_agent_factory(ctx, ["cdn"], cloud="gcp", profile=PROFILE, library=LIBRARY)
        == "agent"
    )
    assert seen["checkpointer"] is False
    assert seen["model"].model == "reasoning-x"
    assert seen["model"].timeout == s.resilience.model_timeout_s
    assert isinstance(seen["middleware"][0], AttemptBudgetMiddleware)
    assert [sp["name"] for sp in seen["subagents"]] == ["edge"]
    assert seen["skills"] == ["/skills/gcp_lead/"]
    assert "gcp_model_catalog" in {t.name for t in seen["tools"]}
    assert "- edge" in seen["system_prompt"] and "/fmea.json" in seen["system_prompt"]


def test_factory_compiles_a_real_deep_agent(make_ctx: Callable[..., RunContext]) -> None:
    agent = default_design_agent_factory(
        make_ctx(), None, cloud="gcp", profile=PROFILE, library=LIBRARY
    )
    assert isinstance(agent, CompiledStateGraph)
