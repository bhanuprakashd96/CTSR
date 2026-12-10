from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langgraph.graph.state import CompiledStateGraph

from csa.cloud import design_agent
from csa.cloud.design_agent import agent_skill_files, default_design_agent_factory
from csa.cloud.specialists import design_groups, specialist_specs
from csa.config import Settings
from csa.context import RunContext
from csa.grounding.source_map import SourceMap
from csa.hooks.audit import AuditMiddleware
from csa.runtime.attempts import AttemptBudgetMiddleware, client_timeout
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea
from csa.schemas.profile import OrgProfile
from tests.conftest import REPO_ROOT
from tests.grounding.test_aws_backend import box
from tests.grounding.test_azure_backend import box as azure_box
from tests.standards.conftest import control, pack

PROFILE = OrgProfile(approved_regions=["europe-west1"], banned_services=["Cloud Functions"])
LIBRARY = [pack("wa", [control("wa:db", "must", applies_to=["operational_db"])], stages=[])]


def specs(ctx: RunContext, areas: Any = None, **kw: Any) -> list[dict[str, Any]]:
    return specialist_specs(ctx, "gcp", areas, profile=PROFILE, library=LIBRARY, **kw)


def test_one_specialist_per_group_with_fast_model_skills_sources_and_guardrails(
    make_ctx: Callable[..., RunContext], s: Settings
) -> None:
    ctx = make_ctx()
    found = specs(ctx, shared=["program uses Cloud Run everywhere"])
    assert [sp["name"] for sp in found] == list(design_groups(ctx))
    data = next(sp for sp in found if sp["name"] == "data")
    assert data["model"].model == "fast-x"
    assert data["model"].timeout == client_timeout(s, "data")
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
    skill_paths = agent_skill_files(ctx, "gcp", None)
    for group in design_groups(ctx):
        assert f"/skills/{group}/official-source-research/SKILL.md" in skill_paths
    assert "/skills/gcp_lead/fmea/SKILL.md" in skill_paths


def test_specialist_prompts_share_one_prefix_and_end_with_their_group(
    make_ctx: Callable[..., RunContext],
) -> None:
    """Shared sections come first so a provider prompt cache can reuse them across
    specialists; only the group-specific tail differs."""
    prompts = [sp["system_prompt"] for sp in specs(make_ctx(), shared=["uses Cloud Run"])]
    shared = os.path.commonprefix(prompts)
    for text in ("Model memory is never evidence", "europe-west1", "uses Cloud Run"):
        assert text in shared
    assert "Areas:" not in shared and "wa:db" not in shared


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
    skill_paths = agent_skill_files(ctx, "gcp", [CoverageArea.vector_db])
    assert {p.split("/")[2] for p in skill_paths} == {"gcp_lead", "data"}


def test_factory_builds_lead_without_checkpointer_and_with_budget_first(
    make_ctx: Callable[..., RunContext], s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(design_agent, "create_deep_agent", lambda **kw: seen.update(kw) or "agent")
    ctx = make_ctx()
    assert (
        default_design_agent_factory(ctx, "gcp", ["cdn"], profile=PROFILE, library=LIBRARY)
        == "agent"
    )
    assert seen["checkpointer"] is False
    assert seen["model"].model == "reasoning-x"
    assert seen["model"].timeout == client_timeout(s, "gcp_lead")
    assert isinstance(seen["middleware"][0], AttemptBudgetMiddleware)
    assert [sp["name"] for sp in seen["subagents"]] == ["compute_infra"]  # absorbs edge
    assert seen["skills"] == ["/skills/gcp_lead/"]
    assert "gcp_model_catalog" in {t.name for t in seen["tools"]}
    assert "- compute_infra" in seen["system_prompt"] and "/fmea.json" in seen["system_prompt"]


def test_factory_compiles_a_real_deep_agent(make_ctx: Callable[..., RunContext]) -> None:
    agent = default_design_agent_factory(make_ctx(), "gcp", None, profile=PROFILE, library=LIBRARY)
    assert isinstance(agent, CompiledStateGraph)


def aws_ctx(make_ctx: Callable[..., RunContext], s: Settings) -> RunContext:
    aws_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "aws.yaml")
    return make_ctx(
        tools={"aws": box(s, httpx.AsyncClient())},
        source_maps={"aws": aws_map},
    )


def test_specialist_cloud_section_names_the_provider(
    make_ctx: Callable[..., RunContext], s: Settings
) -> None:
    ctx = aws_ctx(make_ctx, s)
    found = specialist_specs(ctx, "aws", ["models"], profile=PROFILE, library=LIBRARY)
    [ai] = found
    assert ai["description"].startswith("AWS specialist for the ai_platform")
    prompt = ai["system_prompt"]
    assert 'provider="aws"' in prompt and "bedrock" in prompt
    assert "Google" not in prompt and "vertex" not in prompt.lower()
    names = {t.name for t in ai["tools"]}
    assert {"search_aws_docs", "aws_price_lookup", "aws_model_catalog"} <= names
    assert not any("gcp" in n for n in names)


def test_aws_factory_builds_the_aws_lead(
    make_ctx: Callable[..., RunContext], s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(design_agent, "create_deep_agent", lambda **kw: seen.update(kw) or "agent")
    ctx = aws_ctx(make_ctx, s)
    default_design_agent_factory(ctx, "aws", ["cdn"], profile=PROFILE, library=LIBRARY)
    assert seen["skills"] == ["/skills/aws_lead/"]
    assert "lead AWS solution architect" in seen["system_prompt"]
    assert "Google" not in seen["system_prompt"]
    assert "aws_model_catalog" in {t.name for t in seen["tools"]}


def azure_ctx(make_ctx: Callable[..., RunContext], s: Settings) -> RunContext:
    azure_map = SourceMap.load(REPO_ROOT / "config" / "sources" / "azure.yaml")
    tools, _ = azure_box(s)
    return make_ctx(tools={"azure": tools}, source_maps={"azure": azure_map})


def test_azure_specialist_gets_azure_tools_and_prompt(
    make_ctx: Callable[..., RunContext], s: Settings
) -> None:
    [ai] = specialist_specs(
        azure_ctx(make_ctx, s), "azure", ["models"], profile=PROFILE, library=LIBRARY
    )
    assert ai["description"].startswith("Azure specialist for the ai_platform")
    prompt = ai["system_prompt"]
    assert 'provider="azure"' in prompt and "azure_foundry" in prompt
    assert "Google" not in prompt and "vertex" not in prompt.lower()
    names = {t.name for t in ai["tools"]}
    assert {"search_azure_docs", "azure_price_lookup", "azure_model_catalog"} <= names
    assert not any("gcp" in n or "aws" in n for n in names)


def test_azure_factory_builds_the_azure_lead(
    make_ctx: Callable[..., RunContext], s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(design_agent, "create_deep_agent", lambda **kw: seen.update(kw) or "agent")
    default_design_agent_factory(
        azure_ctx(make_ctx, s), "azure", ["cdn"], profile=PROFILE, library=LIBRARY
    )
    assert seen["skills"] == ["/skills/azure_lead/"]
    assert "lead Azure solution architect" in seen["system_prompt"]
    assert "Google" not in seen["system_prompt"] and "AWS" not in seen["system_prompt"]
    assert "azure_model_catalog" in {t.name for t in seen["tools"]}


def _with_cache(ctx: RunContext, **fields: Any) -> RunContext:
    settings = ctx.settings.model_copy(
        update={"cache": ctx.settings.cache.model_copy(update=fields)}
    )
    return dataclasses.replace(ctx, settings=settings)


def test_design_agents_use_the_deepagents_summarizer_unless_a_trigger_is_set(
    make_ctx: Callable[..., RunContext],
) -> None:
    from langchain.agents.middleware import SummarizationMiddleware

    from csa.cloud.specialists import agent_middleware

    ctx = _with_cache(make_ctx(), summarize_trigger_tokens=None)
    assert not any(
        isinstance(m, SummarizationMiddleware) for m in agent_middleware(ctx, "data", "fast")
    )
    tuned = _with_cache(ctx, summarize_trigger_tokens=50_000, summarize_keep_messages=8)
    [summarizer] = [
        m for m in agent_middleware(tuned, "data", "fast") if isinstance(m, SummarizationMiddleware)
    ]
    assert summarizer.trigger == ("tokens", 50_000) and summarizer.keep == ("messages", 8)


def _task_request(name: str = "task", group: str = "resilience") -> Any:
    from langchain.agents.middleware.types import ToolCallRequest

    call = {"name": name, "args": {"subagent_type": group, "description": "x"}, "id": "c1"}
    return ToolCallRequest(tool_call=call, tool=None, state={}, runtime=None)  # type: ignore[arg-type]


async def test_a_failed_specialist_returns_an_error_to_the_lead_instead_of_ending_the_design() -> (
    None
):
    from csa.cloud.specialists import SpecialistFailureMiddleware
    from csa.runtime.attempts import AllModelsFailed

    async def failing(_: Any) -> Any:
        raise AllModelsFailed("resilience", "OpenAIRateLimitError: 429 overloaded")

    msg = await SpecialistFailureMiddleware().awrap_tool_call(_task_request(), failing)
    assert msg.status == "error" and msg.tool_call_id == "c1"
    assert "resilience" in msg.text and "again now" in msg.text
    assert "decision files are kept" in msg.text


@pytest.mark.parametrize(
    "name, error",
    [("task", ValueError("bug")), ("web_fetch", None)],
)
async def test_other_failures_still_propagate(name: str, error: Exception | None) -> None:
    from csa.cloud.specialists import SpecialistFailureMiddleware
    from csa.runtime.attempts import AllModelsFailed

    raised = error or AllModelsFailed("lead", "429")

    async def failing(_: Any) -> Any:
        raise raised

    with pytest.raises(type(raised)):
        await SpecialistFailureMiddleware().awrap_tool_call(_task_request(name), failing)


def test_lead_isolates_specialist_failures(
    make_ctx: Callable[..., RunContext], monkeypatch: pytest.MonkeyPatch
) -> None:
    from csa.cloud.specialists import SpecialistFailureMiddleware

    seen: dict[str, Any] = {}
    monkeypatch.setattr(design_agent, "create_deep_agent", lambda **kw: seen.update(kw) or "agent")
    default_design_agent_factory(make_ctx(), "gcp", ["cdn"], profile=PROFILE, library=LIBRARY)
    assert any(isinstance(m, SpecialistFailureMiddleware) for m in seen["middleware"])
    assert not any(
        isinstance(m, SpecialistFailureMiddleware)
        for sp in seen["subagents"]
        for m in sp["middleware"]
    )


def _with(ctx: RunContext, **sections: Any) -> RunContext:
    update = {k: getattr(ctx.settings, k).model_copy(update=v) for k, v in sections.items()}
    return dataclasses.replace(ctx, settings=ctx.settings.model_copy(update=update))


def test_merged_groups_run_one_specialist_over_all_their_areas(
    make_ctx: Callable[..., RunContext],
) -> None:
    ctx = _with(make_ctx(), design={"specialist_merges": {"delivery": ("quality", "output")}})
    found = {sp["name"]: sp for sp in specs(ctx)}
    assert "quality" not in found and "output" not in found
    assert len(found) == len(COVERAGE_GROUPS) - 2
    prompt = found["delivery"]["system_prompt"]
    assert all(a.value in prompt for a in (CoverageArea("ci_cd"), CoverageArea("output_delivery")))
    assert [sp["name"] for sp in specs(ctx, ["testing_strategy"])] == ["delivery"]


def test_merges_must_name_known_groups_once(s: Settings) -> None:
    from pydantic import ValidationError

    from csa.config import Design

    with pytest.raises(ValidationError, match="unknown"):
        Design(specialist_merges={"delivery": ("nope",)})
    with pytest.raises(ValidationError, match="only one merge"):
        Design(specialist_merges={"delivery": ("quality",), "operations": ("quality",)})


def test_revising_specialists_only_get_the_revision_tools(
    make_ctx: Callable[..., RunContext],
) -> None:
    ctx = _with(make_ctx(), resilience={"revision_tools": None})
    research = {t.name for t in specs(ctx, ["cdn"])[0]["tools"]}
    assert {t.name for t in specs(ctx, ["cdn"], revising=True)[0]["tools"]} == research
    narrowed = _with(ctx, resilience={"revision_tools": ("fetch_official_page", "verify_claim")})
    revising = {t.name for t in specs(narrowed, ["cdn"], revising=True)[0]["tools"]}
    assert revising == research & {"fetch_official_page", "verify_claim"} and revising
    assert {t.name for t in specs(narrowed, ["cdn"])[0]["tools"]} == research


def test_compact_sources_lists_pages_and_points_to_the_lookup(
    make_ctx: Callable[..., RunContext],
) -> None:
    from csa.cloud.specialists import sources_section

    gcp = make_ctx().source_maps["gcp"]
    areas = [CoverageArea("operational_db")]
    full = sources_section(gcp, areas)
    short = sources_section(gcp, areas, compact=True)
    assert "source_map_lookup(area)" in short and "cite as" not in short
    assert len(short) < len(full)
    for entry in gcp.entries_for(areas[0]):
        assert entry.url_pattern in short


def test_every_specialist_gets_the_outline(make_ctx: Callable[..., RunContext]) -> None:
    found = specs(make_ctx(), ["operational_db"], outline="## Architecture outline\n- db")
    assert found and all("## Architecture outline" in sp["system_prompt"] for sp in found)
    assert all("## Architecture outline" not in sp["system_prompt"] for sp in specs(make_ctx()))
