"""Live design runs against real models and sources. Run with `CSA_LIVE=1 uv run pytest -m live
tests/cloud`; they need GOOGLE_API_KEY, model ids in CSA__MODELS__* and ADC for Vertex."""

from __future__ import annotations

import os
from functools import partial
from typing import Any

import google.auth
import pytest
from google.auth.exceptions import DefaultCredentialsError
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from csa.cloud.design_agent import cloud_design_node, default_design_agent_factory
from csa.config import load_settings
from csa.context import build_context
from csa.graph.state import DesignState
from csa.grounding.evidence import all_vendor_hosts, load_vendors
from csa.grounding.source_map import load_source_maps
from csa.grounding.tools import GroundingTools
from csa.hooks.stack import middleware_for
from csa.prompts import PromptRegistry
from csa.requirements.model import Requirement
from csa.schemas.decision import COVERAGE_GROUPS, UNVERIFIED, CoverageArea
from csa.schemas.design import CloudDesign
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from csa.standards.library import load_library
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.live


def _has_gcp_credentials() -> bool:
    if not os.environ.get("GOOGLE_API_KEY"):
        return False
    try:
        google.auth.default()
    except DefaultCredentialsError:
        return False
    return True


needs_gcp_credentials = pytest.mark.skipif(
    not _has_gcp_credentials(), reason="no GOOGLE_API_KEY or GCP ADC"
)


async def design_for(requirement: str) -> CloudDesign:
    os.chdir(REPO_ROOT)
    s = load_settings(REPO_ROOT / "config" / "csa.yaml", os.environ)
    maps = load_source_maps(s.paths.sources_dir)
    vendors = load_vendors(s.paths.vendors)
    tools = (await GroundingTools.create_all(s, source_maps=maps, vendors=vendors))["gcp"]
    ctx = build_context(
        s,
        middleware_for=partial(middleware_for, vendor_hosts=all_vendor_hosts(vendors)),
        tools={"gcp": tools},
        design_agent_factory=default_design_agent_factory,
        library_for=lambda store, profile, org: load_library(s, profile, store, org),
        skills=SkillRegistry(s),
        prompts=PromptRegistry(),
        source_maps=maps,
    )
    g = StateGraph(DesignState)
    g.add_node("cloud_design", partial(cloud_design_node, ctx=ctx))
    for after in ("cost_review", "compliance_gate"):
        g.add_node(after, lambda _: {})
        g.add_edge(after, END)
    g.add_edge(START, "cloud_design")
    state: dict[str, Any] = {
        "org_id": "default",
        "project_id": "live",
        "requirement": requirement,
        "profile": OrgProfile(),
        "requirements": [
            Requirement(
                id="R-1",
                text=requirement,
                kind="functional",
                status="active",
                project_id="live",
                history=[],
            )
        ],
    }
    try:
        out = await g.compile(store=InMemoryStore()).ainvoke(state, {"recursion_limit": 1000})
    finally:
        await tools.aclose()
    return out["design"]  # type: ignore[no-any-return]


@needs_gcp_credentials
async def test_faq_chatbot_covers_every_group_with_official_evidence() -> None:
    design = await design_for("An internal FAQ chatbot for 200 employees.")
    layers = {r.layer for r in design.records}
    for group, areas in COVERAGE_GROUPS.items():
        assert layers & set(areas), f"no records for group {group}"
    for r in design.records:
        for e in r.evidence:
            assert e.tier == "official" or e.source_url == UNVERIFIED, (r.id, e.source_url)
    assert [v.kind for v in design.views].count("overview") == 1


@needs_gcp_credentials
async def test_named_video_model_cites_both_surfaces() -> None:
    design = await design_for(
        "Generate 8-second product videos from catalogue photos using Veo 3 for our web shop."
    )
    models = [r for r in design.records if r.layer == CoverageArea.models and not r.not_needed]
    assert models
    veo = next(r for r in models if "veo" in r.chosen.lower())
    surfaces = {e.surface for e in veo.evidence if e.kind == "model"}
    assert {"vertex_ai", "gemini_api"} <= surfaces
    assert veo.model_surface in ("vertex_ai", "gemini_api")
