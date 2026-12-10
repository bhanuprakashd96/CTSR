from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.cloud.collector import collect
from csa.cloud.design_agent import precheck
from csa.context import RunContext
from csa.schemas.decision import Alternative, DecisionRecord
from csa.schemas.profile import OrgProfile
from tests.cloud.conftest import (
    DOC,
    ORG,
    PROJECT,
    community_ev,
    design_files,
    ev,
    failure_mode,
    ledger,
    rec,
    record,
)

VERTEX_PAGE = "https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash"
GEMINI_PAGE = "https://ai.google.dev/gemini-api/docs/models"


async def check(ctx: RunContext, records: list[DecisionRecord], **kw: Any) -> list[str]:
    store = kw.pop("store", InMemoryStore())
    return await precheck(
        records,
        ctx,
        OrgProfile(),
        cloud="gcp",
        library=[],
        store=store,
        org_id=ORG,
        project_id=PROJECT,
        **kw,
    )


async def test_precheck_sends_community_only_limit_back_for_verification(
    make_ctx: Callable[..., RunContext],
) -> None:
    limit = community_ev(
        "quota", claim="Pub/Sub publishes 10k msgs/s per topic", verification="community_unverified"
    )
    r = record("D-q", "quotas_limits", evidence=[ev("docs"), ev("launch_stage"), limit])
    defects = await check(make_ctx(), [r])
    assert "D-q: quota rests only on community sources; confirm it on an official page" in defects
    assert any("community_unverified; run verify_claim" in d for d in defects)


async def test_conflicting_community_claim_must_use_official_value(
    make_ctx: Callable[..., RunContext],
) -> None:
    store = InMemoryStore()
    await ledger(store, DOC)
    clash = ev("docs", DOC, claim="max 100 connections", verification="conflicts_official")
    r = record("D-c", "operational_db", evidence=[clash, ev("launch_stage")])
    defects = await check(make_ctx(), [r], store=store)
    assert any("conflicts with an official source; use the official value" in d for d in defects)


async def test_community_pattern_in_fmea_is_accepted_without_official_backing(
    make_ctx: Callable[..., RunContext],
) -> None:
    fm = failure_mode("F-pattern", "D-db")
    fm["evidence"] = [community_ev("docs", claim="retry storms follow zone failovers")]
    files = design_files([rec("D-db", "operational_db")])
    files["/fmea.json"] = json.dumps({"failure_modes": [fm], "not_applicable": []})
    found = collect(files)
    assert found.defects == [] and found.failure_modes[0].evidence[0].tier == "community"
    assert await check(make_ctx(), found.records) == []


async def test_precheck_flags_missing_price_and_undefended_preview(
    make_ctx: Callable[..., RunContext],
) -> None:
    preview = record(
        "D-p",
        "vector_db",
        catalog_ids=["Vertex AI Vector Search"],
        launch_stage="preview",
        chosen="Vector Search 2.0",
    )
    defended = record(
        "D-ok",
        "caching",
        launch_stage="preview",
        why="Preview is acceptable: internal pilot with a GA fallback.",
    )
    defects = await check(make_ctx(), [preview, defended])
    assert "D-p: missing price evidence" in defects
    assert any(d.startswith("D-p: preview-stage pick") for d in defects)
    assert not any(d.startswith("D-ok") for d in defects)


async def test_precheck_flags_model_record_without_model_page_evidence(
    make_ctx: Callable[..., RunContext],
) -> None:
    bare = record("D-m", "models", chosen="Gemini 2.5 Flash", model_surface="vertex_ai")
    defects = await check(make_ctx(), [bare])
    assert "D-m: missing model evidence" in defects
    assert "D-m: no model evidence from the chosen surface vertex_ai" in defects
    assert "D-m: Google model needs gemini_api model-page evidence" in defects

    store = InMemoryStore()
    await ledger(store, VERTEX_PAGE, GEMINI_PAGE)
    both = record(
        "D-m",
        "models",
        chosen="Gemini 2.5 Flash",
        model_surface="vertex_ai",
        why="Vertex AI for enterprise quotas and regions",
        evidence=[
            ev("docs"),
            ev("launch_stage"),
            ev("model", VERTEX_PAGE, surface="vertex_ai", quote="Gemini 2.5 Flash"),
            ev("model", GEMINI_PAGE, surface="gemini_api", quote="Gemini 2.5 Flash"),
        ],
    )
    assert await check(make_ctx(), [both], store=store) == []


async def test_precheck_flags_unknown_requirement_and_hard_guardrail(
    make_ctx: Callable[..., RunContext],
) -> None:
    r = record("D-f", "compute_model", chosen="Cloud Functions", requirement_ids=["R-9"])
    defects = await precheck(
        [r],
        make_ctx(),
        OrgProfile(banned_services=["Cloud Functions"]),
        cloud="gcp",
        library=[],
        requirement_ids={"R-1"},
        store=InMemoryStore(),
        org_id=ORG,
        project_id=PROJECT,
    )
    assert "D-f: unknown requirement id R-9" in defects
    assert any(
        d.startswith("D-f: hard guardrail violated: banned_service:Cloud Functions")
        for d in defects
    )


async def test_precheck_flags_a_rejection_reason_too_thin_to_explain_the_choice(
    make_ctx: Callable[..., RunContext],
) -> None:
    thin = Alternative(name="Wiki pages only", why_rejected="Drift without review.")
    full = Alternative(name="GKE", why_rejected="needs a platform team nobody here has")
    r = record("D-r", "runbooks", alternatives=[thin, full])
    defects = await check(make_ctx(), [r])
    assert [d for d in defects if "too thin" in d] == [
        "D-r: why_rejected for 'Wiki pages only' is too thin; name the requirement, "
        "constraint or cost it fails"
    ]


async def test_precheck_sends_back_a_page_fact_cited_without_a_quote(
    make_ctx: Callable[..., RunContext],
) -> None:
    page = "https://learn.microsoft.com/en-us/azure/reliability/regions-list"
    region = ev("region", page, claim="westeurope has availability zones")
    r = record("D-z", "regions_residency", evidence=[ev("docs"), ev("launch_stage"), region])
    defects = await check(make_ctx(), [r])
    assert any(
        d.startswith("D-z: factual claim") and "without a verbatim quote" in d for d in defects
    )
