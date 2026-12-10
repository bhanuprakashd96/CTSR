from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from csa.cloud.outline import draft_outline, mismatch_defects, outline_defects
from csa.context import RunContext
from csa.schemas.outline import ArchitectureOutline, OutlineComponent
from csa.schemas.profile import OrgProfile
from tests.cloud.conftest import design_files, rec, record
from tests.cloud.test_node import Factory, SequencedDesignAgent, run
from tests.fakes import FakeAgentRunner

PROFILE = OrgProfile(approved_regions=["europe-west1"], banned_services=["Cloud Functions"])


def outline(service: str = "Cloud SQL for PostgreSQL", region: str = "europe-west1") -> Any:
    return ArchitectureOutline(
        components=[
            OutlineComponent(name="db", service=service, area="operational_db", purpose="FAQ store")
        ],
        regions=[region],
        integration_style="sync",
        flows=["user -> api -> db"],
    )


def with_outline_first(ctx: RunContext) -> RunContext:
    design = ctx.settings.design.model_copy(update={"outline_first": True})
    return dataclasses.replace(ctx, settings=ctx.settings.model_copy(update={"design": design}))


def test_outline_defects_flag_banned_services_and_unapproved_regions() -> None:
    assert outline_defects(outline(), PROFILE) == []
    found = outline_defects(outline("Cloud Functions", "us-central1"), PROFILE)
    assert found == [
        "db: Cloud Functions is a banned service",
        "region us-central1 is not approved",
    ]
    assert outline_defects(outline(region="us-central1"), OrgProfile()) == []


async def test_draft_outline_repairs_once_and_reports_what_remains(
    make_ctx: Callable[..., RunContext],
) -> None:
    runner = FakeAgentRunner({"gcp_lead": [outline("Cloud Functions"), outline()]})
    ctx = make_ctx(runner=runner)
    lessons = "## Lessons from earlier runs\n- compute_model: run"
    got, defects = await draft_outline({"requirement": "FAQ bot"}, ctx, "gcp", PROFILE, lessons)
    assert got == outline() and defects == []
    assert len(runner.calls) == 2
    assert "Cloud Functions is a banned service" in runner.calls[1][2]
    assert all(lessons in call[2] for call in runner.calls)

    runner = FakeAgentRunner({"gcp_lead": [outline("Cloud Functions")] * 2})
    _, defects = await draft_outline({}, make_ctx(runner=runner), "gcp", PROFILE)
    assert defects == ["db: Cloud Functions is a banned service"]


def test_mismatch_needs_the_outline_service_or_a_stated_change() -> None:
    plan = outline()
    same = record("D-1", "operational_db", chosen="Cloud SQL for PostgreSQL")
    other = record("D-2", "operational_db", chosen="Firestore")
    noted = record("D-3", "operational_db", chosen="Firestore", why="Outline change: docs fit")
    unplanned = record("D-4", "compute_model", chosen="Cloud Run")
    assert mismatch_defects([same, noted, unplanned], plan) == []
    [defect] = mismatch_defects([other], plan)
    assert defect.startswith("D-2: chooses 'Firestore' for operational_db")
    assert mismatch_defects([other], None) == []


async def test_node_drafts_the_outline_shares_it_and_reasks_on_a_mismatch(
    make_ctx: Callable[..., RunContext],
) -> None:
    agent = SequencedDesignAgent(
        design_files([rec("D-db", "operational_db", chosen="Firestore")], tag="a"),
        design_files([rec("D-db", "operational_db")], tag="b"),
    )
    factory = Factory(agent)
    runner = FakeAgentRunner({"gcp_lead": [outline()]})
    ctx = with_outline_first(make_ctx(design_agent_factory=factory, runner=runner))
    out = await run(ctx)
    assert out["outline"] == outline()
    assert "Architecture outline" in factory.calls[0][1]["outline"]
    assert "Architecture outline" in str(agent.inputs[0])
    assert len(agent.inputs) == 2
    assert [r.chosen for r in out["design"].records] == ["Cloud SQL for PostgreSQL"]


async def test_node_skips_the_outline_when_turned_off(
    make_ctx: Callable[..., RunContext],
) -> None:
    factory = Factory(SequencedDesignAgent(design_files([rec("D-db", "operational_db")])))
    out = await run(make_ctx(design_agent_factory=factory, runner=FakeAgentRunner({})))
    assert out["outline"] is None
    assert factory.calls[0][1]["outline"] is None


async def test_an_unreadable_outline_still_designs(
    make_ctx: Callable[..., RunContext],
) -> None:
    from csa.runtime.runner import MalformedModelOutput

    factory = Factory(SequencedDesignAgent(design_files([rec("D-db", "operational_db")])))
    runner = FakeAgentRunner({"gcp_lead": [MalformedModelOutput("gcp_lead", "bad json")]})
    out = await run(with_outline_first(make_ctx(design_agent_factory=factory, runner=runner)))
    assert out["outline"] is None and [r.id for r in out["design"].records] == ["D-db"]
    assert any("designed without one" in n for n in out["stage_notes"])


@pytest.mark.parametrize(
    ("planned", "chosen"),
    [
        ("Azure SQL Database (serverless, free offer or lowest tier)",
         "Azure SQL Database (serverless, lowest vCore tier, auto-pause, Entra-only auth)"),
        ("Microsoft Entra ID managed identity",
         "System-assigned managed identity of the container app, Entra-only auth"),
        ("Azure Monitor Workbooks / Application Insights availability",
         "Azure Monitor workbook with availability test and one availability alert"),
        ("Managed identities for Azure resources",
         "System-assigned managed identity on the web app with contained-user roles"),
        ("Azure Monitor availability test and App Service Health check",
         "/healthz endpoint surfaced by App Service Health check"),
    ],
)  # fmt: skip
def test_a_choice_that_qualifies_the_outline_service_is_not_a_mismatch(
    planned: str, chosen: str
) -> None:
    assert (
        mismatch_defects([record("D-1", "operational_db", chosen=chosen)], outline(planned)) == []
    )


def test_a_different_service_sharing_a_word_is_still_a_mismatch() -> None:
    other = record("D-2", "operational_db", chosen="Azure Database for PostgreSQL")
    assert mismatch_defects([other], outline("Azure SQL Database"))
