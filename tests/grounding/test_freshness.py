from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import respx

from csa.config import Settings
from csa.grounding.freshness import is_stale, revalidate
from csa.grounding.tools import GroundingTools
from csa.schemas.design import CloudDesign
from tests.grounding.conftest import MODEL_PAGE, NOW, RUN_PAGE, evidence, record

MakeTools = Callable[..., GroundingTools]
CATALOG = "https://aiplatform.googleapis.com/v1beta1/publishers/google/models"


def aged(kind: str, days: int, url: str = RUN_PAGE) -> Any:
    return evidence(url, kind, retrieved_at=NOW - timedelta(days=days))


@pytest.mark.parametrize(
    ("kind", "age_days", "stale"),
    [
        ("price", 6, False), ("price", 8, True),
        ("docs", 29, False), ("docs", 31, True),
        ("quota", 31, True), ("sla", 29, False), ("launch_stage", 31, True),
        ("region", 31, True), ("release_notes", 31, True),
        ("model", 6, False), ("model", 8, True),
        ("oss", 31, True), ("oss", 29, False),
        ("standard", 181, True), ("standard", 179, False),
        ("document", 4000, False),
    ],
)  # fmt: skip
def test_is_stale_uses_the_limit_of_each_kind(
    s: Settings, kind: str, age_days: int, stale: bool
) -> None:
    assert is_stale(aged(kind, age_days), s, lambda: NOW) is stale


def test_unverified_never_goes_stale(s: Settings) -> None:
    assert not is_stale(aged("price", 400, "UNVERIFIED"), s, lambda: NOW)


def test_is_stale_defaults_to_the_current_time(s: Settings) -> None:
    fresh = evidence(retrieved_at=datetime.now(UTC))
    assert not is_stale(fresh, s)


def design(*records: Any) -> CloudDesign:
    return CloudDesign(cloud="gcp", records=list(records))


async def test_revalidate_restamps_only_stale_evidence(
    router: respx.MockRouter, make_tools: MakeTools, s: Settings
) -> None:
    router.get(RUN_PAGE).respond(text="Cloud Run is fine")
    fresh = evidence("https://cloud.google.com/run/quotas", "quota")
    rec = record(evidence=[aged("docs", 40), fresh])
    new, flags = await revalidate(design(rec), make_tools(), s, clock=lambda: NOW)
    stale_after, fresh_after = new.records[0].evidence
    assert flags == []
    assert stale_after.retrieved_at > NOW - timedelta(days=1) and stale_after.sha256
    assert fresh_after == fresh
    assert rec.evidence[0].retrieved_at == NOW - timedelta(days=40)


async def test_revalidate_flags_deprecation_near_the_chosen_service(
    router: respx.MockRouter, make_tools: MakeTools, s: Settings
) -> None:
    router.get(RUN_PAGE).respond(text="Cloud Run legacy mode is deprecated and will be removed.")
    unrelated = "https://cloud.google.com/run/other"
    router.get(unrelated).respond(text="Spanner instances were deprecated. " + "x" * 500)
    rec = record(evidence=[aged("docs", 40), aged("docs", 40, unrelated)])
    _, flags = await revalidate(design(rec), make_tools(), s, clock=lambda: NOW)
    assert flags == [f"r1: {RUN_PAGE} mentions 'deprecat' near 'Cloud Run'"]


async def test_revalidate_flags_unreadable_pages_and_keeps_the_evidence(
    router: respx.MockRouter, make_tools: MakeTools, s: Settings
) -> None:
    router.get(RUN_PAGE).respond(404)
    rec = record(evidence=[aged("docs", 40)])
    new, flags = await revalidate(design(rec), make_tools(), s, clock=lambda: NOW)
    assert flags == [f"r1: could not re-validate {RUN_PAGE}"]
    assert new.records[0].evidence == rec.evidence


async def test_revalidate_flags_a_retired_model(
    router: respx.MockRouter, make_tools: MakeTools, s: Settings
) -> None:
    router.get(CATALOG).respond(
        json={"publisherModels": [
            {"name": "publishers/google/models/gemini-1.5-pro", "launchStage": "RETIRED"},
            {"name": "publishers/google/models/gemini-2.5-pro", "launchStage": "GA"},
        ]}
    )  # fmt: skip
    old = record(
        id="m1", layer="models", chosen="gemini-1.5-pro", model_surface="vertex_ai",
        evidence=[evidence(MODEL_PAGE, "model", surface="vertex_ai")],
    )  # fmt: skip
    current = record(
        id="m2", layer="models", chosen="gemini-2.5-pro", model_surface="vertex_ai",
        evidence=[evidence(MODEL_PAGE, "model", surface="vertex_ai")],
    )  # fmt: skip
    skipped = record(id="m3", layer="models", not_needed=True, evidence=[])
    _, flags = await revalidate(design(old, current, skipped), make_tools(), s, clock=lambda: NOW)
    assert flags == ["m1: model gemini-1.5-pro is RETIRED"]


async def test_revalidate_flags_an_unreadable_catalog(
    router: respx.MockRouter, make_tools: MakeTools, s: Settings
) -> None:
    router.get(CATALOG).respond(500)
    rec = record(
        layer="models", chosen="gemini-2.5-pro", model_surface="vertex_ai",
        evidence=[evidence(MODEL_PAGE, "model", surface="vertex_ai")],
    )  # fmt: skip
    _, flags = await revalidate(design(rec), make_tools(), s, clock=lambda: NOW)
    assert flags == ["r1: model lifecycle could not be read from the catalog"]
