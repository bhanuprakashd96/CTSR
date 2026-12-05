from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.grounding.checks import evidence_defects, model_surface_defects
from csa.grounding.source_map import SourceMap
from csa.schemas.decision import Alternative
from csa.schemas.profile import OrgProfile
from tests.grounding.conftest import MODEL_PAGE, RUN_PAGE, evidence, ledger, record

TODAY = date(2026, 12, 4)
LAUNCH = "https://cloud.google.com/products"
QUOTA = "https://cloud.google.com/run/quotas"


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


async def defects(
    rec: Any,
    gcp_map: SourceMap,
    s: Settings,
    store: InMemoryStore,
    profile: OrgProfile | None = None,
) -> list[str]:
    return await evidence_defects(
        rec, gcp_map, profile or OrgProfile(), s, store=store, org_id="default", project_id="p1",
        today=TODAY,
    )  # fmt: skip


def full_evidence() -> list[Any]:
    return [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage")]


async def test_complete_ledgered_record_passes(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    assert (
        await defects(record(layer="api_gateway", evidence=full_evidence()), gcp_map, s, store)
        == []
    )


async def test_uncited_url_is_flagged_and_a_ledgered_one_passes(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    rec = record(layer="api_gateway", evidence=full_evidence())
    flagged = await defects(rec, gcp_map, s, store)
    assert [d for d in flagged if "ledger" in d] == [
        f"r1: citation not in the evidence ledger: {RUN_PAGE}",
        f"r1: citation not in the evidence ledger: {LAUNCH}",
    ]
    await ledger(store, RUN_PAGE, LAUNCH)
    assert await defects(rec, gcp_map, s, store) == []
    await ledger(store, RUN_PAGE, LAUNCH, org="other", project="p9")
    other = await evidence_defects(
        rec, gcp_map, OrgProfile(), s, store=store, org_id="other", project_id="p2", today=TODAY
    )
    assert len(other) == 2


async def test_unverified_citation_needs_no_ledger_entry(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    rec = record(evidence=[evidence(RUN_PAGE), evidence("UNVERIFIED", "launch_stage")])
    await ledger(store, RUN_PAGE)
    assert await defects(rec, gcp_map, s, store) == []


async def test_zero_evidence_and_not_needed(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    assert await defects(record(evidence=[]), gcp_map, s, store) == ["r1: no evidence"]
    assert await defects(record(evidence=[], not_needed=True), gcp_map, s, store) == []


async def test_missing_required_kinds_follow_layer_catalog_and_profile(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    await ledger(store, RUN_PAGE)
    rec = record(layer="availability_slo", catalog_ids=["sku"], evidence=[evidence(RUN_PAGE)])
    got = await defects(rec, gcp_map, s, store, OrgProfile(approved_regions=["us-central1"]))
    assert sorted(got) == [
        "r1: missing launch_stage evidence", "r1: missing price evidence",
        "r1: missing quota evidence", "r1: missing region evidence", "r1: missing sla evidence",
    ]  # fmt: skip


async def test_community_only_decision_critical_fact_is_flagged(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    blog = "https://medium.com/limits"
    community = evidence(
        blog, "quota", tier="community", author="Ada", published_at=date(2026, 6, 1),
        verification="community_unverified",
    )  # fmt: skip
    rec = record(evidence=[*full_evidence(), community])
    await ledger(store, RUN_PAGE, LAUNCH, blog)
    got = await defects(rec, gcp_map, s, store)
    assert got == ["r1: quota rests only on community sources; confirm it on an official page"]
    official_too = record(evidence=[*full_evidence(), community, evidence(QUOTA, "quota")])
    await ledger(store, QUOTA)
    assert await defects(official_too, gcp_map, s, store) == []


async def test_stale_community_evidence_and_official_conflicts(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    blog = "https://medium.com/old"
    old = evidence(
        blog, "oss", tier="community", author="Ada", published_at=date(2024, 1, 1),
        verification="community_unverified",
    )  # fmt: skip
    clash = evidence(QUOTA, "quota", verification="conflicts_official", claim="limit 5")
    rec = record(evidence=[*full_evidence(), old, clash])
    await ledger(store, RUN_PAGE, LAUNCH, blog, QUOTA)
    got = await defects(rec, gcp_map, s, store)
    assert f"r1: community source {blog} is older than 365 days" in got
    assert "r1: claim 'limit 5' conflicts with an official source; use the official value" in got


async def test_third_party_pick_needs_the_gcp_alternative(
    gcp_map: SourceMap, s: Settings, store: InMemoryStore
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    base: dict[str, Any] = {
        "provider": "oss",
        "vendor": "qdrant",
        "chosen": "Qdrant",
        "evidence": full_evidence(),
    }
    lacking = record(
        **base,
        alternatives=[Alternative(name="Pinecone", why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    assert await defects(lacking, gcp_map, s, store) == [
        "r1: third-party pick 'Qdrant' lacks the GCP alternative"
    ]
    has = record(
        **base,
        alternatives=[Alternative(name="Vertex AI Vector Search", why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    assert await defects(has, gcp_map, s, store) == []


async def test_third_party_pick_needs_the_native_alternative(
    source_maps: dict[str, SourceMap], s: Settings, store: InMemoryStore
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    base: dict[str, Any] = {
        "provider": "third_party",
        "vendor": "qdrant",
        "chosen": "Qdrant",
        "evidence": full_evidence(),
    }
    lacking = record(
        **base,
        alternatives=[Alternative(name="Pinecone", why_rejected="a"),
                      Alternative(name="Vertex AI Vector Search", why_rejected="b")],
    )  # fmt: skip
    assert await defects(lacking, source_maps["aws"], s, store) == [
        "r1: third-party pick 'Qdrant' lacks the AWS alternative"
    ]
    has = record(
        **base,
        alternatives=[Alternative(name="Amazon OpenSearch Service", why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    assert await defects(has, source_maps["aws"], s, store) == []


@pytest.mark.parametrize("third_party_name", ["Veeam Backup", "Datadog on AWS", "s3cmd"])
async def test_third_party_names_containing_a_native_marker_do_not_count_as_native(
    source_maps: dict[str, SourceMap], s: Settings, store: InMemoryStore, third_party_name: str
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    rec = record(
        provider="third_party", vendor="v", chosen="X", evidence=full_evidence(),
        alternatives=[Alternative(name=third_party_name, why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    assert await defects(rec, source_maps["aws"], s, store) == [
        "r1: third-party pick 'X' lacks the AWS alternative"
    ]


@pytest.mark.parametrize("native_name", ["AWS Backup", "Amazon S3", "Amazon EBS snapshots", "S3"])
async def test_native_aws_names_count_as_native(
    source_maps: dict[str, SourceMap], s: Settings, store: InMemoryStore, native_name: str
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    rec = record(
        provider="third_party", vendor="v", chosen="X", evidence=full_evidence(),
        alternatives=[Alternative(name=native_name, why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    assert await defects(rec, source_maps["aws"], s, store) == []


@pytest.mark.parametrize(
    ("third_party_name", "native"),
    [
        ("Datadog on Azure", False),
        ("Azure Datastax", False),
        ("Veeam Backup", False),
        ("Azure Cosmos DB", True),
        ("Azure Cache for Redis", True),
        ("Azure AI Search", True),
        ("Key Vault", True),
    ],
)
async def test_azure_native_alternatives_match_whole_tokens(
    source_maps: dict[str, SourceMap],
    s: Settings,
    store: InMemoryStore,
    third_party_name: str,
    native: bool,
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH)
    rec = record(
        provider="third_party", vendor="v", chosen="X", evidence=full_evidence(),
        alternatives=[Alternative(name=third_party_name, why_rejected="a"),
                      Alternative(name="Weaviate", why_rejected="b")],
    )  # fmt: skip
    expected = [] if native else ["r1: third-party pick 'X' lacks the Azure alternative"]
    assert await defects(rec, source_maps["azure"], s, store) == expected


def model_record(chosen: str, surfaces: list[str], surface: str = "vertex_ai") -> Any:
    ev = [evidence(MODEL_PAGE, "model", surface=x) for x in surfaces]
    return record(layer="models", chosen=chosen, model_surface=surface, evidence=ev)


def test_model_record_requires_both_surfaces_when_available(gcp_map: SourceMap) -> None:
    both = model_record("gemini-2.5-pro", ["vertex_ai", "gemini_api"])
    assert model_surface_defects(both, gcp_map, "gcp") == []
    only_vertex = model_record("gemini-2.5-pro", ["vertex_ai"])
    assert model_surface_defects(only_vertex, gcp_map, "gcp") == [
        "r1: Google model needs gemini_api model-page evidence"
    ]
    wrong_surface = model_record("gemini-2.5-pro", ["gemini_api"], surface="vertex_ai")
    assert len(model_surface_defects(wrong_surface, gcp_map, "gcp")) == 2
    unverified_stand_in = record(
        layer="models", chosen="gemma-3", model_surface="vertex_ai",
        evidence=[evidence(MODEL_PAGE, "model", surface="vertex_ai"),
                  evidence("UNVERIFIED", "model", surface="gemini_api")],
    )  # fmt: skip
    assert model_surface_defects(unverified_stand_in, gcp_map, "gcp") == []


def test_non_google_model_needs_only_its_chosen_surface(gcp_map: SourceMap) -> None:
    assert model_surface_defects(model_record("claude-sonnet", ["vertex_ai"]), gcp_map, "gcp") == []
    no_evidence = model_record("claude-sonnet", [])
    assert model_surface_defects(no_evidence, gcp_map, "gcp") == [
        "r1: no model evidence from the chosen surface vertex_ai"
    ]


def test_non_model_and_not_needed_records_have_no_surface_defects(gcp_map: SourceMap) -> None:
    assert model_surface_defects(record(), gcp_map, "gcp") == []
    skipped = record(layer="models", not_needed=True, evidence=[])
    assert model_surface_defects(skipped, gcp_map, "gcp") == []


BEDROCK_PAGE = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"
OTHER_AWS_PAGE = "https://docs.aws.amazon.com/lambda/latest/dg/welcome.html"


def aws_model_record(*urls: str, surface: str = "bedrock") -> Any:
    ev = [evidence(u, "model", surface="bedrock") for u in urls]
    return record(
        layer="models", chosen="Claude Sonnet", provider="aws", model_surface=surface, evidence=ev
    )


def test_aws_models_record_needs_the_bedrock_page(source_maps: dict[str, SourceMap]) -> None:
    aws = source_maps["aws"]
    assert model_surface_defects(aws_model_record(BEDROCK_PAGE + "#claude"), aws, "aws") == []
    assert model_surface_defects(aws_model_record(BEDROCK_PAGE), aws, "aws") == []
    assert model_surface_defects(aws_model_record(OTHER_AWS_PAGE), aws, "aws") == [
        "r1: models record must cite the AWS model page (bedrock_models)"
    ]
    assert model_surface_defects(aws_model_record(), aws, "aws") == [
        "r1: models record must cite the AWS model page (bedrock_models)"
    ]
    stand_in = aws_model_record("UNVERIFIED")
    assert model_surface_defects(stand_in, aws, "aws") == []


def test_aws_model_surface_must_be_a_bedrock_surface(source_maps: dict[str, SourceMap]) -> None:
    wrong = aws_model_record(BEDROCK_PAGE, surface="vertex_ai")
    assert model_surface_defects(wrong, source_maps["aws"], "aws") == [
        "r1: model surface vertex_ai is not an AWS model surface (bedrock)"
    ]
    skipped = record(layer="models", not_needed=True, evidence=[])
    assert model_surface_defects(skipped, source_maps["aws"], "aws") == []


FOUNDRY_PAGE = "https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure"


def azure_model_record(*urls: str, surface: str = "azure_foundry") -> Any:
    ev = [evidence(u, "model", surface="azure_foundry") for u in urls]
    return record(
        layer="models", chosen="gpt-4.1", provider="azure", model_surface=surface, evidence=ev
    )


def test_azure_models_record_needs_the_foundry_page(source_maps: dict[str, SourceMap]) -> None:
    azure = source_maps["azure"]
    assert model_surface_defects(azure_model_record(FOUNDRY_PAGE), azure, "azure") == []
    wrong = model_surface_defects(azure_model_record(BEDROCK_PAGE), azure, "azure")
    assert wrong == ["r1: models record must cite the Azure model page (foundry_models)"]
    bad_surface = azure_model_record(FOUNDRY_PAGE, surface="bedrock")
    assert model_surface_defects(bad_surface, azure, "azure") == [
        "r1: model surface bedrock is not an Azure model surface (azure_foundry)"
    ]
