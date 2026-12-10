from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from csa.grounding.evidence import (
    all_vendor_hosts,
    canonical_url,
    classify_tier,
    is_official,
    make_evidence,
    unverified,
    vendor_hosts,
)
from csa.grounding.source_map import SourceMap, load_source_maps
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea
from csa.schemas.profile import OrgProfile
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import NOW, STRIP, VENDORS, record


def test_canonical_url_strips_tracking_params() -> None:
    u = "https://aistudio.google.com/docs/omni?_gl=1*o3*_up*MQ..&gclid=Cj0K&gbraid=0AAA&utm_source=x"
    assert canonical_url(u, STRIP) == "https://aistudio.google.com/docs/omni"


def test_ai_studio_and_gemini_api_are_official_gcp_sources(gcp_map: SourceMap) -> None:
    assert is_official("https://aistudio.google.com/docs/omni", gcp_map)
    assert is_official("https://ai.google.dev/gemini-api/docs/models", gcp_map)
    assert is_official("https://cloudbilling.googleapis.com/v1/services", gcp_map)
    assert not is_official("https://medium.com/some-post", gcp_map)
    assert not is_official("https://evil-cloud.google.com.example.org/", gcp_map)
    assert classify_tier("https://medium.com/some-post", gcp_map, VENDORS) == "community"
    assert classify_tier("https://docs.grafana.com/x", gcp_map, VENDORS) == "vendor"
    assert classify_tier("https://cloud.google.com/run/docs", gcp_map, VENDORS) == "official"


def test_vendor_hosts_known_and_unknown() -> None:
    assert vendor_hosts("grafana", VENDORS) == frozenset({"grafana.com"})
    assert vendor_hosts("nobody", VENDORS) == frozenset()
    assert {"pypi.org", "grafana.com"} <= all_vendor_hosts(VENDORS)


def test_entries_for_models_include_vertex_and_gemini_api_pages(gcp_map: SourceMap) -> None:
    entries = gcp_map.entries_for("models")
    by_url = {e.url_pattern: e for e in entries}
    vertex = by_url["https://cloud.google.com/vertex-ai/generative-ai/docs/models/{model_slug}"]
    gemini = by_url["https://ai.google.dev/gemini-api/docs/models"]
    assert (vertex.surface, gemini.surface) == ("vertex_ai", "gemini_api")
    assert by_url["https://aistudio.google.com/docs/{topic}"].surface == "gemini_api"
    assert any(e.url_pattern.startswith("https://deepmind.google/models") for e in entries)
    assert any(e.tool == "model_catalog" for e in entries)
    assert any("model-versions" in e.url_pattern for e in entries)


def test_entries_for_substitutes_product(gcp_map: SourceMap) -> None:
    urls = {e.url_pattern for e in gcp_map.entries_for("quotas_limits", product="run")}
    assert "https://cloud.google.com/run/quotas" in urls
    assert any(
        "{product}" in e.url_pattern for e in gcp_map.entries_for(CoverageArea.quotas_limits)
    )
    assert (
        gcp_map.entries_for("quotas_limits", product="run")[0].queries[0] == "run quotas and limits"
    )


def test_every_coverage_area_has_sources(gcp_map: SourceMap) -> None:
    assert set(gcp_map.areas) == set(CoverageArea)
    assert all(gcp_map.entries_for(a) for a in CoverageArea)
    kinds = {e.evidence_kind for entries in gcp_map.areas.values() for e in entries}
    assert {"docs", "quota", "price", "sla", "launch_stage", "region", "release_notes"} <= kinds


def test_gcp_map_covers_required_pages(gcp_map: SourceMap) -> None:
    patterns = {e.url_pattern for entries in gcp_map.areas.values() for e in entries}
    for page in (
        "https://cloud.google.com/{product}/docs",
        "https://cloud.google.com/{product}/quotas",
        "https://cloud.google.com/{product}/pricing",
        "https://cloud.google.com/terms/sla",
        "https://cloud.google.com/{product}/docs/release-notes",
        "https://cloud.google.com/release-notes",
        "https://cloud.google.com/about/locations",
        "https://cloud.google.com/architecture",
        "https://cloud.google.com/architecture/framework",
        "https://cloud.google.com/support/bulletins",
        "https://cloud.google.com/security/compliance",
    ):
        assert page in patterns
    assert gcp_map.official_hosts() >= {
        "cloud.google.com", "docs.cloud.google.com", "developers.google.com", "ai.google.dev",
        "aistudio.google.com", "deepmind.google", "cloudbilling.googleapis.com",
        "aiplatform.googleapis.com",
    }  # fmt: skip
    assert gcp_map.version() == "2026-12-04"


def test_aws_and_azure_maps_have_roots_and_entry_points(
    source_maps: dict[str, SourceMap],
) -> None:
    assert set(source_maps) == {"gcp", "aws", "azure"}
    assert "docs.aws.amazon.com" in source_maps["aws"].official_hosts()
    assert "learn.microsoft.com" in source_maps["azure"].official_hosts()
    for cloud in ("aws", "azure"):
        smap = source_maps[cloud]
        assert smap.roots and smap.entry_points
        assert all(is_official(u, smap) for u in smap.entry_points.values())


@pytest.mark.parametrize("cloud", ["gcp", "aws", "azure"])
def test_every_cloud_maps_every_coverage_area(
    source_maps: dict[str, SourceMap], cloud: str
) -> None:
    assert set(source_maps[cloud].areas) == set(CoverageArea)


def test_aws_map_pins_the_bedrock_page_and_official_tools(
    source_maps: dict[str, SourceMap],
) -> None:
    aws = source_maps["aws"]
    (bedrock,) = [e for e in aws.entries_for("models") if e.name == "bedrock_models"]
    assert bedrock.url_pattern == (
        "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"
    )
    assert (bedrock.tool, bedrock.evidence_kind) == ("fetch", "model")
    assert {e.tool for e in aws.entries_for("cost")} >= {"pricing_api"}
    assert {e.tool for e in aws.entries_for("models")} >= {"model_catalog"}
    assert aws.google_model_families == []
    assert not any("{" in t for t in aws.link_targets())


def test_azure_map_pins_the_foundry_page_and_official_tools(
    source_maps: dict[str, SourceMap],
) -> None:
    azure = source_maps["azure"]
    (foundry,) = [e for e in azure.entries_for("models") if e.name == "foundry_models"]
    assert foundry.url_pattern.startswith("https://learn.microsoft.com/en-us/azure/foundry/")
    assert (foundry.tool, foundry.evidence_kind) == ("fetch", "model")
    assert {e.tool for e in azure.entries_for("cost")} >= {"pricing_api"}
    assert {e.tool for e in azure.entries_for("compute_model")} >= {"docs_mcp"}
    assert "model_catalog" not in {e.tool for e in azure.entries_for("models")}
    assert azure.google_model_families == []
    assert not any("{" in t for t in azure.link_targets())


def test_entry_point_off_the_roots_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "x.yaml"
    bad.write_text(
        "cloud: x\nversion: '1'\nroots: [a.com]\nentry_points: {docs: 'https://b.com/'}\n"
    )
    with pytest.raises(ValidationError, match="off the official roots"):
        SourceMap.load(bad)


def test_link_targets_resolve_every_pattern(gcp_map: SourceMap) -> None:
    targets = gcp_map.link_targets()
    assert "https://cloud.google.com/" in targets
    assert "https://cloud.google.com/run/quotas" in targets
    assert not any("{" in t for t in targets)


@pytest.mark.parametrize(
    ("layer", "profile_regions", "catalog", "expected"),
    [
        ("compute_model", [], [], {"docs", "launch_stage"}),
        ("compute_model", ["us-central1"], ["sku"], {"docs", "launch_stage", "price", "region"}),
        ("scale_capacity", [], [], {"docs", "launch_stage", "quota"}),
        ("timeouts_retries", [], [], {"docs", "launch_stage", "quota"}),
        ("availability_slo", [], [], {"docs", "launch_stage", "quota", "sla"}),
        ("multizone_failover", [], [], {"docs", "launch_stage", "quota", "sla"}),
        ("disaster_recovery", [], [], {"docs", "launch_stage", "sla"}),
        (None, [], [], {"docs", "launch_stage"}),
    ],
)
def test_required_kinds(
    gcp_map: SourceMap, layer: str | None, profile_regions: list[str], catalog: list[str],
    expected: set[str],
) -> None:  # fmt: skip
    rec = record(layer=layer, catalog_ids=catalog)
    assert gcp_map.required_kinds(rec, OrgProfile(approved_regions=profile_regions)) == expected


def test_required_kinds_model_and_not_needed(gcp_map: SourceMap) -> None:
    models = record(layer="models", chosen="gemini-2.5-pro", model_surface="vertex_ai")
    assert "model" in gcp_map.required_kinds(models, OrgProfile())
    skipped = record(not_needed=True)
    assert gcp_map.required_kinds(skipped, OrgProfile(approved_regions=["x"])) == set()


def test_a_practice_record_naming_a_billed_service_needs_no_price_evidence(
    gcp_map: SourceMap,
) -> None:
    latency = record(layer="latency", catalog_ids=["Cloud Run"])
    assert "price" not in gcp_map.required_kinds(latency, OrgProfile())
    compute = record(layer="compute_model", catalog_ids=["Cloud Run"])
    assert "price" in gcp_map.required_kinds(compute, OrgProfile())


def test_quota_groups_match_the_schema() -> None:
    assert CoverageArea.timeouts_retries in COVERAGE_GROUPS["resilience"]


def test_load_source_maps_reads_the_directory() -> None:
    assert set(load_source_maps(REPO_ROOT / "config" / "sources")) == {"gcp", "aws", "azure"}


def test_make_evidence_canonicalises_and_hashes() -> None:
    ev = make_evidence(
        "claim", "https://AIStudio.google.com/docs/omni?gclid=1#x", "model", "body", "gemini_api",
        strip_params=STRIP, clock=lambda: NOW,
    )  # fmt: skip
    assert str(ev.source_url) == "https://aistudio.google.com/docs/omni"
    assert ev.surface == "gemini_api" and ev.tier == "official" and ev.retrieved_at == NOW
    assert ev.sha256 == hashlib.sha256(b"body").hexdigest()


def test_unverified_marker() -> None:
    ev = unverified("limit X", "quota", retrieved_at=NOW)
    assert ev.source_url == "UNVERIFIED" and ev.verification == "community_unverified"
