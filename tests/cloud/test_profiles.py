from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from csa.cloud.profiles import (
    DESIGNABLE_CLOUDS,
    PROFILES,
    cloud_section,
    profile_for,
    source_map_for,
    tools_for,
)


def test_profiles_cover_every_designable_cloud() -> None:
    assert set(PROFILES) == set(DESIGNABLE_CLOUDS) == {"gcp", "aws", "azure"}
    assert profile_for("gcp").lead_role == "gcp_lead"
    assert profile_for("gcp").docs_tool == "search_gcp_docs"


def test_tools_for_picks_the_state_cloud() -> None:
    ctx: Any = SimpleNamespace(tools={"gcp": "g", "aws": "a"})
    assert tools_for(ctx, "aws") == "a"


def test_tools_for_missing_cloud_names_it() -> None:
    ctx: Any = SimpleNamespace(tools={"gcp": "g"})
    with pytest.raises(KeyError, match="no grounding tools for aws"):
        tools_for(ctx, "aws")


def test_source_map_for_reads_the_cloud_entry() -> None:
    ctx: Any = SimpleNamespace(source_maps={"gcp": "g", "aws": "a"})
    assert source_map_for(ctx, "aws") == "a"


def test_cloud_section_names_provider_and_tools() -> None:
    section = cloud_section("aws")
    assert section.startswith("## Your cloud")
    assert 'provider="aws"' in section
    assert "search_aws_docs" in section and "bedrock" in section
    assert "gcp" not in section.lower()


def test_aws_cloud_section_tells_models_to_record_the_bedrock_model_id() -> None:
    assert "Bedrock model id" in cloud_section("aws")
    assert "model id" not in cloud_section("gcp")


def test_aws_cloud_section_tells_specialists_what_to_put_in_catalog_ids() -> None:
    assert "Amazon S3" in cloud_section("aws") and "catalog_ids" in cloud_section("aws")
    assert "catalog_ids" not in cloud_section("gcp")


def test_azure_cloud_section_names_provider_tools_and_catalog_ids() -> None:
    section = cloud_section("azure")
    assert 'provider="azure"' in section and "search_azure_docs" in section
    assert "azure_foundry" in section and "Foundry model name" in section
    assert "serviceName" in section and "catalog_ids" in section
    assert "bedrock" not in section.lower()
