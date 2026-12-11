"""Per-cloud facts: the registry the pipeline dispatches on, plus the accessors that pick a
cloud's grounding tools and source map from the run context."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from csa.grounding.backend import MAX_CATALOG_MODELS
from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud

if TYPE_CHECKING:
    from pathlib import Path

    from csa.context import RunContext
    from csa.grounding.source_map import SourceMap
    from csa.standards.model import StandardsPack

COST_ROLE = "finops"
AWS_UNFILTERED_MODEL_CAP = 25
AWS_MODEL_PAGE_CHARS = 4000
AZURE_MODEL_PAGE_CHARS = 4000


class CloudProfile(Frozen):
    cloud: Cloud
    display_name: str
    lead_role: str
    docs_tool: str
    price_tool: str
    model_tool: str
    framework_pack: str
    cost_skill: str
    framework_name: str
    model_surfaces: tuple[str, ...]
    price_catalog: str
    price_region: str  # priced in when the org approves no region
    model_catalog: str
    model_page_entry: str | None = None
    has_model_catalog_api: bool = True
    model_id_rule: str = ""
    catalog_id_rule: str = ""
    unfiltered_model_cap: int = MAX_CATALOG_MODELS
    model_page_chars: int | None = None


PROFILES: Mapping[Cloud, CloudProfile] = {
    "gcp": CloudProfile(
        cloud="gcp",
        display_name="GCP",
        lead_role="gcp_lead",
        docs_tool="search_gcp_docs",
        price_tool="gcp_price_lookup",
        model_tool="gcp_model_catalog",
        framework_pack="google-well-architected",
        cost_skill="gcp-cost-estimation",
        framework_name="Google Cloud Well-Architected Framework",
        model_surfaces=("vertex_ai", "gemini_api"),
        price_catalog="billing catalog",
        price_region="us-central1",
        model_catalog="Vertex AI model catalog",
    ),
    "aws": CloudProfile(
        cloud="aws",
        display_name="AWS",
        lead_role="aws_lead",
        docs_tool="search_aws_docs",
        price_tool="aws_price_lookup",
        model_tool="aws_model_catalog",
        framework_pack="aws-well-architected",
        cost_skill="aws-cost-estimation",
        framework_name="AWS Well-Architected Framework",
        model_surfaces=("bedrock",),
        price_catalog="price list",
        price_region="us-east-1",
        model_catalog="Bedrock model catalog",
        model_page_entry="bedrock_models",
        model_id_rule=(
            "For a model decision, put the exact Bedrock model id from aws_model_catalog in "
            "`chosen` (for example `anthropic.claude-3-5-sonnet-20241022-v2:0`), not a display "
            "name."
        ),
        catalog_id_rule=(
            "Put each billed service's AWS Price List name in `catalog_ids` (`Amazon S3`, "
            "`AWS Lambda`, `Amazon EC2`), not a SKU or a feature."
        ),
        unfiltered_model_cap=AWS_UNFILTERED_MODEL_CAP,
        model_page_chars=AWS_MODEL_PAGE_CHARS,
    ),
    "azure": CloudProfile(
        cloud="azure",
        display_name="Azure",
        lead_role="azure_lead",
        docs_tool="search_azure_docs",
        price_tool="azure_price_lookup",
        model_tool="azure_model_catalog",
        framework_pack="azure-well-architected",
        cost_skill="azure-cost-estimation",
        framework_name="Azure Well-Architected Framework",
        model_surfaces=("azure_foundry",),
        price_catalog="retail price list",
        price_region="eastus",
        model_catalog="Foundry model catalog",
        model_page_entry="foundry_models",
        has_model_catalog_api=False,
        model_id_rule=(
            "For a model decision, put the exact Foundry model name from the Foundry models page "
            "in `chosen` (for example `gpt-4o`), not a marketing name."
        ),
        catalog_id_rule=(
            "Put each billed service's Azure Retail Prices `serviceName` in `catalog_ids` "
            "(`Virtual Machines`, `Functions`, `Azure Cosmos DB`), not a SKU or a feature."
        ),
        model_page_chars=AZURE_MODEL_PAGE_CHARS,
    ),
}

# Clouds that have a profile and backend; a cloud outside this tuple is never selected.
DESIGNABLE_CLOUDS: tuple[Cloud, ...] = tuple(PROFILES)


def profile_for(cloud: Cloud) -> CloudProfile:
    return PROFILES[cloud]


def tools_for(ctx: RunContext, cloud: Cloud) -> Any:
    try:
        return ctx.tools[cloud]
    except KeyError:
        raise KeyError(f"no grounding tools for {cloud}") from None


def source_map_for(ctx: RunContext, cloud: Cloud) -> SourceMap:
    maps = ctx.source_maps
    return maps[cloud] if isinstance(maps, Mapping) else maps  # type: ignore[no-any-return]


def library_for_cloud(library: Sequence[StandardsPack], cloud: Cloud) -> list[StandardsPack]:
    """The library without the other clouds' framework packs, so a run is reviewed against its
    own cloud's framework only."""
    other = {p.framework_pack for c, p in PROFILES.items() if c != cloud}
    return [p for p in library if p.id not in other]


def cloud_agnostic_library(library: Sequence[StandardsPack]) -> list[StandardsPack]:
    """The library without any cloud's framework pack, for stages that run before the cloud is
    known."""
    frameworks = {p.framework_pack for p in PROFILES.values()}
    return [p for p in library if p.id not in frameworks]


def role_skill_paths(ctx: RunContext, role: str, cloud: Cloud) -> list[Path]:
    """The role's assigned skills, plus the cloud's cost skill for the FinOps role."""
    paths = list(ctx.skills.skills_for(role))
    if role == COST_ROLE:
        paths.append(ctx.skills.path(profile_for(cloud).cost_skill))
    return paths


def cloud_section(cloud: Cloud) -> str:
    p = profile_for(cloud)
    section = (
        f"## Your cloud\nYou design on {p.display_name}; every decision record says "
        f'provider="{p.cloud}". Use {p.docs_tool}, {p.price_tool} and {p.model_tool}. '
        f"Model surfaces: {', '.join(p.model_surfaces)}. Review against the {p.framework_name}."
    )
    return " ".join(part for part in (section, p.model_id_rule, p.catalog_id_rule) if part)
