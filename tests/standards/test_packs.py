from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from csa.cloud.profiles import cloud_agnostic_library, library_for_cloud
from csa.config import Settings
from csa.schemas.cloud import Cloud
from csa.standards.model import StandardsPack, load_pack
from tests.conftest import REPO_ROOT
from tests.standards.conftest import control, pack

PILLARS = {
    "aws-well-architected": (
        "awaf",
        "docs.aws.amazon.com",
        ("ops", "sec", "rel", "perf", "cost", "sus"),
    ),
    "azure-well-architected": (
        "azwaf",
        "learn.microsoft.com",
        ("rel", "sec", "cost", "ops", "perf"),
    ),
}


@pytest.mark.parametrize("pack_id", PILLARS)
def test_new_packs_load_and_cite_official_hosts(s: Settings, pack_id: str) -> None:
    prefix, host, pillars = PILLARS[pack_id]
    pack = load_pack(REPO_ROOT / "standards" / f"{pack_id}.yaml")
    assert (pack.id, pack.owner_role, pack.scope, pack.pack_build) == (
        pack_id,
        "solution_architect",
        "global",
        "seed",
    )
    assert [c.id for c in pack.controls] == [f"{prefix}:{p}-1" for p in pillars]
    assert all(urlsplit(c.source_url).hostname == host for c in pack.controls)
    assert len({c.source_url for c in pack.controls}) == len(pillars)
    assert pack_id in s.standards.enabled


FRAMEWORKS = ("google-well-architected", "aws-well-architected", "azure-well-architected")


def packs(*ids: str) -> list[StandardsPack]:
    return [pack(i, [control(f"{i}:1")], owner_role="solution_architect") for i in ids]


@pytest.mark.parametrize(
    ("cloud", "kept"),
    [
        ("aws", ["aws-well-architected", "twelve-factor"]),
        ("azure", ["azure-well-architected", "twelve-factor"]),
        ("gcp", ["google-well-architected", "twelve-factor"]),
    ],
)
def test_library_keeps_only_the_run_clouds_framework_pack(cloud: Cloud, kept: list[str]) -> None:
    library = packs(*FRAMEWORKS, "twelve-factor")
    assert [p.id for p in library_for_cloud(library, cloud)] == kept


def test_cloud_agnostic_library_drops_every_framework_pack() -> None:
    library = packs(*FRAMEWORKS, "twelve-factor")
    assert [p.id for p in cloud_agnostic_library(library)] == ["twelve-factor"]
