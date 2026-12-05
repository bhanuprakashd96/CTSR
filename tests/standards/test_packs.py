from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from csa.cloud.profiles import cloud_agnostic_library, library_for_cloud
from csa.config import Settings
from csa.schemas.cloud import Cloud
from csa.standards.model import StandardsPack, load_pack
from tests.conftest import REPO_ROOT
from tests.standards.conftest import control, pack

AWS_PILLARS = ("ops", "sec", "rel", "perf", "cost", "sus")


def test_new_packs_load_and_cite_official_hosts(s: Settings) -> None:
    aws = load_pack(REPO_ROOT / "standards" / "aws-well-architected.yaml")
    assert (aws.id, aws.owner_role, aws.scope, aws.pack_build) == (
        "aws-well-architected",
        "solution_architect",
        "global",
        "seed",
    )
    assert [c.id for c in aws.controls] == [f"awaf:{p}-1" for p in AWS_PILLARS]
    assert all(urlsplit(c.source_url).hostname == "docs.aws.amazon.com" for c in aws.controls)
    assert len({c.source_url for c in aws.controls}) == len(AWS_PILLARS)
    assert "aws-well-architected" in s.standards.enabled


def packs(*ids: str) -> list[StandardsPack]:
    return [pack(i, [control(f"{i}:1")], owner_role="solution_architect") for i in ids]


@pytest.mark.parametrize(
    ("cloud", "kept"),
    [
        ("aws", ["aws-well-architected", "twelve-factor"]),
        ("gcp", ["google-well-architected", "twelve-factor"]),
    ],
)
def test_library_keeps_only_the_run_clouds_framework_pack(cloud: Cloud, kept: list[str]) -> None:
    library = packs("google-well-architected", "aws-well-architected", "twelve-factor")
    assert [p.id for p in library_for_cloud(library, cloud)] == kept


def test_cloud_agnostic_library_drops_every_framework_pack() -> None:
    library = packs("google-well-architected", "aws-well-architected", "twelve-factor")
    assert [p.id for p in cloud_agnostic_library(library)] == ["twelve-factor"]
