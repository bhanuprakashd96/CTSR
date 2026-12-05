from __future__ import annotations

import pytest

from csa.graph.routing import cloud_note, select_cloud
from csa.graph.state import design_cloud
from csa.schemas.cloud import CLOUDS, DEFAULT_CLOUD, DESIGNABLE_CLOUDS

NO_CLOUD = "No cloud was named; this is a GCP design (three-cloud mode arrives in Stage 3)."
AZURE_LATER = "Azure designs arrive in a later step; this is a GCP design."


def test_cloud_constants() -> None:
    assert CLOUDS == ("gcp", "aws", "azure")
    assert DEFAULT_CLOUD == "gcp"
    assert set(DESIGNABLE_CLOUDS) == {"gcp", "aws"}


@pytest.mark.parametrize(
    ("named", "cloud"),
    [
        ([], "gcp"),
        (["aws"], "aws"),
        (["gcp"], "gcp"),
        (["azure"], "gcp"),
        (["azure", "aws"], "aws"),
        (["aws", "gcp"], "aws"),
    ],
)
def test_select_cloud(named: list[str], cloud: str) -> None:
    assert select_cloud(named) == cloud


def test_cloud_note_texts() -> None:
    assert cloud_note([]) == NO_CLOUD
    assert cloud_note(["aws"]) is None
    assert cloud_note(["gcp"]) is None
    assert cloud_note(["azure"]) == AZURE_LATER
    assert cloud_note(["aws", "gcp"]) == (
        "You named AWS, GCP; Stage 2 designs one cloud per run, "
        "so this is an AWS design (three-cloud mode arrives in Stage 3)."
    )
    assert cloud_note(["azure", "gcp"]) == (
        "You named Azure, GCP; Stage 2 designs one cloud per run, "
        "so this is a GCP design (three-cloud mode arrives in Stage 3)."
    )


def test_design_cloud_defaults_to_gcp() -> None:
    assert design_cloud({}) == "gcp"
    assert design_cloud({"cloud": "aws"}) == "aws"
