"""Golden questions are phrased the way CTSR agents query browse_docs: the product named plus its
technical terms, never a copy of the expected page's title."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml

from csa.grounding.source_map import SourceMap, load_source_maps
from csa.schemas.decision import COVERAGE_GROUPS
from tests.conftest import REPO_ROOT

GOLDEN = Path(__file__).parent / "golden"
CLOUDS = ("aws", "azure", "gcp")
GOLDEN_SIZE = 30


def load_golden(cloud: str) -> list[dict[str, Any]]:
    return list(yaml.safe_load((GOLDEN / f"{cloud}.yaml").read_text(encoding="utf-8")))


def source_map(cloud: str) -> SourceMap:
    return load_source_maps(REPO_ROOT / "config" / "sources")[cloud]


@pytest.mark.parametrize("cloud", CLOUDS)
def test_golden_files_are_well_formed(cloud: str) -> None:
    entries = load_golden(cloud)
    smap = source_map(cloud)
    assert len(entries) == GOLDEN_SIZE
    assert all(set(e) == {"question", "expected_url", "area"} for e in entries)
    urls = [e["expected_url"] for e in entries]
    assert len(set(urls)) == GOLDEN_SIZE
    assert len({e["question"] for e in entries}) == GOLDEN_SIZE
    hosts = smap.official_hosts()
    assert [u for u in urls if (urlsplit(u).hostname or "") not in hosts] == []
    areas = {a.value for a in smap.areas}
    assert [e["area"] for e in entries if e["area"] not in areas] == []


@pytest.mark.parametrize("cloud", CLOUDS)
def test_golden_questions_cover_every_documented_area_group(cloud: str) -> None:
    asked = {e["area"] for e in load_golden(cloud)}
    # output_delivery describes our own deliverables, so no vendor page answers it; AI governance
    # is answered mainly by the standards packs, and its vendor pages sit under the AI platform's
    uncovered = [
        group
        for group, areas in COVERAGE_GROUPS.items()
        if group not in ("output", "ai_governance") and not asked & {a.value for a in areas}
    ]
    assert uncovered == []
