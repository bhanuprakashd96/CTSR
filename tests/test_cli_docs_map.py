from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from csa import cli
from csa.config import Settings
from csa.grounding.source_map import SourceMap
from sitemapper.fetcher import Fetcher
from sitemapper.store import MapStore
from tests.conftest import REPO_ROOT
from tests.sitemapper.test_docsmap import (
    AWS_INDEX,
    FIXTURES,
    GCP_DOCS,
    RUN,
    RUN_LEAF,
    FakeTime,
    World,
    aws_directory,
    aws_toc,
    devsite_directory,
    nav_page,
)

FULL_NAV_LINKS = 25


def _seed_roots(cloud: str) -> list[str]:
    cfg = SourceMap.load(REPO_ROOT / "config" / "sources" / f"{cloud}.yaml").docs_map
    assert cfg is not None
    return [s.root for s in cfg.seeds]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    ft = FakeTime()
    served = World(ft, {})
    monkeypatch.setattr(
        cli, "_docs_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(served))
    )
    monkeypatch.setattr(
        cli,
        "_docs_fetcher",
        lambda config, client: Fetcher(config, client, clock=ft.clock, sleep=ft.sleep),
    )
    return served


def _stored_guides(s: Settings) -> int:
    store = MapStore(Path(s.paths.docs_map))
    try:
        return store.stats()["guides"]
    finally:
        store.close()


def test_docs_map_cli_builds_seeds_only_on_aws(world: World, s: Settings) -> None:
    roots = _seed_roots("aws")
    world.serve(AWS_INDEX, aws_directory(*roots))
    for root in roots:
        world.serve(root + "toc-contents.json", aws_toc(("welcome", "Welcome")))
    assert cli.main(["docs", "map", "--cloud", "aws"], s) == 0
    assert sorted(world.urls()) == sorted([AWS_INDEX, *(r + "toc-contents.json" for r in roots)])
    assert _stored_guides(s) == len(roots)


def test_docs_map_cli_builds_seeds_only_on_gcp(world: World, s: Settings) -> None:
    roots = _seed_roots("gcp")
    world.serve(GCP_DOCS, devsite_directory("run", "bigquery"))
    world.serve(RUN, (FIXTURES / "gcp_run_docs_root.html").read_bytes())
    world.serve(RUN_LEAF, (FIXTURES / "gcp_run_docs_leaf.html").read_bytes())
    for root in roots:
        product = root.split("/")[3]
        if root not in world.routes:
            world.serve(root, nav_page(*(f"/{product}/docs/p{i}" for i in range(FULL_NAV_LINKS))))
    assert cli.main(["docs", "map", "--cloud", "gcp"], s) == 0
    gets = world.urls()
    assert gets.count(RUN) == 1 and gets.count(RUN_LEAF) == 1
    assert len(gets) == 1 + len(roots) + 1


def test_docs_map_cli_guide_flag_loads_only_that_guide(world: World, s: Settings) -> None:
    roots = _seed_roots("aws")
    world.serve(AWS_INDEX, aws_directory(*roots))
    world.serve(roots[0] + "toc-contents.json", aws_toc(("welcome", "Welcome")))
    assert cli.main(["docs", "map", "--cloud", "aws", "--guide", roots[0]], s) == 0
    assert world.urls() == [AWS_INDEX, roots[0] + "toc-contents.json"]
