from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from pydantic import ValidationError

from csa.config import Settings
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.hooks.cache import TOOL_KINDS
from csa.hooks.evidence import EVIDENCE_TOOLS
from sitemapper.docsmap import DocsMap
from sitemapper.models import Guide, MapConfig, Node
from sitemapper.store import MapStore
from sitemapper.urls import canonical_key, in_scope
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import VENDORS
from tests.grounding.test_backend import FakeBackend

NOW = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
AWS_HOST = "docs.aws.amazon.com"
BASE_A = f"https://{AWS_HOST}/alpha/latest/guide/"
BASE_B = f"https://{AWS_HOST}/bravo/latest/guide/"
LEARN_BASE = "https://learn.microsoft.com/en-us/azure/azure-functions/"
LONG = "x" * 150
SOURCES = REPO_ROOT / "config" / "sources"


def _guide(site: str, root: str, name: str, tokens: str) -> Guide:
    return Guide(site=site, root=root, name=name, tokens=tokens)


def _node(base: str, i: int, title: str, **fields: Any) -> Node:
    url = f"{base}page{i}.html"
    return Node(url=url, key=canonical_key(url), title=title, ord=i, **fields)


@dataclass
class Env:
    tools: GroundingTools
    store: MapStore
    dm: DocsMap

    def load(
        self, base: str, nodes: list[Node], *, name: str = "Guide", tokens: str = "alpha"
    ) -> None:
        site = base.split("/")[2]
        self.store.replace_directory(site, [_guide(site, base, name, tokens)], "d", "h", NOW)
        self.store.replace_guide_tree(
            base, nodes, toc_hash="t", toc_url=None, etag=None, last_modified=None, now=NOW
        )

    async def browse(self, **args: Any) -> dict[str, Any]:
        out = json.loads(await self.tools["browse_docs"].ainvoke(args))
        assert isinstance(out, dict)
        return out

    async def raw(self, **args: Any) -> str:
        return str(await self.tools["browse_docs"].ainvoke(args))


MakeEnv = Callable[..., Env]


def _no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected request {request.url}")


@pytest.fixture
async def make_env(s: Settings, tmp_path: Path) -> AsyncIterator[MakeEnv]:
    opened: list[tuple[Env, httpx.AsyncClient]] = []
    maps = {c: SourceMap.load(SOURCES / f"{c}.yaml") for c in ("gcp", "aws", "azure")}

    def build(cloud: str = "aws") -> Env:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_no_network))
        store = MapStore(tmp_path / f"map{len(opened)}.sqlite")
        cfgs = [m.docs_map for m in maps.values() if m.docs_map]
        dm = DocsMap(
            store,
            MapConfig(),
            client=client,
            clock=lambda: NOW,
            seeds={c.site: c.guides() for c in cfgs},
            scopes={c.site: c.scope() for c in cfgs},
        )
        tools = GroundingTools(
            s, cloud=cloud, backend=FakeBackend(), source_maps=maps, vendors=VENDORS,  # type: ignore[arg-type]
            client=client, docs_map=dm,
        )  # fmt: skip
        env = Env(tools, store, dm)
        opened.append((env, client))
        return env

    yield build
    for env, client in opened:
        await env.dm.aclose()
        env.store.close()
        await client.aclose()


def _tokens(out: str) -> int:
    return math.ceil(len(out) / 3)


def _hit_count(out: dict[str, Any]) -> int:
    return sum(len(g["hits"]) for g in out["guides"])


def _long_guide(env: Env) -> None:
    crumbs = ("Alpha section", "Beta section", "Gamma section", "Delta section")
    env.load(
        BASE_A,
        [_node(BASE_A, i, f"alpha {i} {LONG}", breadcrumbs=crumbs) for i in range(40)],
    )


def _two_guides(env: Env) -> None:
    site = AWS_HOST
    env.store.replace_directory(
        site,
        [_guide(site, BASE_A, "Alpha", "alpha beta"), _guide(site, BASE_B, "Bravo", "alpha")],
        "d",
        "h",
        NOW,
    )
    for base, count in ((BASE_A, 3), (BASE_B, 20)):
        env.store.replace_guide_tree(
            base,
            [_node(base, i, f"alpha item {i}") for i in range(count)],
            toc_hash=base,
            toc_url=None,
            etag=None,
            last_modified=None,
            now=NOW,
        )


def _children(env: Env) -> None:
    parent = _node(BASE_A, 0, "Parent")
    kids = [
        _node(BASE_A, i + 1, f"child {i:02d}", breadcrumbs=("Parent",), parent_key=parent.key)
        for i in range(40)
    ]
    env.load(BASE_A, [parent, *kids])


@pytest.mark.parametrize(
    ("case", "args"),
    [
        ("long", {"query": "alpha"}),
        ("two_guides", {"query": "alpha beta"}),
        ("tree", {"guide": BASE_A, "node": "page0.html"}),
    ],
)
async def test_browse_docs_caps_15_hits_and_600_tokens(
    make_env: MakeEnv, case: str, args: dict[str, Any]
) -> None:
    env = make_env()
    {"long": _long_guide, "two_guides": _two_guides, "tree": _children}[case](env)
    raw = await env.raw(**args)
    out = json.loads(raw)
    assert _hit_count(out) <= 15
    assert _tokens(raw) < 600
    if case == "two_guides":
        assert [len(g["hits"]) for g in out["guides"]] == [3, 12]
    if case == "tree":
        assert _hit_count(out) == 15 and out["more"] == 25
        nxt = await env.browse(guide=BASE_A, node="page0.html", offset=15)
        assert _hit_count(nxt) == 15 and nxt["more"] == 10


async def test_browse_docs_search_trim_hints_and_ignores_offset(make_env: MakeEnv) -> None:
    env = make_env()
    _long_guide(env)
    first = await env.browse(query="alpha")
    assert "more" not in first and first["hint"] == "narrow the query"
    assert await env.browse(query="alpha", offset=5) == first


async def test_browse_docs_token_trim_reports_more(make_env: MakeEnv) -> None:
    env = make_env()
    parent = _node(BASE_A, 0, "Parent")
    crumbs = ("a" * 30, "b" * 30, "c" * 30)
    kids = [
        _node(BASE_A, i + 1, f"{i:02d}".ljust(80, "t"), breadcrumbs=crumbs, parent_key=parent.key)
        for i in range(40)
    ]
    env.load(BASE_A, [parent, *kids])
    out = await env.browse(guide=BASE_A, node="page0.html")
    shown = _hit_count(out)
    assert 0 < shown < 15 and out["more"] == 40 - shown
    assert all(len(h[0]) <= 80 and len(h[1]) <= 60 for g in out["guides"] for h in g["hits"])
    nxt = await env.browse(guide=BASE_A, node="page0.html", offset=shown)
    assert nxt["guides"][0]["hits"][0][0].startswith(f"{shown:02d}")


async def test_browse_docs_url_relative_under_base_absolute_across_folders(
    make_env: MakeEnv,
) -> None:
    env = make_env("azure")
    other = "https://learn.microsoft.com/en-us/azure/azure-monitor/overview"
    nodes = [
        _node(LEARN_BASE, 1, "functions monitoring", lastmod=datetime(2026, 11, 2, tzinfo=UTC)),
        Node(url=other, key=canonical_key(other), title="functions monitor overview", ord=2),
    ]
    env.load(LEARN_BASE, nodes, name="Azure Functions", tokens="azure functions")
    [group] = (await env.browse(query="azure functions monitoring"))["guides"]
    assert group["base"] == LEARN_BASE
    assert sorted(group["hits"]) == [
        ["functions monitor overview", "", other],
        ["functions monitoring", "", "page1.html", "2026-11-02"],
    ]


async def test_browse_docs_tree_mode(make_env: MakeEnv) -> None:
    env = make_env()
    parent = _node(BASE_A, 0, "Parent")
    heading = Node(url=None, key=f"{BASE_A}#h1", title="Section", ord=1, parent_key=parent.key)
    leaf = _node(BASE_A, 2, "Inside", breadcrumbs=("Parent", "Section"), parent_key=heading.key)
    env.load(BASE_A, [parent, heading, leaf])
    top = await env.browse(guide=BASE_A.rstrip("/"))
    assert top["guides"][0]["hits"] == [["Parent", "", "page0.html"]]
    section = await env.browse(guide=BASE_A, node="page0.html")
    assert section["guides"][0]["hits"] == [["Section", "", "#h1"]]
    inside = await env.browse(guide=BASE_A, node="#h1")
    assert inside["guides"][0]["hits"] == [["Inside", "Parent › Section", "page2.html"]]


async def test_browse_docs_without_a_map_is_unverified(
    s: Settings, tmp_path: Path, make_env: MakeEnv
) -> None:
    env = make_env()
    bare = GroundingTools(
        s, cloud="aws", backend=FakeBackend(),  # type: ignore[arg-type]
        source_maps={"aws": SourceMap.load(SOURCES / "aws.yaml")}, vendors=VENDORS,
        client=env.tools._client,
    )  # fmt: skip
    out = json.loads(str(await bare["browse_docs"].ainvoke({"query": "lambda"})))
    assert out["status"] == "UNVERIFIED"
    assert bare.docs_guide_changed_at(BASE_A) is None


async def test_browse_docs_cold_map_is_unverified_not_an_error(make_env: MakeEnv) -> None:
    env = make_env()
    out = await env.browse(query="lambda concurrency")
    assert out["status"] == "UNVERIFIED" and "search_aws_docs" in out["reason"]


def test_browse_docs_is_not_evidence_or_cached() -> None:
    assert "browse_docs" not in EVIDENCE_TOOLS | set(TOOL_KINDS)


def test_every_role_with_docs_search_has_browse_docs_and_framing_does_not(s: Settings) -> None:
    for role, tools in s.hooks.tool_policy.items():
        has_search = any(t.startswith("search_") and t.endswith("_docs") for t in tools)
        assert ("browse_docs" in tools) == has_search, role
    assert "browse_docs" in s.hooks.tool_policy["gcp_lead"]
    assert "browse_docs" not in s.hooks.tool_policy["framing"]


async def test_grounding_tools_aclose_closes_docs_map(make_env: MakeEnv) -> None:
    env = make_env()
    env.dm.start_prewarm(AWS_HOST, ["compute_model"])
    await env.tools.aclose()
    assert all(t.done() for t in (*env.dm._loads.values(), *env.dm._tasks))
    with pytest.raises(Exception, match="closed"):
        env.store.stats()


def test_tests_never_read_the_real_map(s: Settings, tmp_path: Path) -> None:
    assert Path(s.paths.docs_map).is_relative_to(tmp_path)


# ---- seeds and source map validation


def _raw(cloud: str) -> dict[str, Any]:
    raw = yaml.safe_load((SOURCES / f"{cloud}.yaml").read_text())
    raw.pop("x-entries")
    raw["map_version"] = str(raw.pop("version"))
    return raw


@pytest.mark.parametrize(
    ("cloud", "root", "mode"),
    [
        ("aws", "https://docs.aws.amazon.com/", "domain"),
        ("azure", "https://learn.microsoft.com/en-us/azure/", "root_path"),
        ("gcp", "https://docs.cloud.google.com/", "domain"),
    ],
)
def test_docs_map_seeds_validate(cloud: str, root: str, mode: str) -> None:
    source = SourceMap.load(SOURCES / f"{cloud}.yaml")
    cfg = source.docs_map
    assert cfg is not None
    assert (cfg.crawl, cfg.render) == (False, False)
    assert len(cfg.seeds) >= 30 and all(s.name for s in cfg.seeds)
    assert {a for s in cfg.seeds for a in s.areas} == set(source.areas)
    scope = cfg.scope()
    assert (scope.root, scope.mode) == (root, mode)
    assert all(g.seeded and g.tokens for g in cfg.guides())


def test_docs_map_validator_rejects_off_host_unknown_area_and_unseeded_area() -> None:
    off = _raw("aws")
    off["docs_map"]["seeds"][0]["root"] = "https://example.com/x/"
    unknown = _raw("aws")
    unknown["docs_map"]["seeds"][0]["areas"] = ["not_an_area"]
    unseeded = _raw("aws")
    for seed in unseeded["docs_map"]["seeds"]:
        seed["areas"] = [a for a in seed.get("areas", []) if a != "caching"]
    for raw, message in (
        (off, "off the official"),
        (unknown, "not_an_area"),
        (unseeded, "caching"),
    ):
        with pytest.raises(ValidationError, match=message):
            SourceMap.model_validate(raw)


@pytest.mark.parametrize(
    ("cloud", "urls"),
    [
        (
            "azure",
            [
                "https://learn.microsoft.com/en-us/azure/templates/microsoft.compute/virtualmachines",
                "https://learn.microsoft.com/en-us/azure/azure-monitor/reference/supported-metrics/metrics-index",
            ],
        ),
        (
            "gcp",
            [
                "https://docs.cloud.google.com/java/docs/reference/google-cloud-storage/latest/overview",
                "https://docs.cloud.google.com/sdk/gcloud/reference/run/deploy",
            ],
        ),
    ],
)
def test_d14_excludes_match_real_urls_and_spare_seeds(cloud: str, urls: list[str]) -> None:
    cfg = SourceMap.load(SOURCES / f"{cloud}.yaml").docs_map
    assert cfg is not None
    scope = cfg.scope()
    assert all(not in_scope(u, scope) for u in urls)
    assert all(in_scope(s.root, scope) for s in cfg.seeds)
    assert scope.exclude


@pytest.mark.parametrize(
    ("cloud", "query", "root"),
    [
        ("aws", "rotate secrets manager secret", "secretsmanager/latest/userguide/"),
        ("aws", "sqs dead letter queue", "AWSSimpleQueueService/latest/SQSDeveloperGuide/"),
        ("azure", "aks node pool autoscaling", "aks/"),
        ("gcp", "gke autopilot", "kubernetes-engine/docs/"),
    ],
)
def test_seed_queries_route_to_seed(tmp_path: Path, cloud: str, query: str, root: str) -> None:
    cfg = SourceMap.load(SOURCES / f"{cloud}.yaml").docs_map
    assert cfg is not None
    store = MapStore(tmp_path / "seeds.sqlite")
    try:
        store.replace_directory(cfg.site, cfg.guides(), "d", "h", NOW)
        top = store.route(query, site=cfg.site)[0]
        assert top.root.endswith(root)
    finally:
        store.close()


class _Prewarm:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def start_prewarm(self, site: str, areas: Any) -> None:
        self.calls.append((site, [str(a) for a in areas]))


def test_design_node_prewarms_the_areas_being_designed(s: Settings) -> None:
    from csa.cloud.design_agent import _start_docs_prewarm
    from csa.context import build_context
    from csa.schemas.decision import CoverageArea

    maps = {"aws": SourceMap.load(SOURCES / "aws.yaml")}
    warm = _Prewarm()
    ctx = build_context(s, source_maps=maps, docs_map=warm)
    _start_docs_prewarm(ctx, "aws", [CoverageArea.caching])
    _start_docs_prewarm(ctx, "aws", None)
    assert warm.calls[0] == (AWS_HOST, ["caching"])
    assert len(warm.calls[1][1]) == len(CoverageArea)
    _start_docs_prewarm(build_context(s, source_maps=maps), "aws", None)
