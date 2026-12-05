from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from sitemapper import build as build_module
from sitemapper.build import BuildReport, build, estimate
from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, MapConfig, RenderUnavailable, Scope
from sitemapper.sites import adapter_for
from sitemapper.store import MapStore
from tests.sitemapper.test_docsmap import (
    AWS,
    AWS_INDEX,
    EXAMPLE,
    FUNCTIONS,
    GCP,
    GCP_DOCS,
    LAMBDA,
    LEARN,
    LEARN_BREAD,
    LEARN_ROOT,
    RUN,
    RUN_LEAF,
    Clock,
    FakeTime,
    World,
    aws_directory,
    aws_toc,
    devsite_directory,
    fixture,
    learn_directory,
    sitemap_index,
    urlset,
)

EXAMPLE_INDEX = f"https://{EXAMPLE}/sitemap.xml"
EXAMPLE_ROBOTS = {EXAMPLE: f"Sitemap: {EXAMPLE_INDEX}\n"}
AWS_SCOPE = Scope(root=f"https://{AWS}/", mode="domain")
BUILD_STAMP = "2026-01-01"


class _Abort(BaseException):
    """Not an Exception, so no retry or `except Exception` can swallow it."""


@dataclass
class Env:
    world: World
    store: MapStore
    client: httpx.AsyncClient
    fetcher: Fetcher
    config: MapConfig
    clock: Clock
    abort_after: int | None = None

    def serve(self, url: str, body: bytes | str = b"", status: int = 200) -> None:
        self.world.serve(url, body, status)

    async def run(self, scope: Scope, **kwargs: Any) -> BuildReport:
        return await build(
            scope,
            self.store,
            self.config,
            client=self.client,
            fetcher=self.fetcher,
            clock=self.clock,
            **kwargs,
        )

    def gets(self) -> list[str]:
        return self.world.urls("GET")

    def reset(self) -> None:
        self.world.sent.clear()


Make = Callable[..., Env]


@pytest.fixture
async def make(tmp_path: Path) -> AsyncIterator[Make]:
    opened: list[Env] = []

    def factory(
        config: MapConfig | None = None,
        *,
        robots: dict[str, str] | None = None,
        abort_after: int | None = None,
    ) -> Env:
        env: Env
        cfg = config or MapConfig()
        ft = FakeTime()
        world = World(ft, robots or {})

        async def transport(request: httpx.Request) -> httpx.Response:
            if (
                env.abort_after is not None
                and request.url.path != "/robots.txt"
                and len(world.sent) >= env.abort_after
            ):
                raise _Abort
            return await world(request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        fetcher = Fetcher(cfg, client, clock=ft.clock, sleep=ft.sleep)
        store = MapStore(tmp_path / f"b{len(opened)}.sqlite")
        env = Env(world, store, client, fetcher, cfg, Clock(), abort_after)
        opened.append(env)
        return env

    yield factory
    for env in opened:
        env.store.close()
        await env.client.aclose()


def aws_guides(count: int) -> list[str]:
    return [f"https://{AWS}/svc{i}/latest/userguide/" for i in range(count)]


def serve_aws(env: Env, roots: list[str], *, l2: bool = True) -> None:
    env.serve(AWS_INDEX, aws_directory(*roots))
    for root in roots:
        env.serve(root + "toc-contents.json", aws_toc(("welcome", "What is it")))
        if l2:
            env.serve(root + "sitemap.xml", urlset(root + "welcome.html", root + "extra.html"))


def serve_example(env: Env, children: list[str], *, failing: str | None = None) -> list[str]:
    urls = [f"https://{EXAMPLE}/docs/{name}/sitemap.xml" for name in children]
    env.serve(EXAMPLE_INDEX, sitemap_index(*((u, BUILD_STAMP) for u in urls)))
    for name, url in zip(children, urls, strict=True):
        page = f"https://{EXAMPLE}/docs/{name}/intro/setup-steps"
        env.serve(url, b"" if name == failing else urlset(page), 500 if name == failing else 200)
    return [f"https://{EXAMPLE}/docs/{name}/" for name in children]


async def test_defaults_fetch_no_content_pages(make: Make) -> None:
    aws = make()
    serve_aws(aws, [LAMBDA])
    await aws.run(AWS_SCOPE, all_guides=True)
    assert set(aws.gets()) <= {AWS_INDEX, LAMBDA + "toc-contents.json", LAMBDA + "sitemap.xml"}

    learn = make()
    learn.serve(LEARN_BREAD, learn_directory(("azure-functions", "Functions")))
    learn.serve(FUNCTIONS + "toc.json", fixture("learn_functions_toc.json"))
    await learn.run(Scope(root=LEARN_ROOT, locale="en-us"), all_guides=True)
    assert set(learn.gets()) <= {LEARN_BREAD, FUNCTIONS + "toc.json"}
    assert learn.store.stats()["nodes"] > 0

    gcp = make()
    gcp.serve(GCP_DOCS, devsite_directory("run"))
    gcp.serve(RUN, fixture("gcp_run_docs_root.html"))
    gcp.serve(RUN_LEAF, fixture("gcp_run_docs_leaf.html"))
    await gcp.run(Scope(root=f"https://{GCP}/", mode="domain"), all_guides=True)
    assert set(gcp.gets()) <= {GCP_DOCS, RUN, RUN_LEAF}
    assert gcp.store.stats()["nodes"] > 0


async def test_cloud_guide_root_loads_that_guide_only(make: Make) -> None:
    env = make()
    serve_aws(env, [LAMBDA, f"https://{AWS}/secretsmanager/latest/userguide/"])
    report = await env.run(Scope(root=LAMBDA))
    assert env.gets() == [AWS_INDEX, LAMBDA + "toc-contents.json"]
    assert report.complete and report.nodes == 1 and not report.directory_only


async def test_cloud_site_root_is_directory_only(make: Make) -> None:
    env = make()
    serve_aws(env, aws_guides(3))
    report = await env.run(AWS_SCOPE)
    assert env.gets() == [AWS_INDEX]
    assert report.directory_only and report.guides == 0 and report.complete


async def test_explicit_guides_load_even_without_all(make: Make) -> None:
    env = make()
    roots = aws_guides(3)
    serve_aws(env, roots)
    report = await env.run(AWS_SCOPE, guides=[roots[1]])
    assert env.gets() == [AWS_INDEX, roots[1] + "toc-contents.json"]
    assert report.guides == 1


async def test_unknown_explicit_guide_is_reported_failed(make: Make) -> None:
    env = make()
    serve_aws(env, aws_guides(1))
    report = await env.run(AWS_SCOPE, guides=[f"https://{AWS}/nope/latest/guide/"])
    assert report.failed == [f"https://{AWS}/nope/latest/guide/"] and not report.complete


async def test_all_prints_estimate_after_directory_and_before_tocs(make: Make) -> None:
    env = make(robots={AWS: "User-agent: *\nCrawl-delay: 5\n"})
    roots = aws_guides(6)
    serve_aws(env, roots)
    estimates: list[tuple[int, float]] = []
    first_toc = roots[0] + "toc-contents.json"
    inner = env.world.routes[first_toc]

    def watch(request: httpx.Request) -> httpx.Response:
        assert estimates, "estimate must come before the first TOC request"
        return inner(request)

    env.world.routes[first_toc] = watch
    await env.run(AWS_SCOPE, all_guides=True, on_estimate=lambda n, s: estimates.append((n, s)))
    assert estimates == [(12, 60.0)]
    assert env.gets()[0] == AWS_INDEX


async def test_all_on_learn_and_gcp_reads_no_sitemap_children(make: Make) -> None:
    learn = make()
    learn.serve(LEARN_BREAD, learn_directory(("azure-functions", "Functions"), ("aks", "AKS")))
    learn.serve(FUNCTIONS + "toc.json", fixture("learn_functions_toc.json"))
    learn.serve(LEARN_ROOT + "aks/toc.json", fixture("learn_functions_toc.json"))
    report = await learn.run(Scope(root=LEARN_ROOT, locale="en-us"), all_guides=True)
    assert report.guides == 2
    assert not [u for u in learn.gets() if "sitemap" in u]

    gcp = make()
    gcp.serve(GCP_DOCS, devsite_directory("run", "gemini-enterprise-agent-platform"))
    gcp.serve(RUN, fixture("gcp_run_docs_root.html"))
    gcp.serve(RUN_LEAF, fixture("gcp_run_docs_leaf.html"))
    agent = f"https://{GCP}/gemini-enterprise-agent-platform/docs/"
    gcp.serve(agent, fixture("gcp_agent_platform_root.html"))
    gcp.serve(f"https://{GCP}/sitemap_1_of_80.xml", urlset(RUN_LEAF))
    report = await gcp.run(Scope(root=f"https://{GCP}/", mode="domain"), all_guides=True)
    assert report.guides == 2
    assert not [u for u in gcp.gets() if "sitemap" in u]


async def test_one_guide_500_is_reported_and_retried_next_run(make: Make) -> None:
    env = make(robots=EXAMPLE_ROBOTS)
    roots = serve_example(env, ["a", "b", "c"], failing="b")
    scope = Scope(root=f"https://{EXAMPLE}/docs/")
    report = await env.run(scope)
    assert report.failed == [roots[1]] and not report.complete and report.guides == 2

    env.reset()
    serve_example(env, ["a", "b", "c"])
    report = await env.run(scope)
    assert env.gets() == [EXAMPLE_INDEX, f"https://{EXAMPLE}/docs/b/sitemap.xml"]
    assert report.complete and report.guides == 3


async def test_interrupted_build_resumes(make: Make) -> None:
    names = ["a", "b", "c", "d", "e"]
    env = make(robots=EXAMPLE_ROBOTS, abort_after=3)
    serve_example(env, names)
    scope = Scope(root=f"https://{EXAMPLE}/docs/")
    with pytest.raises(_Abort):
        await env.run(scope)
    assert env.store.stats()["loaded_guides"] == 2

    env.reset()
    env.abort_after = None
    report = await env.run(scope)
    refetched = {u for u in env.gets() if u != EXAMPLE_INDEX}
    assert refetched == {f"https://{EXAMPLE}/docs/{n}/sitemap.xml" for n in names[2:]}
    assert report.complete and report.guides == 5
    urls = [n.url for g in env.store.iter_guides() for n in env.store.iter_nodes(g.root) if n.url]
    assert len(urls) == len(set(urls)) == 5


async def test_all_build_removes_dropped_sitemap_urls(make: Make) -> None:
    env = make()
    env.serve(AWS_INDEX, aws_directory(LAMBDA))
    env.serve(LAMBDA + "toc-contents.json", aws_toc(("welcome", "What is Lambda")))
    page_a, page_b = LAMBDA + "page-a.html", LAMBDA + "page-b.html"
    env.serve(LAMBDA + "sitemap.xml", urlset(page_a, page_b))
    await env.run(AWS_SCOPE, all_guides=True)
    assert {n.url for n in env.store.iter_nodes(LAMBDA)} >= {page_a, page_b}

    env.serve(LAMBDA + "sitemap.xml", urlset(page_a))
    env.clock.now += timedelta(days=env.config.l2_ttl_days + 1)
    await env.run(AWS_SCOPE, all_guides=True)
    urls = {n.url for n in env.store.iter_nodes(LAMBDA)}
    assert page_a in urls and page_b not in urls


async def test_render_without_crawl_warns_and_does_nothing(
    make: Make, caplog: pytest.LogCaptureFixture
) -> None:
    env = make(MapConfig(render=True), robots=EXAMPLE_ROBOTS)
    serve_example(env, ["a"])
    with caplog.at_level(logging.WARNING, logger="sitemapper.build"):
        report = await env.run(Scope(root=f"https://{EXAMPLE}/docs/"))
    assert "render" in caplog.text and report.crawl is None and report.complete
    assert env.gets() == [EXAMPLE_INDEX, f"https://{EXAMPLE}/docs/a/sitemap.xml"]


async def test_crawl_runs_after_the_map_and_reports_the_cap(make: Make) -> None:
    env = make(MapConfig(crawl=True, max_pages=1), robots=EXAMPLE_ROBOTS)
    serve_example(env, ["a"])
    root = f"https://{EXAMPLE}/docs/"
    env.world.routes[root] = lambda _r: httpx.Response(
        200, text="<html><title>Home</title><a href='/docs/x'>x</a></html>",
        headers={"content-type": "text/html"},
    )  # fmt: skip
    report = await env.run(Scope(root=root))
    assert report.crawl is not None and report.crawl.fetched == 1
    assert report.capped == [root] and not report.complete


async def test_render_unavailable_propagates(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    class Missing:
        def __init__(self, config: MapConfig) -> None: ...

        async def __aenter__(self) -> Missing:
            raise RenderUnavailable("install it")

        async def __aexit__(self, *exc: object) -> None: ...

    monkeypatch.setattr(build_module, "PlaywrightRenderer", Missing)
    env = make(MapConfig(crawl=True, render=True), robots=EXAMPLE_ROBOTS)
    serve_example(env, ["a"])
    with pytest.raises(RenderUnavailable):
        await env.run(Scope(root=f"https://{EXAMPLE}/docs/"))


def test_estimate_counts_requests_per_adapter_kind() -> None:
    aws = [Guide(site=AWS, root=LAMBDA, name="Lambda", tokens="lambda")]
    assert estimate(aws, adapter_for(AWS), 5.0) == (2, 10.0)
    gcp = [Guide(site=GCP, root=RUN, name="Run", tokens="run")]
    assert estimate(gcp, adapter_for(GCP), 0.5) == (2, 1.0)
    learn = [Guide(site=LEARN, root=FUNCTIONS, name="F", tokens="f")]
    assert estimate(learn, adapter_for(LEARN), 0.5) == (1, 0.5)
    kids = tuple(f"https://{EXAMPLE}/s{i}.xml" for i in range(3))
    generic = [Guide(site=EXAMPLE, root=f"https://{EXAMPLE}/", name="x", tokens="x", sitemaps=kids)]
    assert estimate(generic, adapter_for(EXAMPLE), 0.5) == (3, 1.5)
    assert estimate([], adapter_for(AWS), 5.0) == (0, 0.0)
