from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from sitemapper.crawl import CrawlStats, crawl
from sitemapper.fetcher import Fetcher
from sitemapper.models import MapConfig, Scope
from sitemapper.store import MapStore
from sitemapper.urls import canonical_key

ROOT = "https://docs.test/guide/"
SCOPE = Scope(root=ROOT)

Handler = Callable[[httpx.Request], httpx.Response]


def page(title: str, *links: str, canonical: str | None = None) -> str:
    head = f"<title>{title}</title>"
    if canonical:
        head += f'<link rel="canonical" href="{canonical}">'
    body = "".join(f'<a href="{href}">x</a>' for href in links)
    return f"<html><head>{head}</head><body>{body}</body></html>"


def html(text: str, **headers: str) -> httpx.Response:
    return httpx.Response(200, text=text, headers={"content-type": "text/html", **headers})


async def _no_sleep(_: float) -> None:
    return None


class Env:
    def __init__(self, tmp_path: Path, config: MapConfig, handler: Handler) -> None:
        self.sent: list[httpx.Request] = []

        def transport(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            self.sent.append(request)
            return handler(request)

        self.config = config
        self.store = MapStore(tmp_path / "map.sqlite")
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        self.fetcher = Fetcher(config, self.client, sleep=_no_sleep)

    async def run(self, seeds: list[str], **kwargs: object) -> CrawlStats:
        return await crawl(
            seeds,
            SCOPE,
            self.config,
            self.fetcher,
            self.store,
            **kwargs,  # type: ignore[arg-type]
        )

    @property
    def paths(self) -> list[str]:
        return [r.url.path for r in self.sent]


@pytest.fixture
async def make_env(tmp_path: Path):  # type: ignore[no-untyped-def]
    envs: list[Env] = []

    def factory(handler: Handler, **config: object) -> Env:
        env = Env(tmp_path, MapConfig(crawl=True, **config), handler)  # type: ignore[arg-type]
        envs.append(env)
        return env

    yield factory
    for env in envs:
        env.store.close()
        await env.client.aclose()


def tree(request: httpx.Request) -> httpx.Response:
    links = {
        "/guide/": ("/guide/a", "/guide/b"),
        "/guide/a": ("/guide/a1",),
        "/guide/b": ("/guide/b1",),
    }
    path = request.url.path
    return html(page(path, *links.get(path, ())))


async def test_bfs_stops_at_max_depth_and_max_pages(make_env) -> None:  # type: ignore[no-untyped-def]
    shallow = make_env(tree, max_depth=1)
    stats = await shallow.run([ROOT])
    assert shallow.paths == ["/guide/", "/guide/a", "/guide/b"]
    assert (stats.fetched, stats.capped) == (3, True)

    small = make_env(tree, max_pages=2)
    stats = await small.run([ROOT])
    assert small.paths == ["/guide/", "/guide/a"]
    assert (stats.fetched, stats.capped) == (2, True)

    full = make_env(tree)
    assert (await full.run([ROOT])).capped is False


async def test_dfs_visits_depth_first(make_env) -> None:  # type: ignore[no-untyped-def]
    env = make_env(tree)
    await env.run([ROOT], strategy="dfs")
    assert env.paths == ["/guide/", "/guide/a", "/guide/a1", "/guide/b", "/guide/b1"]


async def test_variants_collapse_to_one_canonical_row(make_env) -> None:  # type: ignore[no-untyped-def]
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/guide/old":
            return httpx.Response(301, headers={"location": "/guide/a"})
        return html(page("A | Docs", canonical="https://docs.test/guide/a"))

    env = make_env(handler)
    seeds = [f"{ROOT}a", f"{ROOT}a/", f"{ROOT}a#x", f"{ROOT}old", f"{ROOT}a?view=print"]
    await env.run(seeds)
    nodes = list(env.store.iter_nodes(ROOT))
    assert [(n.key, n.title, n.source) for n in nodes] == [
        ("https://docs.test/guide/a", "A", "crawl")
    ]
    found = env.store.find(canonical_key(f"{ROOT}old"))
    assert found is not None and found[1].key == nodes[0].key
    found = env.store.find(canonical_key(f"{ROOT}a?view=print"))
    assert found is not None and found[1].key == nodes[0].key


async def test_rerun_crawl_follows_links_of_304_pages(make_env) -> None:  # type: ignore[no-untyped-def]
    links = {"/guide/": ("/guide/a",), "/guide/a": ("/guide/b",)}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("if-none-match") == "v1":
            return httpx.Response(304)
        return html(page(request.url.path, *links.get(request.url.path, ())), etag="v1")

    env = make_env(handler)
    await env.run([ROOT])
    env.sent.clear()
    stats = await env.run([ROOT])
    assert env.paths == ["/guide/", "/guide/a", "/guide/b"]
    assert all(r.headers["if-none-match"] == "v1" for r in env.sent)
    assert stats.fetched == 3


async def test_redirect_out_of_scope_is_not_recorded(make_env) -> None:  # type: ignore[no-untyped-def]
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "docs.test":
            return httpx.Response(302, headers={"location": "https://other.test/y"})
        return html(page("Elsewhere"))

    env = make_env(handler)
    stats = await env.run([f"{ROOT}x"])
    assert list(env.store.iter_nodes(ROOT)) == []
    assert env.store.find(canonical_key(f"{ROOT}x")) is None
    assert (stats.fetched, stats.skipped) == (0, 1)


async def test_non_html_responses_are_not_parsed(make_env) -> None:  # type: ignore[no-untyped-def]
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"%PDF <a href='/guide/a'>", headers={"content-type": "application/pdf"}
        )

    env = make_env(handler)
    stats = await env.run([f"{ROOT}file.pdf"])
    assert env.paths == ["/guide/file.pdf"]
    assert list(env.store.iter_nodes(ROOT)) == []
    assert (stats.fetched, stats.skipped) == (0, 1)


async def test_failed_fetches_are_counted(make_env) -> None:  # type: ignore[no-untyped-def]
    env = make_env(lambda r: httpx.Response(404))
    stats = await env.run([ROOT])
    assert (stats.fetched, stats.failed) == (0, 1)
