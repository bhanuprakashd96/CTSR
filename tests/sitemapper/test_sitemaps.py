from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import httpx
import pytest

from sitemapper.fetcher import Fetcher
from sitemapper.models import MapConfig, Scope
from sitemapper.sitemaps import child_may_contain, index_url, list_children, read_sitemap

FIXTURES = Path(__file__).parent / "fixtures"
NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'


class Server:
    """MockTransport serving fixed bodies by URL; unknown URLs are 404."""

    def __init__(self, routes: Mapping[str, httpx.Response | bytes], robots: str = "") -> None:
        self.routes = routes
        self.robots = robots
        self.requested: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=self.robots)
        url = str(request.url)
        self.requested.append(url)
        found = self.routes.get(url)
        if found is None:
            return httpx.Response(404)
        return found if isinstance(found, httpx.Response) else httpx.Response(200, content=found)

    def fetcher(self) -> Fetcher:
        async def no_sleep(_: float) -> None:
            return None

        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return Fetcher(MapConfig(), client, sleep=no_sleep)


def _urlset(*items: str) -> bytes:
    return f"<urlset {NS}>{''.join(items)}</urlset>".encode()


def _index(*children: str) -> bytes:
    body = "".join(f"<sitemap><loc>{c}</loc></sitemap>" for c in children)
    return f"<sitemapindex {NS}>{body}</sitemapindex>".encode()


async def test_out_of_scope_and_locale_children_are_dropped() -> None:
    index = "https://docs.aws.amazon.com/sitemap_index.xml"
    server = Server(
        {index: (FIXTURES / "sitemap_index_aws.xml").read_bytes()},
        robots=f"User-agent: *\nDisallow:\nSitemap: {index}\n",
    )
    scope = Scope(root="https://docs.aws.amazon.com/lambda/latest/dg/", locale="en-us")
    children = await list_children(scope, server.fetcher())
    assert [c for c, _ in children] == ["https://docs.aws.amazon.com/lambda/latest/dg/sitemap.xml"]


def test_learn_children_selected_by_docset_and_locale() -> None:
    scope = Scope(root="https://learn.microsoft.com/en-us/azure/", locale="en-us")
    base = "https://learn.microsoft.com/"
    assert child_may_contain(base + "azure_en-us_1.xml", scope)
    assert not child_may_contain(base + "azure_de-de_1.xml", scope)
    assert not child_may_contain(base + "azure-sphere_en-us_1.xml", scope)


def test_generic_opaque_children_without_scope_locale() -> None:
    scope = Scope(root="https://example.com/docs/", locale=None)
    assert child_may_contain("https://example.com/docs_en-us_1.xml", scope)
    assert child_may_contain("https://example.com/docs_fr-fr_1.xml", scope)
    assert not child_may_contain("https://example.com/blog_en-us_1.xml", scope)


def test_generic_opaque_children_root_without_locale_segment() -> None:
    scope = Scope(root="https://example.com/docs/", locale="en-us")
    assert child_may_contain("https://example.com/docs_en-us_1.xml", scope)
    assert not child_may_contain("https://example.com/docs_fr-fr_1.xml", scope)
    assert not child_may_contain("https://example.com/api_en-us_1.xml", scope)


def test_numbered_and_empty_root_children() -> None:
    scope = Scope(root="https://docs.cloud.google.com/run/docs/")
    assert child_may_contain("https://docs.cloud.google.com/sitemap_3_of_80.xml", scope)
    assert child_may_contain(
        "https://example.com/anything_xx-yy_1.xml", Scope(root="https://example.com/")
    )
    assert not child_may_contain(
        "https://example.com/docs/private/sitemap.xml",
        Scope(root="https://example.com/docs/", exclude=("private",)),
    )


async def test_list_children_fetches_index_only() -> None:
    index = "https://example.com/sitemap.xml"
    body = (
        f"<sitemapindex {NS}>"
        "<sitemap><loc>https://example.com/docs/a/sitemap.xml</loc><lastmod>2026-01-02</lastmod></sitemap>"
        "<sitemap><loc>https://example.com/docs/b/sitemap.xml</loc>"
        "<lastmod>2026-02-03T04:05:06Z</lastmod></sitemap>"
        "<sitemap><loc>https://example.com/docs/c/sitemap.xml</loc></sitemap>"
        "</sitemapindex>"
    ).encode()
    server = Server({index: body}, robots=f"Sitemap: {index}\n")
    children = await list_children(Scope(root="https://example.com/docs/"), server.fetcher())
    assert server.requested == [index]
    assert children == [
        ("https://example.com/docs/a/sitemap.xml", "2026-01-02"),
        ("https://example.com/docs/b/sitemap.xml", "2026-02-03T04:05:06Z"),
        ("https://example.com/docs/c/sitemap.xml", None),
    ]


async def test_root_urlset_is_its_own_child() -> None:
    url = "https://example.com/sitemap.xml"
    server = Server({url: _urlset("<url><loc>https://example.com/docs/x</loc></url>")})
    children = await list_children(Scope(root="https://example.com/docs/"), server.fetcher())
    assert children == [(url, None)]


async def test_nested_indexes_are_followed_to_depth_3() -> None:
    top = "https://example.com/sitemap.xml"
    routes = {
        top: _index("https://example.com/docs/index1.xml"),
        "https://example.com/docs/index1.xml": _index("https://example.com/docs/index2.xml"),
        "https://example.com/docs/index2.xml": _index("https://example.com/docs/index3.xml"),
        "https://example.com/docs/index3.xml": _index("https://example.com/docs/index4.xml"),
        "https://example.com/docs/index4.xml": _index("https://example.com/docs/leaf.xml"),
    }
    server = Server(routes, robots=f"Sitemap: {top}\n")
    children = await list_children(Scope(root="https://example.com/docs/"), server.fetcher())
    assert children == [("https://example.com/docs/index4.xml", None)]
    assert len(server.requested) == 4


async def test_index_url_prefers_robots_then_probes() -> None:
    scope = Scope(root="https://example.com/docs/")
    declared = Server({}, robots="Sitemap: https://example.com/custom.xml\n")
    assert await index_url(scope, declared.fetcher()) == "https://example.com/custom.xml"
    fallback = Server({"https://example.com/sitemap_index.xml": b"x"})
    assert await index_url(scope, fallback.fetcher()) == "https://example.com/sitemap_index.xml"
    assert await index_url(scope, Server({}).fetcher()) is None


async def test_bad_sitemaps_are_reported_and_gzip_is_read() -> None:
    gz = gzip.compress(_urlset("<url><loc>https://example.com/a</loc></url>"))
    server = Server(
        {
            "https://example.com/html": httpx.Response(
                200, content=b"<html><body>hi</body></html>", headers={"content-type": "text/html"}
            ),
            "https://example.com/broken": _urlset("<url><loc>https://example.com/a")[:-9],
            "https://example.com/a.xml.gz": gz,
        }
    )
    fetcher = server.fetcher()
    assert await read_sitemap("https://example.com/html", fetcher) == ("bad", [])
    assert await read_sitemap("https://example.com/broken", fetcher) == ("bad", [])
    assert await read_sitemap("https://example.com/missing", fetcher) == ("bad", [])
    kind, entries = await read_sitemap("https://example.com/a.xml.gz", fetcher)
    assert kind == "urlset" and [e.loc for e in entries] == ["https://example.com/a"]


async def test_bom_prefixed_index_parses() -> None:
    raw = (FIXTURES / "sitemap_index_learn.xml").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    url = "https://learn.microsoft.com/sitemap_index.xml"
    kind, entries = await read_sitemap(url, Server({url: raw}).fetcher())
    assert kind == "index" and len(entries) == 4
    assert entries[0].lastmod is not None and entries[0].lastmod_raw == "2026-12-04"


async def test_streaming_parse_handles_xhtml_alternates(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("whole-document parse")

    monkeypatch.setattr(ET, "fromstring", forbidden)
    alternates = "".join(
        f'<xhtml:link rel="alternate" hreflang="l{i}" href="https://example.com/l{i}/x"/>'
        for i in range(10)
    )
    items = (
        f"<url><loc>https://example.com/p{i}</loc><lastmod>2026-12-05T04:38:05+00:00</lastmod>"
        f"{alternates}</url>"
        for i in range(20_000)
    )
    body = (
        f'<urlset {NS} xmlns:xhtml="http://www.w3.org/1999/xhtml">{"".join(items)}</urlset>'
    ).encode()
    url = "https://example.com/big.xml"
    kind, entries = await read_sitemap(url, Server({url: body}).fetcher())
    assert kind == "urlset" and len(entries) == 20_000
    assert entries[-1].loc == "https://example.com/p19999" and entries[-1].lastmod is not None
