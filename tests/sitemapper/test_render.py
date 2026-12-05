from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

from sitemapper.crawl import crawl
from sitemapper.fetcher import Fetcher
from sitemapper.models import MapConfig, RenderUnavailable, Scope
from sitemapper.render import PlaywrightRenderer, needs_render
from sitemapper.store import MapStore

ROOT = "https://docs.test/guide/"
SHELL = '<html><head><title>Shell</title></head><body><div id="root"></div></body></html>'
LONG_TEXT = "word " * 100


def test_needs_render_detects_empty_spa_shell() -> None:
    assert needs_render(SHELL)
    assert needs_render('<body><div id="__next"><script>x()</script> hi</div></body>')
    assert needs_render('<body><div id="app"></div><style>p{}</style></body>')
    assert not needs_render(f'<body><div id="root">{LONG_TEXT}</div></body>')
    assert not needs_render("<body><p>short static page</p></body>")


async def test_missing_playwright_raises_render_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "playwright", None)
    with pytest.raises(RenderUnavailable, match="uv sync --extra render"):
        async with PlaywrightRenderer(MapConfig(render=True)):
            pass


class FakeRenderer:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def html(self, url: str) -> str | None:
        self.urls.append(url)
        return (
            '<html><head><title>Rendered</title></head><body><div id="root">'
            f'<a href="{ROOT}b">b</a>{LONG_TEXT}</div></body></html>'
        )


async def test_crawl_uses_renderer_only_when_needed(tmp_path: Path) -> None:
    pages = {
        "/guide/a": SHELL,
        "/guide/b": f"<html><head><title>B</title></head><body>{LONG_TEXT}</body></html>",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(
            200, text=pages[request.url.path], headers={"content-type": "text/html"}
        )

    async def no_sleep(_: float) -> None:
        return None

    config = MapConfig(render=True)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = MapStore(tmp_path / "map.sqlite")
    renderer = FakeRenderer()
    try:
        stats = await crawl(
            [f"{ROOT}a"],
            Scope(root=ROOT),
            config,
            Fetcher(config, client, sleep=no_sleep),
            store,
            renderer=renderer,
        )
    finally:
        await client.aclose()
        store.close()
    assert renderer.urls == [f"{ROOT}a"]
    assert stats.fetched == 2


@pytest.mark.live
async def test_live_render_smoke() -> None:
    pytest.importorskip("playwright")
    async with PlaywrightRenderer(MapConfig(render=True)) as renderer:
        text = await renderer.html("https://example.com/")
    assert text is not None and "Example Domain" in text
