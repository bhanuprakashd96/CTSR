from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from sitemapper.fetcher import Fetcher, SitemapTooLarge, parse_retry_after
from sitemapper.models import MapConfig
from sitemapper.robots import Robots

FIXTURES = Path(__file__).parent / "fixtures"
UA = MapConfig().user_agent
HOST = "https://example.test"


def _robots(name: str) -> Robots:
    return Robots.parse((FIXTURES / f"robots_{name}.txt").read_text(), UA)


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Site:
    """MockTransport handler: serves robots.txt and routes everything else."""

    def __init__(
        self,
        time: FakeTime,
        robots: str | int = "",
        target: Callable[[httpx.Request], httpx.Response] | None = None,
    ) -> None:
        self.time = time
        self.robots = robots
        self.target = target or (lambda r: httpx.Response(200, text="ok"))
        self.sent: list[tuple[str, str, float]] = []
        self.timeouts: list[dict[str, float | None]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            if isinstance(self.robots, int):
                return httpx.Response(self.robots, headers={"Retry-After": "2"})
            return httpx.Response(200, text=self.robots)
        self.sent.append((request.method, str(request.url), self.time.now))
        self.timeouts.append(request.extensions["timeout"])
        return self.target(request)

    def fetcher(self, config: MapConfig | None = None) -> Fetcher:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return Fetcher(
            config or MapConfig(),
            client,
            clock=self.time.clock,
            sleep=self.time.sleep,
        )


def _sequence(*responses: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    queue = list(responses)
    return lambda r: queue.pop(0) if len(queue) > 1 else queue[0]


def test_real_robots_files_are_obeyed() -> None:
    aws, gcp, learn = _robots("aws"), _robots("gcp"), _robots("learn")
    assert aws.crawl_delay == 5.0
    assert not aws.allowed("/AmazonRDS/2012-04-23/APIReference/x.html")
    assert aws.allowed("/lambda/latest/dg/welcome.html")
    assert not gcp.allowed("/java/docs/reference/x")
    assert gcp.allowed("/java/docs/reference/google-cloud-x/latest/Foo")
    assert not gcp.allowed("/run/docs?authuser=1")
    assert not learn.allowed("/en-us/answers/search?q=x")
    assert learn.allowed("/en-us/azure/aks/overview")
    assert "https://docs.aws.amazon.com/sitemap_index.xml" in aws.sitemaps
    assert "https://docs.cloud.google.com/sitemap.xml" in gcp.sitemaps
    assert len(learn.sitemaps) == 2


def test_robots_group_selection_and_dollar_anchor() -> None:
    text = (
        "# c\nUser-agent: sitemapper\nDisallow: /a\n\n"
        "User-agent: *\nDisallow: /b\nAllow: /b/ok$\nDisallow:\n"
    )
    robots = Robots.parse(text, UA)
    assert not robots.allowed("/a/x")
    assert robots.allowed("/b/x")
    star = Robots.parse(text, "other/1")
    assert not star.allowed("/b/x") and star.allowed("/b/ok") and star.allowed("/a")
    assert not star.allowed("/b/ok/more") and star.crawl_delay is None


async def test_requests_counter_excludes_robots() -> None:
    time = FakeTime()
    site = Site(time)
    fetcher = site.fetcher()
    await fetcher.get(f"{HOST}/a")
    site.target = _sequence(httpx.Response(503), httpx.Response(200, text="ok"))
    await fetcher.get(f"{HOST}/b")
    assert fetcher.requests == 3


async def test_concurrent_requests_respect_interval() -> None:
    import asyncio

    time = FakeTime()
    site = Site(time)
    fetcher = site.fetcher()
    await asyncio.gather(*(fetcher.get(f"{HOST}/p{i}") for i in range(4)))
    times = sorted(t for _, _, t in site.sent)
    assert all(b - a >= 0.5 for a, b in zip(times, times[1:], strict=False))


async def test_robots_fetch_reserves_no_slot() -> None:
    time = FakeTime()
    site = Site(time, robots="User-agent: *\nCrawl-delay: 5\n")
    fetcher = site.fetcher()
    await fetcher.get(f"{HOST}/a")
    assert site.sent[0][2] == 0
    await fetcher.get(f"{HOST}/b")
    assert site.sent[1][2] == 5.0


async def test_robots_4xx_allows_all_and_429_disallows_for_run() -> None:
    time = FakeTime()
    site = Site(time, robots=403)
    result = await site.fetcher().get(f"{HOST}/a")
    assert result is not None and result.status == 200

    time = FakeTime()
    site = Site(time, robots=429)
    fetcher = site.fetcher()
    assert await fetcher.get(f"{HOST}/a") is None
    assert time.sleeps == [2.0]
    assert site.sent == []
    assert await fetcher.get(f"{HOST}/b") is None
    assert time.sleeps == [2.0]


async def test_429_delays_all_workers() -> None:
    time = FakeTime()
    site = Site(
        time,
        target=_sequence(
            httpx.Response(429, headers={"Retry-After": "2"}),
            httpx.Response(200, text="ok"),
        ),
    )
    fetcher = site.fetcher()
    await fetcher.get(f"{HOST}/a")
    await fetcher.get(f"{HOST}/b")
    assert 2.0 in time.sleeps
    assert site.sent[1][2] - site.sent[0][2] >= 2.0
    assert site.sent[2][2] - site.sent[1][2] >= 0.5


def test_retry_after_http_date_is_capped_at_60() -> None:
    far = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
    assert parse_retry_after(far) == 60.0
    assert parse_retry_after("2") == 2.0
    assert parse_retry_after("999") == 60.0
    assert parse_retry_after(format_datetime(datetime(2000, 1, 1, tzinfo=UTC), usegmt=True)) == 0.0
    assert parse_retry_after("junk") is None and parse_retry_after(None) is None


async def test_http_date_retry_after_sleeps_60() -> None:
    far = format_datetime(datetime.now(UTC) + timedelta(hours=1), usegmt=True)
    time = FakeTime()
    site = Site(
        time,
        target=_sequence(httpx.Response(503, headers={"Retry-After": far}), httpx.Response(200)),
    )
    await site.fetcher().get(f"{HOST}/a")
    assert 60.0 in time.sleeps


async def test_retries_stop_at_max_retries() -> None:
    time = FakeTime()
    site = Site(time, target=lambda r: httpx.Response(503))
    assert await site.fetcher().get(f"{HOST}/a") is None
    assert len(site.sent) == 3


async def test_sitemap_kind_uses_long_timeout() -> None:
    for kind, read, calls in (("sitemap", 120, 2), ("page", 15, 3), ("toc", 15, 3)):
        time = FakeTime()
        site = Site(time, target=lambda r: httpx.Response(503))
        fetcher = site.fetcher()
        assert await fetcher.get(f"{HOST}/a", kind=kind) is None  # type: ignore[arg-type]
        assert len(site.sent) == calls
        assert site.timeouts[0]["read"] == read
        assert site.timeouts[0]["connect"] == 10


async def test_non_http_exception_is_not_retried() -> None:
    time = FakeTime()

    def boom(request: httpx.Request) -> httpx.Response:
        raise ValueError("boom")

    site = Site(time, target=boom)
    with pytest.raises(ValueError, match="boom"):
        await site.fetcher().get(f"{HOST}/a")
    assert len(site.sent) == 1


async def test_http_errors_are_retried() -> None:
    time = FakeTime()
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("down")
        return httpx.Response(200, text="ok")

    result = await Site(time, target=flaky).fetcher().get(f"{HOST}/a")
    assert result is not None and result.body == b"ok" and calls == 2


async def test_redirect_hops_are_robots_checked() -> None:
    time = FakeTime()
    site = Site(
        time,
        robots="User-agent: *\nDisallow: /private/\n",
        target=lambda r: httpx.Response(301, headers={"Location": "/private/x"}),
    )
    assert await site.fetcher().get(f"{HOST}/a") is None
    assert [u for _, u, _ in site.sent] == [f"{HOST}/a"]


async def test_redirects_are_followed_and_loops_stop() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(301, headers={"Location": "/b"})
        return httpx.Response(200, text="b", headers={"Content-Type": "text/html"})

    result = await Site(FakeTime(), target=route).fetcher().get(f"{HOST}/a")
    assert result is not None
    assert result.final_url == f"{HOST}/b" and result.url == f"{HOST}/a"
    assert result.content_type == "text/html"

    loop = Site(FakeTime(), target=lambda r: httpx.Response(302, headers={"Location": "/a"}))
    assert await loop.fetcher().get(f"{HOST}/a") is None
    assert len(loop.sent) == 6


async def test_head_is_robots_checked_and_follows_redirects() -> None:
    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(301, headers={"Location": "/b"})
        return httpx.Response(200)

    site = Site(FakeTime(), robots="User-agent: *\nDisallow: /no\n", target=route)
    fetcher = site.fetcher()
    result = await fetcher.head(f"{HOST}/a")
    assert result is not None and result.status == 200 and result.final_url == f"{HOST}/b"
    assert {m for m, _, _ in site.sent} == {"HEAD"}
    n = len(site.sent)
    assert await fetcher.head(f"{HOST}/no") is None
    assert len(site.sent) == n


async def test_conditional_get_returns_not_modified_on_304() -> None:
    seen: dict[str, str] = {}

    def route(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(304)

    result = (
        await Site(FakeTime(), target=route)
        .fetcher()
        .get(f"{HOST}/a", etag='"v1"', last_modified="Mon, 01 Jan 2024 00:00:00 GMT")
    )
    assert result is not None and result.not_modified and result.body == b""
    assert seen["if-none-match"] == '"v1"'
    assert seen["if-modified-since"] == "Mon, 01 Jan 2024 00:00:00 GMT"


async def test_stream_sitemap_streams_and_caps_size() -> None:
    body = b"x" * 100
    site = Site(FakeTime(), target=lambda r: httpx.Response(200, content=body))
    fetcher = site.fetcher()
    chunks = [c async for c in fetcher.stream_sitemap(f"{HOST}/s.xml")]
    assert b"".join(chunks) == body
    assert site.timeouts[0]["read"] == 120

    small = site.fetcher(MapConfig(max_sitemap_bytes=10))
    with pytest.raises(SitemapTooLarge):
        [c async for c in small.stream_sitemap(f"{HOST}/s.xml")]

    missing = Site(FakeTime(), target=lambda r: httpx.Response(404)).fetcher()
    assert [c async for c in missing.stream_sitemap(f"{HOST}/s.xml")] == []


class _BreaksAfterOneChunk(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"<urlset>"
        raise httpx.ReadError("connection reset")


async def test_stream_sitemap_does_not_retry_after_first_chunk() -> None:
    site = Site(
        FakeTime(),
        target=lambda r: httpx.Response(200, stream=_BreaksAfterOneChunk()),
    )
    received: list[bytes] = []
    with pytest.raises(httpx.ReadError):
        async for chunk in site.fetcher().stream_sitemap(f"{HOST}/s.xml"):
            received.append(chunk)
    assert received == [b"<urlset>"]
    assert len(site.sent) == 1


async def test_stream_sitemap_retries_transport_error_before_first_chunk() -> None:
    calls = 0

    def target(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, content=b"ok")

    site = Site(FakeTime(), target=target)
    chunks = [c async for c in site.fetcher().stream_sitemap(f"{HOST}/s.xml")]
    assert b"".join(chunks) == b"ok" and calls == 2


async def test_robots_cache_is_used_and_filled() -> None:
    class Cache:
        def __init__(self) -> None:
            self.rows: dict[str, tuple[str, datetime]] = {}

        def robots_get(self, host: str) -> tuple[str, datetime] | None:
            return self.rows.get(host)

        def robots_put(self, host: str, text: str, fetched_at: datetime) -> None:
            self.rows[host] = (text, fetched_at)

    cache = Cache()
    time = FakeTime()
    site = Site(time, robots="User-agent: *\nDisallow: /x\n")
    client = httpx.AsyncClient(transport=httpx.MockTransport(site))
    first = Fetcher(MapConfig(), client, clock=time.clock, sleep=time.sleep, robots_cache=cache)
    assert await first.get(f"{HOST}/x") is None
    assert "example.test" in cache.rows

    def no_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError("robots.txt should come from the cache")

    second_client = httpx.AsyncClient(transport=httpx.MockTransport(no_network))
    second = Fetcher(
        MapConfig(), second_client, clock=time.clock, sleep=time.sleep, robots_cache=cache
    )
    assert (await second.robots("example.test")).allowed("/x") is False

    cache.rows["example.test"] = ("", datetime.now(UTC) - timedelta(hours=25))
    stale = Fetcher(MapConfig(), client, clock=time.clock, sleep=time.sleep, robots_cache=cache)
    assert (await stale.robots("example.test")).allowed("/x") is False
