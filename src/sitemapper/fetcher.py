from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal, Protocol
from urllib.parse import urljoin, urlsplit

import httpx

from sitemapper.models import MapConfig
from sitemapper.robots import Robots

log = logging.getLogger(__name__)

Kind = Literal["page", "toc", "sitemap"]
MAX_HOPS = 5
MAX_RETRY_AFTER_S = 60.0
MAX_BACKOFF_S = 30.0
CONNECT_TIMEOUT_S = 10.0
REDIRECTS = frozenset({301, 302, 303, 307, 308})


class RobotsCache(Protocol):
    def robots_get(self, host: str) -> tuple[str, datetime] | None: ...
    def robots_put(self, host: str, text: str, fetched_at: datetime) -> None: ...


class SitemapTooLarge(RuntimeError):
    """A sitemap body passed `MapConfig.max_sitemap_bytes`."""


@dataclass(frozen=True)
class Fetched:
    url: str
    final_url: str
    status: int
    content_type: str | None
    body: bytes
    etag: str | None
    last_modified: str | None
    not_modified: bool


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a `Retry-After` header (delta or HTTP-date), clamped to 0..60."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_S)


def _backoff(attempt: int) -> float:
    return min(2.0**attempt + random.random(), MAX_BACKOFF_S)


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


class Fetcher:
    """Polite async HTTP: robots.txt, per-host spacing, bounded retries, manual redirects."""

    def __init__(
        self,
        config: MapConfig,
        client: httpx.AsyncClient,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        robots_cache: RobotsCache | None = None,
    ) -> None:
        self.config = config
        self.requests = 0
        self._client = client
        self._clock = clock
        self._sleep = sleep
        self._cache = robots_cache
        self._robots: dict[str, Robots] = {}
        self._robots_locks: dict[str, asyncio.Lock] = {}
        self._next_slot: dict[str, float] = {}
        self._slot_locks: dict[str, asyncio.Lock] = {}
        self._semaphore = asyncio.Semaphore(config.concurrency)

    def crawl_delay(self, host: str) -> float | None:
        robots = self._robots.get(host)
        return robots.crawl_delay if robots else None

    async def robots(self, host: str, scheme: str = "https") -> Robots:
        if host in self._robots:
            return self._robots[host]
        lock = self._robots_locks.setdefault(host, asyncio.Lock())
        async with lock:
            if host not in self._robots:
                self._robots[host] = await self._load_robots(host, scheme)
        return self._robots[host]

    async def get(
        self,
        url: str,
        *,
        kind: Kind = "page",
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> Fetched | None:
        headers = {"User-Agent": self.config.user_agent}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        return await self._fetch("GET", url, kind, headers)

    async def head(self, url: str) -> Fetched | None:
        return await self._fetch("HEAD", url, "page", {"User-Agent": self.config.user_agent})

    async def stream_sitemap(self, url: str) -> AsyncIterator[bytes]:
        """Yield the body of a sitemap; nothing for a denied or non-2xx response.

        Retries apply only before the first chunk; a transport error mid-body propagates.
        """
        retries, timeout = self._limits("sitemap")
        current = url
        started = False
        for _ in range(MAX_HOPS + 1):
            if not await self._permitted(current):
                return
            for attempt in range(retries + 1):
                await self._reserve(urlsplit(current).netloc)
                self.requests += 1
                try:
                    async with (
                        self._semaphore,
                        self._client.stream(
                            "GET",
                            current,
                            headers={"User-Agent": self.config.user_agent},
                            timeout=timeout,
                            follow_redirects=False,
                        ) as response,
                    ):
                        status = response.status_code
                        if status in REDIRECTS and response.headers.get("location"):
                            current = urljoin(current, response.headers["location"])
                            break
                        if _retryable(status):
                            await self._after_failure(current, attempt, retries, response)
                            continue
                        if status >= 400:
                            return
                        total = 0
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if total > self.config.max_sitemap_bytes:
                                raise SitemapTooLarge(current)
                            started = True
                            yield chunk
                        return
                except httpx.HTTPError:
                    # Replaying from byte 0 would corrupt the consumer's parse.
                    if started:
                        raise
                    await self._after_failure(current, attempt, retries, None)
            else:
                return

    async def _fetch(
        self, method: str, url: str, kind: Kind, headers: dict[str, str]
    ) -> Fetched | None:
        retries, timeout = self._limits(kind)
        current = url
        for _ in range(MAX_HOPS + 1):
            if not await self._permitted(current):
                return None
            response = await self._send_with_retries(method, current, headers, retries, timeout)
            if response is None:
                return None
            location = response.headers.get("location")
            if response.status_code in REDIRECTS and location:
                current = urljoin(current, location)
                continue
            return Fetched(
                url=url,
                final_url=current,
                status=response.status_code,
                content_type=response.headers.get("content-type"),
                body=response.content,
                etag=response.headers.get("etag"),
                last_modified=response.headers.get("last-modified"),
                not_modified=response.status_code == 304,
            )
        return None

    async def _send_with_retries(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        retries: int,
        timeout: httpx.Timeout,
    ) -> httpx.Response | None:
        host = urlsplit(url).netloc
        for attempt in range(retries + 1):
            await self._reserve(host)
            self.requests += 1
            try:
                async with self._semaphore:
                    response = await self._client.request(
                        method, url, headers=headers, timeout=timeout, follow_redirects=False
                    )
            except httpx.HTTPError:
                await self._after_failure(url, attempt, retries, None)
                continue
            if _retryable(response.status_code):
                await self._after_failure(url, attempt, retries, response)
                continue
            return response
        return None

    def _limits(self, kind: Kind) -> tuple[int, httpx.Timeout]:
        cfg = self.config
        if kind == "sitemap":
            return cfg.sitemap_retries, httpx.Timeout(
                cfg.sitemap_timeout_s, connect=CONNECT_TIMEOUT_S
            )
        return cfg.page_retries, httpx.Timeout(cfg.page_timeout_s, connect=CONNECT_TIMEOUT_S)

    async def _permitted(self, url: str) -> bool:
        parts = urlsplit(url)
        robots = await self.robots(parts.netloc, parts.scheme or "https")
        return robots.allowed(parts.path + (f"?{parts.query}" if parts.query else ""))

    async def _reserve(self, host: str) -> None:
        """Take the host's next send slot; sleeping happens outside the semaphore."""
        lock = self._slot_locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = self._clock()
            start = max(now, self._next_slot.get(host, now))
            self._next_slot[host] = start + self._interval(host)
        if start > now:
            await self._sleep(start - now)

    def _interval(self, host: str) -> float:
        return max(1.0 / self.config.rate_per_host, self.crawl_delay(host) or 0.0)

    async def _after_failure(
        self, url: str, attempt: int, retries: int, response: httpx.Response | None
    ) -> None:
        """Push the whole host back before the next attempt, honouring Retry-After."""
        retry_after = parse_retry_after(response.headers.get("retry-after")) if response else None
        if retry_after is None and attempt >= retries:
            return
        delay = retry_after if retry_after is not None else _backoff(attempt)
        host = urlsplit(url).netloc
        self._next_slot[host] = max(self._next_slot.get(host, 0.0), self._clock() + delay)

    async def _load_robots(self, host: str, scheme: str) -> Robots:
        ua = self.config.user_agent
        if self._cache is not None:
            cached = self._cache.robots_get(host)
            age_limit = self.config.robots_ttl_hours * 3600
            if cached and (datetime.now(UTC) - cached[1]).total_seconds() < age_limit:
                return Robots.parse(cached[0], ua)
        url = f"{scheme}://{host}/robots.txt"
        headers = {"User-Agent": ua}
        timeout = httpx.Timeout(self.config.page_timeout_s, connect=CONNECT_TIMEOUT_S)
        for attempt in range(2):
            try:
                response = await self._client.get(
                    url, headers=headers, timeout=timeout, follow_redirects=True
                )
            except httpx.HTTPError:
                response = None
            if response is not None and not _retryable(response.status_code):
                text = response.text if response.is_success else ""
                if self._cache is not None:
                    self._cache.robots_put(host, text, datetime.now(UTC))
                return Robots.parse(text, ua)
            if attempt == 0:
                retry_after = (
                    parse_retry_after(response.headers.get("retry-after")) if response else None
                )
                await self._sleep(retry_after if retry_after is not None else _backoff(0))
        log.warning("robots.txt for %s is unavailable; skipping the host for this run", host)
        return Robots.parse("User-agent: *\nDisallow: /\n", ua)
