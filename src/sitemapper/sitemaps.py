from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

import httpx

from sitemapper.fetcher import Fetcher, SitemapTooLarge
from sitemapper.models import Scope, SitemapEntry
from sitemapper.urls import locale_of, parse_lastmod

log = logging.getLogger(__name__)

SitemapKind = Literal["index", "urlset", "bad"]
GZIP_MAGIC = b"\x1f\x8b"
GZIP_WBITS = 16 + zlib.MAX_WBITS
MAX_INDEX_DEPTH = 3
_ROOT_KINDS: dict[str, SitemapKind] = {"sitemapindex": "index", "urlset": "urlset"}
_ITEM_TAGS = frozenset({"url", "sitemap"})
_OPAQUE_RE = re.compile(
    r"^(?P<product>.+)_(?P<locale>[a-z]{2}[-_][a-z]{2})_\d+\.xml$", re.IGNORECASE
)
_NUMBERED_RE = re.compile(r"^sitemap_\d+_of_\d+\.xml$", re.IGNORECASE)


if TYPE_CHECKING:
    _Parser = ET.XMLPullParser[Any]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class _Collector:
    """Turns pull-parser events into entries, dropping each element once read."""

    def __init__(self) -> None:
        self.kind: SitemapKind | None = None
        self.entries: list[SitemapEntry] = []
        self._root: ET.Element | None = None

    def consume(self, parser: _Parser) -> None:
        events = cast("Iterator[tuple[str, ET.Element]]", parser.read_events())
        for event, elem in events:
            if event == "start":
                if self._root is None:
                    self._root = elem
                    self.kind = _ROOT_KINDS.get(_local(elem.tag), "bad")
                continue
            if _local(elem.tag) in _ITEM_TAGS:
                self._add(elem)
                if self._root is not None:
                    self._root.clear()

    def _add(self, elem: ET.Element) -> None:
        loc = (elem.findtext("{*}loc") or "").strip()
        if not loc:
            return
        raw = (elem.findtext("{*}lastmod") or "").strip() or None
        self.entries.append(SitemapEntry(loc=loc, lastmod=parse_lastmod(raw), lastmod_raw=raw))


async def read_sitemap(url: str, fetcher: Fetcher) -> tuple[SitemapKind, list[SitemapEntry]]:
    """Stream a sitemap or sitemap index; anything unreadable is `("bad", [])`."""
    parser: _Parser = ET.XMLPullParser(events=("start", "end"))
    collector = _Collector()
    gunzip: zlib._Decompress | None = None
    sniffed = False
    pending = b""
    try:
        async for chunk in fetcher.stream_sitemap(url):
            if not sniffed:
                pending += chunk
                if len(pending) < len(GZIP_MAGIC):
                    continue
                sniffed = True
                if pending.startswith(GZIP_MAGIC):
                    gunzip = zlib.decompressobj(GZIP_WBITS)
                chunk, pending = pending, b""
            parser.feed(gunzip.decompress(chunk) if gunzip else chunk)
            collector.consume(parser)
            if collector.kind == "bad":
                return "bad", []
        if pending:
            parser.feed(pending)
        parser.close()
        collector.consume(parser)
    except (ET.ParseError, zlib.error, httpx.HTTPError, SitemapTooLarge) as exc:
        log.warning("unreadable sitemap %s: %s", url, exc)
        return "bad", []
    if collector.kind is None or collector.kind == "bad":
        return "bad", []
    return collector.kind, collector.entries


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme or 'https'}://{parts.netloc}"


async def index_url(scope: Scope, fetcher: Fetcher) -> str | None:
    """The robots `Sitemap:` line, else `/sitemap.xml`, else `/sitemap_index.xml`."""
    origin = _origin(scope.root)
    robots = await fetcher.robots(urlsplit(origin).netloc, urlsplit(origin).scheme)
    if robots.sitemaps:
        return robots.sitemaps[0]
    for path in ("/sitemap.xml", "/sitemap_index.xml"):
        probe = await fetcher.head(origin + path)
        if probe is not None and 200 <= probe.status < 300:
            return origin + path
    return None


def _same_locale(a: str, b: str) -> bool:
    return a.lower().replace("_", "-") == b.lower().replace("_", "-")


def _root_segments(scope: Scope) -> list[str]:
    return [s for s in urlsplit(scope.root).path.split("/") if s]


def _opaque_may_contain(match: re.Match[str], scope: Scope) -> bool:
    if scope.locale and not _same_locale(match["locale"], scope.locale):
        return False
    segments = _root_segments(scope)
    if segments and locale_of(scope.root):
        segments = segments[1:]
    return not segments or match["product"].lower() == segments[0].lower()


def _prefix_related(child_path: str, root_path: str) -> bool:
    directory = child_path.rsplit("/", 1)[0] + "/"
    root = root_path if root_path.endswith("/") else root_path + "/"
    return directory.startswith(root) or root.startswith(directory)


def child_may_contain(child_url: str, scope: Scope) -> bool:
    """Whether a child sitemap can hold URLs of `scope`, judged from its URL alone."""
    path = urlsplit(child_url).path
    found = locale_of(child_url)
    if scope.locale and found and not _same_locale(found, scope.locale):
        return False
    if any(part in path for part in scope.exclude):
        return False
    name = path.rsplit("/", 1)[-1]
    if opaque := _OPAQUE_RE.match(name):
        return _opaque_may_contain(opaque, scope)
    if _NUMBERED_RE.match(name):
        return True
    return _prefix_related(path, urlsplit(scope.root).path)


def _looks_like_index(url: str) -> bool:
    return "index" in urlsplit(url).path.rsplit("/", 1)[-1].lower()


async def _expand(
    url: str, scope: Scope, fetcher: Fetcher, depth: int
) -> list[tuple[str, str | None]]:
    kind, entries = await read_sitemap(url, fetcher)
    if kind == "urlset":
        return [(url, None)]
    children: list[tuple[str, str | None]] = []
    for entry in entries:
        if not child_may_contain(entry.loc, scope):
            continue
        if depth < MAX_INDEX_DEPTH and _looks_like_index(entry.loc):
            children.extend(await _expand(entry.loc, scope, fetcher, depth + 1))
        else:
            children.append((entry.loc, entry.lastmod_raw))
    return children


async def list_index(
    scope: Scope, fetcher: Fetcher
) -> tuple[str | None, list[tuple[str, str | None]]]:
    """The index URL and its in-scope `(child_url, lastmod_raw)`; a bare urlset is its own child."""
    url = await index_url(scope, fetcher)
    return url, (await _expand(url, scope, fetcher, 0) if url else [])


async def list_children(scope: Scope, fetcher: Fetcher) -> list[tuple[str, str | None]]:
    """In-scope `(child_url, lastmod_raw)` of the index."""
    return (await list_index(scope, fetcher))[1]
