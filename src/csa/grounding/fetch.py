"""Page fetching: official pages (host-restricted), community pages, and link checking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from csa.hooks.policy import host_allowed
from csa.schemas.base import Frozen

MAX_REDIRECTS = 5
REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template"})
UNREACHABLE_BUT_PRESENT = frozenset({401, 403})
LINK_CHECK_CONCURRENCY = 8
PASSAGE_CHARS = 600
RRF_K = 60  # reciprocal rank fusion constant, the usual default
EMBED_CACHE_ENTRIES = 2048
_WORD = re.compile(r"[a-z0-9]{2,}")
_SUFFIXES = (("ies", "y"), ("ing", ""), ("ed", ""), ("s", ""))

Embed = Callable[[list[str]], Awaitable[list[list[float]]]]
log = logging.getLogger(__name__)


class DisallowedSourceError(Exception):
    """A URL, or a redirect hop, is not on the allowed host list."""


class FetchedPage(Frozen):
    url: str
    text: str
    sha256: str
    retrieved_at: datetime
    author: str | None = None
    published_at: date | None = None


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIPPED_TAGS:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIPPED_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    """Visible text of an HTML document; non-HTML input comes back unchanged."""
    if "<" not in html:
        return html
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser.parts)


_META = re.compile(r"<meta\s+[^>]*>", re.IGNORECASE)
_ATTR = re.compile(r'([\w:-]+)\s*=\s*"([^"]*)"|([\w:-]+)\s*=\s*\'([^\']*)\'')
_AUTHOR_NAMES = frozenset({"author", "article:author", "dc.creator", "twitter:creator"})
_DATE_NAMES = frozenset(
    {"article:published_time", "datepublished", "date", "dc.date", "publish-date", "pubdate"}
)
_LD_AUTHOR = re.compile(r'"author"\s*:\s*(?:\{[^{}]*?"name"\s*:\s*)?"([^"]+)"')
_LD_DATE = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')


def _parse_date(value: str) -> date | None:
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


def extract_provenance(html: str) -> tuple[str | None, date | None]:
    """Author and publish date from meta tags or JSON-LD, where the page states them."""
    author: str | None = None
    published: date | None = None
    for tag in _META.findall(html):
        attrs = {(m[0] or m[2]).lower(): m[1] or m[3] for m in _ATTR.findall(tag)}
        name = (attrs.get("name") or attrs.get("property") or attrs.get("itemprop") or "").lower()
        content = attrs.get("content", "").strip()
        if not content:
            continue
        if name in _AUTHOR_NAMES and author is None:
            author = content
        elif name in _DATE_NAMES and published is None:
            published = _parse_date(content)
    if author is None and (m := _LD_AUTHOR.search(html)):
        author = m.group(1)
    if published is None and (m := _LD_DATE.search(html)):
        published = _parse_date(m.group(1))
    return author, published


async def _get(
    url: str, client: httpx.AsyncClient, allowed: frozenset[str] | None
) -> httpx.Response:
    """GET following redirects by hand so every hop can be checked against `allowed`."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        if urlsplit(current).scheme != "https" or (
            allowed is not None and not host_allowed(current, allowed)
        ):
            raise DisallowedSourceError(f"{current!r} is not an allowed https source")
        response = await client.get(current, follow_redirects=False)
        location = response.headers.get("location")
        if response.status_code in REDIRECT_CODES and location:
            current = urljoin(current, location)
            continue
        response.raise_for_status()
        return response
    raise DisallowedSourceError(f"too many redirects fetching {url!r}")


async def _fetch(
    url: str, client: httpx.AsyncClient, allowed: frozenset[str] | None, *, provenance: bool
) -> FetchedPage:
    response = await _get(url, client, allowed)
    body = response.text
    author, published = extract_provenance(body) if provenance else (None, None)
    return FetchedPage(
        url=str(response.url),
        text=html_to_text(body),
        sha256=hashlib.sha256(body.encode()).hexdigest(),
        retrieved_at=datetime.now(UTC),
        author=author,
        published_at=published,
    )


async def fetch_official_page(
    url: str, *, client: httpx.AsyncClient, allowed: frozenset[str]
) -> FetchedPage:
    """Fetch an https page whose host, and every redirect hop's host, is in `allowed`.
    Raises `DisallowedSourceError` otherwise and `httpx.HTTPStatusError` on an error status."""
    return await _fetch(url, client, allowed, provenance=False)


async def fetch_community_page(url: str, *, client: httpx.AsyncClient) -> FetchedPage:
    """Fetch any https page and read its author and publish date where it states them."""
    return await _fetch(url, client, None, provenance=True)


async def check_links(urls: Iterable[str], client: httpx.AsyncClient) -> dict[str, str]:
    """Resolve each URL. Maps url -> "ok" or the failure ("404", "ConnectError", ...). A 401 or
    403 counts as present: an authenticated API root answers that way without credentials."""
    gate = asyncio.Semaphore(LINK_CHECK_CONCURRENCY)

    async def one(url: str) -> tuple[str, str]:
        async with gate:
            try:
                status = (await client.get(url, follow_redirects=True)).status_code
            except httpx.HTTPError as e:
                return url, type(e).__name__
        return url, "ok" if status < 400 or status in UNREACHABLE_BUT_PRESENT else str(status)

    return dict(await asyncio.gather(*(one(u) for u in urls)))


def _blocks(text: str, size: int) -> list[tuple[int, str]]:
    """Consecutive lines grouped into blocks of about `size` chars, with their offsets."""
    blocks: list[tuple[int, str]] = []
    start = pos = 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        if pos - start >= size:
            blocks.append((start, text[start:pos].rstrip()))
            start = pos
    if pos > start:
        blocks.append((start, text[start:pos].rstrip()))
    return blocks


def _stem(word: str) -> str:
    """`word` without a plural or verb ending, so "limits" matches "limit"."""
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + replacement
    return word


def _terms(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower())}


def _lexical_order(query: str, blocks: Sequence[str]) -> list[int]:
    """Indexes of the blocks sharing a query term, best IDF-weighted overlap first."""
    terms = _terms(query)
    words = [_terms(b) for b in blocks]
    idf = {t: math.log(1 + len(blocks) / (1 + sum(t in w for w in words))) for t in terms}
    scores = [sum(idf[t] for t in terms & w) for w in words]
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


async def _semantic_order(query: str, blocks: Sequence[str], embed: Embed | None) -> list[int]:
    """Indexes of the blocks by embedding similarity to the query; [] without an embedder or
    when embedding fails, so ranking falls back to words alone."""
    if embed is None or not blocks:
        return []
    try:
        q, *vectors = await embed([query, *blocks])
    except Exception:
        log.warning("passage embedding failed; ranking by words only", exc_info=True)
        return []
    sims = [_cosine(q, v) for v in vectors]
    return sorted((i for i, s in enumerate(sims) if s > 0), key=lambda i: -sims[i])


def _fuse(*orders: list[int]) -> list[int]:
    """Reciprocal rank fusion of several rankings."""
    score: dict[int, float] = {}
    for order in orders:
        for rank, i in enumerate(order):
            score[i] = score.get(i, 0.0) + 1 / (RRF_K + rank + 1)
    return sorted(score, key=lambda i: -score[i])


async def select_passages(
    text: str, query: str, max_chars: int, embed: Embed | None = None
) -> list[dict[str, int | str]]:
    """The blocks of `text` that best match `query`, in page order, within `max_chars`. Blocks
    are ranked by words and, with `embed`, also by meaning, fused by reciprocal rank; [] when
    nothing matches."""
    size = min(PASSAGE_CHARS, max_chars)
    blocks = _blocks(text, size)
    texts = [b for _, b in blocks]
    order = _fuse(_lexical_order(query, texts), await _semantic_order(query, texts, embed))
    chosen: list[tuple[int, str]] = []
    used = 0
    for i in order:
        room = max_chars - used
        if room < size // 2:
            break
        offset, block = blocks[i]
        chosen.append((offset, block[:room]))
        used += len(chosen[-1][1])
    return [{"offset": offset, "text": block} for offset, block in sorted(chosen)]


def cached_embedder(
    embed: Embed, *, timeout_s: float, max_entries: int = EMBED_CACHE_ENTRIES
) -> Embed:
    """`embed` with a per-text cache, so a page asked a second question embeds only the query."""
    cache: dict[str, list[float]] = {}

    async def cached(texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in cache))
        fresh: dict[str, list[float]] = {}
        if missing:
            async with asyncio.timeout(timeout_s):
                fresh = dict(zip(missing, await embed(missing), strict=True))
        result = [fresh[t] if t in fresh else cache[t] for t in texts]
        if len(cache) + len(fresh) > max_entries:
            cache.clear()  # shortcut: drop all rather than LRU; fine at a few pages per agent
        cache.update(fresh)
        return result

    return cached


NO_MATCH_HINT = (
    "No passage matched the query; the page text from `offset` follows. Read on with "
    "`next_offset`, or try one query with different words; fetching the same query again "
    "returns the same result."
)


def page_json(
    page: FetchedPage,
    max_chars: int,
    *,
    offset: int = 0,
    query: str | None = None,
    passages: list[dict[str, int | str]] | None = None,
) -> str:
    """The tool-facing form of a page: metadata plus the `passages` found for `query` when there
    are any, else up to `max_chars` of text from `offset` with the offset to read on from. The
    hash always covers the full page."""
    data = page.model_dump(mode="json", exclude={"text"})
    data["total_chars"] = total = len(page.text)
    if query is not None:
        if passages:
            return json.dumps({**data, "query": query, "passages": passages})
        data["query_matched"] = False
        data["hint"] = NO_MATCH_HINT
    start = min(max(offset, 0), total)
    end = start + max_chars
    data["offset"] = start
    data["text"] = page.text[start:end]
    data["truncated"] = end < total
    data["next_offset"] = end if end < total else None
    return json.dumps(data)
