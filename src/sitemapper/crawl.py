from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from sitemapper.fetcher import Fetched, Fetcher
from sitemapper.models import Guide, MapConfig, Node, Renderer, Scope
from sitemapper.parse import parse_html
from sitemapper.render import needs_render
from sitemapper.store import MapStore
from sitemapper.urls import canonical_key, in_scope, site_of

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CrawlStats:
    fetched: int
    skipped: int
    failed: int
    capped: bool


def _ensure_scope_guide(scope: Scope, store: MapStore) -> None:
    if store.guide_by_root(scope.root) is None:
        host = site_of(scope.root)
        path = urlsplit(scope.root).path
        store.upsert_guides([Guide(site=host, root=scope.root, name=host + path, tokens=host)])


def _unique_in_scope(links: Sequence[str], scope: Scope) -> list[str]:
    unique = {canonical_key(link): link for link in reversed(links) if in_scope(link, scope)}
    return list(reversed(unique.values()))


async def crawl(
    seeds: Sequence[str],
    scope: Scope,
    config: MapConfig,
    fetcher: Fetcher,
    store: MapStore,
    *,
    strategy: Literal["bfs", "dfs"] = "bfs",
    renderer: Renderer | None = None,
) -> CrawlStats:
    """Walk in-scope links from `seeds`, storing each distinct page under the scope's guide.

    Sequential on purpose: the per-host rate limit, not parallelism, bounds throughput.
    """
    _ensure_scope_guide(scope, store)
    frontier: deque[tuple[str, int]] = deque()
    seen: set[str] = set()
    fetched = skipped = failed = 0
    capped = False

    def enqueue(links: Sequence[str], depth: int) -> None:
        nonlocal capped
        fresh = [link for link in links if canonical_key(link) not in seen]
        if fresh and depth > config.max_depth:
            log.info("crawl depth %d reached; %d links not followed", config.max_depth, len(fresh))
            capped = True
        elif strategy == "bfs":
            frontier.extend((link, depth) for link in fresh)
        else:
            frontier.extend((link, depth) for link in reversed(fresh))

    enqueue(seeds, 0)
    while frontier:
        url, depth = frontier.popleft() if strategy == "bfs" else frontier.pop()
        request_key = canonical_key(url)
        if request_key in seen:
            continue
        if not in_scope(url, scope):
            skipped += 1
            continue
        if fetched >= config.max_pages:
            log.info("crawl stopped at max_pages=%d", config.max_pages)
            capped = True
            break
        seen.add(request_key)
        known = store.find(request_key)
        node_key = known[1].key if known else request_key
        etag, last_modified = store.node_validators(node_key)
        result = await fetcher.get(url, etag=etag, last_modified=last_modified)
        if result is None or (result.status >= 400):
            failed += 1
            continue
        if result.not_modified:
            seen.add(node_key)
            fetched += 1
            enqueue(store.links_of(node_key), depth + 1)
            continue
        links = await _store_page(result, url, request_key, fetched, scope, store, seen, renderer)
        if links is None:
            skipped += 1
            continue
        fetched += 1
        enqueue(links, depth + 1)
    return CrawlStats(fetched, skipped, failed, capped)


async def _store_page(
    result: Fetched,
    url: str,
    request_key: str,
    ordinal: int,
    scope: Scope,
    store: MapStore,
    seen: set[str],
    renderer: Renderer | None,
) -> list[str] | None:
    """Store a 200 HTML page; return its in-scope links, or None when it was skipped."""
    if "html" not in (result.content_type or "").lower() or not in_scope(result.final_url, scope):
        return None
    text = result.body.decode("utf-8", errors="replace")
    if renderer is not None and needs_render(text):
        text = await renderer.html(result.final_url) or text
    parsed = parse_html(text, result.final_url)
    use_canonical = parsed.canonical is not None and in_scope(parsed.canonical, scope)
    node_url = parsed.canonical if use_canonical and parsed.canonical else result.final_url
    key = canonical_key(node_url)
    node = Node(
        url=node_url,
        key=key,
        title=parsed.title or urlsplit(node_url).path,
        breadcrumbs=parsed.breadcrumbs,
        ord=ordinal,
        source="crawl",
    )
    store.upsert_crawl_node(scope.root, node, etag=result.etag, last_modified=result.last_modified)
    for alias in {request_key, canonical_key(result.final_url)} - {key}:
        store.put_alias(alias, key)
    seen.add(key)
    links = _unique_in_scope(parsed.links, scope)
    store.put_links(key, links)
    return links
