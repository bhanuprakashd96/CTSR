from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit

import httpx

from sitemapper.crawl import CrawlStats, crawl
from sitemapper.docsmap import DocsMap, utcnow
from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, MapConfig, Scope
from sitemapper.render import PlaywrightRenderer
from sitemapper.sites import SiteAdapter, adapter_for
from sitemapper.store import MapStore
from sitemapper.urls import site_of

log = logging.getLogger(__name__)

BUILD_BUDGET_S = 3600.0
DEVSITE_TOC_REQUESTS = 2
LOCALE_SITES = frozenset({"docs.aws.amazon.com", "learn.microsoft.com"})
LEARN_SITE = "learn.microsoft.com"
DEFAULT_LOCALE = "en-us"


@dataclass(frozen=True)
class BuildReport:
    guides: int
    nodes: int
    requests: int
    failed: list[str] = field(default_factory=list)
    capped: list[str] = field(default_factory=list)
    crawl: CrawlStats | None = None
    directory_only: bool = False

    @property
    def complete(self) -> bool:
        return not (self.failed or self.capped)


def estimate(guides: Sequence[Guide], adapter: SiteAdapter, interval_s: float) -> tuple[int, float]:
    """Requests and seconds to load `guides` that are not yet complete."""
    requests = 0
    for guide in guides:
        if adapter.toc_kind == "devsite":
            requests += DEVSITE_TOC_REQUESTS
        elif adapter.toc_kind == "sitemap":
            requests += len(guide.sitemaps)
        else:
            requests += 1
        if adapter.l2_url(guide) is not None:
            requests += 1
    return requests, requests * interval_s


def site_scope(scope: Scope) -> Scope:
    """The scope a cloud's directory is read with: site-wide, whatever ROOT was given."""
    site = site_of(scope.root)
    if not adapter_for(site).hosts:
        return scope
    locale = scope.locale or (DEFAULT_LOCALE if site in LOCALE_SITES else None)
    if site == LEARN_SITE:
        root, mode = f"https://{site}/{locale}/azure/", "root_path"
    else:
        root, mode = f"https://{site}/", "domain"
    return Scope(
        root=root,
        mode=mode,
        include=scope.include,
        exclude=scope.exclude,
        locale=locale,
    )


def _roots_to_load(
    store: MapStore, scope: Scope, site: str, all_guides: bool, guides: Sequence[str]
) -> tuple[list[str], bool]:
    """The guide roots to build, and whether only the directory was asked for."""
    if guides:
        return list(guides), False
    if all_guides:
        return [g.root for g in store.iter_guides(site)], False
    own = store.guide_for(scope.root)
    if own is not None:
        return [own.root], False
    if not adapter_for(site).hosts:
        return [g.root for g in store.iter_guides(site)], False
    return [], True


def _pending(store: MapStore, site: str) -> list[Guide]:
    pending = []
    for guide in store.iter_guides(site):
        state = store.guide_state(guide.root)
        if state is None or not state.complete:
            pending.append(guide)
    return pending


async def _crawl(
    scope: Scope,
    config: MapConfig,
    fetcher: Fetcher,
    store: MapStore,
    strategy: Literal["bfs", "dfs"],
) -> CrawlStats:
    async with contextlib.AsyncExitStack() as stack:
        renderer = None
        if config.render:
            renderer = await stack.enter_async_context(PlaywrightRenderer(config))
        return await crawl(
            [scope.root], scope, config, fetcher, store, strategy=strategy, renderer=renderer
        )


def _totals(store: MapStore, site: str) -> tuple[int, int]:
    counts = [s.node_count for g in store.iter_guides(site) if (s := store.guide_state(g.root))]
    return sum(1 for c in counts if c), sum(counts)


async def build(
    scope: Scope,
    store: MapStore,
    config: MapConfig,
    *,
    client: httpx.AsyncClient,
    fetcher: Fetcher | None = None,
    all_guides: bool = False,
    guides: Sequence[str] = (),
    strategy: Literal["bfs", "dfs"] = "bfs",
    on_estimate: Callable[[int, float], None] | None = None,
    clock: Callable[[], datetime] = utcnow,
    seeds: Mapping[str, Sequence[Guide]] | None = None,
) -> BuildReport:
    """Build the map for `scope`'s site: directory, guide trees, optional page lists and crawl.

    The directory is always re-read, so a rerun picks up changed guides and retries failed ones.
    """
    fetcher = fetcher or Fetcher(config, client, robots_cache=store)
    site = site_of(scope.root)
    adapter = adapter_for(site)
    docs_map = DocsMap(
        store,
        config,
        client=client,
        fetcher=fetcher,
        clock=clock,
        seeds=seeds,
        scopes={site: site_scope(scope)},
    )
    failed: list[str] = []
    capped: list[str] = []
    stats: CrawlStats | None = None
    try:
        if not await docs_map.ensure_directory(site, budget_s=BUILD_BUDGET_S, refresh=True):
            failed.append(scope.root)
        roots, directory_only = _roots_to_load(store, scope, site, all_guides, guides)
        if all_guides and on_estimate is not None:
            delay = fetcher.crawl_delay(urlsplit(scope.root).netloc) or 0.0
            on_estimate(
                *estimate(_pending(store, site), adapter, max(1 / config.rate_per_host, delay))
            )
        for root in roots:
            if (
                store.guide_by_root(root) is None
                or await docs_map.ensure_guide(root, wait=True) == "failed"
            ):
                failed.append(root)
        if all_guides:
            for guide in store.iter_guides(site):
                if adapter.l2_url(guide) is None or guide.root in failed:
                    continue
                if not await docs_map.ensure_pages(guide.root, budget_s=BUILD_BUDGET_S):
                    failed.append(guide.root)
        if config.crawl:
            stats = await _crawl(scope, config, fetcher, store, strategy)
            if stats.capped:
                capped.append(scope.root)
        elif config.render:
            log.warning("render needs crawl: pass --crawl as well; nothing was rendered")
    finally:
        await docs_map.aclose()
    guide_count, node_count = _totals(store, site)
    return BuildReport(
        guides=guide_count,
        nodes=node_count,
        requests=fetcher.requests,
        failed=failed,
        capped=capped,
        crawl=stats,
        directory_only=directory_only,
    )
