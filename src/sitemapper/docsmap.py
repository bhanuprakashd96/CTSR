from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from sitemapper.fetcher import Fetched, Fetcher
from sitemapper.models import Guide, GuideHit, GuideState, MapConfig, Node, NodeHit, Scope
from sitemapper.sitemaps import read_sitemap
from sitemapper.sites import (
    SiteAdapter,
    _deslug,
    adapter_for,
    nodes_from_entries,
    toc_hash,
)
from sitemapper.store import MapStore
from sitemapper.urls import canonical_key, site_of

log = logging.getLogger(__name__)

LoadStatus = Literal["ready", "loading", "none", "failed"]
Reality = Literal["mapped", "head_ok", "missing", "unknown"]
GONE = frozenset({404, 410})
MIN_HITS_BEFORE_SECOND_GUIDE = 5
DIRECTORY_RETRY_S = 300.0
TOUCH_INTERVAL_S = 60.0
MAX_ROUTE_ATTEMPTS = 2
BACKGROUND_SEED_LOADS = 2
BYTES_PER_MB = 1024 * 1024
STALE_REASON = "stale: guide recheck is pending or failing, showing the stored tree"


def utcnow() -> datetime:
    return datetime.now(UTC)


class GuideGroup(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    base: str
    hits: list[NodeHit]


class BrowseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "unverified"]
    reason: str | None = None
    groups: list[GuideGroup] = []
    more: int = 0


def _unverified(reason: str) -> BrowseResult:
    return BrowseResult(status="unverified", reason=reason)


def _is_json(body: bytes) -> bool:
    try:
        json.loads(body)
    except ValueError:
        return False
    return True


class DocsMap:
    """Lazy three-layer docs map: directory (L0), guide TOC (L1) and page list (L2)."""

    def __init__(
        self,
        store: MapStore,
        config: MapConfig,
        *,
        client: httpx.AsyncClient,
        fetcher: Fetcher | None = None,
        clock: Callable[[], datetime] = utcnow,
        seeds: Mapping[str, Sequence[Guide]] | None = None,
        scopes: Mapping[str, Scope] | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._fetcher = fetcher or Fetcher(config, client, robots_cache=store)
        self._clock = clock
        self._seeds = dict(seeds or {})
        self._scopes = dict(scopes or {})
        self._loads: dict[str, asyncio.Task[Any]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._directory_failed: dict[str, datetime] = {}
        self._touched: dict[str, datetime] = {}

    @property
    def store(self) -> MapStore:
        return self._store

    # ---- configuration helpers

    def _scope(self, site: str) -> Scope:
        return self._scopes.get(site) or Scope(root=f"https://{site}/", mode="domain")

    def _seeds_for(self, site: str) -> list[Guide]:
        return [
            g.model_copy(update={"site": site, "seeded": True}) for g in self._seeds.get(site, ())
        ]

    def _is_official(self, site: str) -> bool:
        return site in self._scopes or site in self._seeds or site in adapter_for(site).hosts

    def _touch(self, root: str) -> None:
        now = self._clock()
        last = self._touched.get(root)
        if last is None or (now - last).total_seconds() >= TOUCH_INTERVAL_S:
            self._touched[root] = now
            self._store.touch(root, now)

    def evict(self, keep: Sequence[str] = ()) -> list[str]:
        return self._store.evict(self._config.cache_max_mb * BYTES_PER_MB, keep=keep)

    # ---- L0, directory

    async def ensure_directory(
        self, site: str, *, budget_s: float | None = None, refresh: bool = False
    ) -> bool:
        at = self._store.directory_at(site)
        now = self._clock()
        ttl = timedelta(hours=self._config.directory_ttl_hours)
        if not refresh and at is not None and now - at < ttl:
            return True
        failed = self._directory_failed.get(site)
        if failed is not None and (now - failed).total_seconds() < DIRECTORY_RETRY_S:
            return False
        key = f"dir:{site}"
        task = self._task_for(key, lambda: self._load_directory(site))
        budget = self._config.load_budget_s if budget_s is None else budget_s
        try:
            return bool(await asyncio.wait_for(asyncio.shield(task), budget))
        except TimeoutError:
            self._store.upsert_guides(self._seeds_for(site))
            return False

    async def _load_directory(self, site: str) -> bool:
        adapter = adapter_for(site)
        url, guides = "", list[Guide]()
        try:
            url, guides = await adapter.directory(self._scope(site), self._fetcher)
        except Exception:
            log.warning("directory load failed for %s", site, exc_info=True)
        now = self._clock()
        if not guides:
            self._store.upsert_guides(self._seeds_for(site))
            self._directory_failed[site] = now
            return False
        merged = self._merge_seeds(site, guides)
        digest = hashlib.sha256("\n".join(sorted(g.root for g in merged)).encode()).hexdigest()
        self._store.replace_directory(site, merged, url, digest, now)
        self._directory_failed.pop(site, None)
        return True

    def _merge_seeds(self, site: str, guides: Iterable[Guide]) -> list[Guide]:
        by_root = {g.root: g for g in guides}
        for seed in self._seeds_for(site):
            listed = by_root.get(seed.root)
            if listed is not None:
                seed = seed.model_copy(
                    update={"index_lastmod": listed.index_lastmod, "sitemaps": listed.sitemaps}
                )
            by_root[seed.root] = seed
        return list(by_root.values())

    # ---- L1, guide TOC

    def _task_for(
        self, key: str, factory: Callable[[], Coroutine[Any, Any, Any]]
    ) -> asyncio.Task[Any]:
        task = self._loads.get(key)
        if task is None or task.done():
            task = asyncio.ensure_future(factory())
            self._loads[key] = task
        return task

    def _recheck_due(self, state: GuideState) -> bool:
        if state.toc_kind == "sitemap" and state.index_lastmod:
            return False
        if state.toc_checked_at is None:
            return True
        age = self._clock() - state.toc_checked_at
        return age > timedelta(hours=self._config.toc_ttl_hours)

    async def ensure_guide(
        self, root: str, *, budget_s: float | None = None, wait: bool = False
    ) -> LoadStatus:
        state = self._store.guide_state(root)
        if state is None or state.toc_kind == "none":
            return "none"
        if state.complete and not self._recheck_due(state):
            self._touch(root)
            return "ready"
        task = self._task_for(root, lambda: self._load_guide(root))
        # A loaded guide whose recheck is slow or failing keeps serving its stored tree.
        fallback: LoadStatus = "ready" if state.complete else "loading"
        if wait:
            status = await asyncio.shield(task)
            return "ready" if state.complete and status == "failed" else status
        budget = self._config.load_budget_s if budget_s is None else budget_s
        try:
            status = await asyncio.wait_for(asyncio.shield(task), budget)
        except TimeoutError:
            return fallback
        return "ready" if state.complete and status == "failed" else status

    def _is_stale(self, root: str) -> bool:
        state = self._store.guide_state(root)
        return state is not None and state.complete and self._recheck_due(state)

    async def _load_guide(self, root: str) -> LoadStatus:
        try:
            status = await self._load_toc(root)
        except Exception:
            log.warning("guide load failed for %s", root, exc_info=True)
            return "failed"
        if status == "ready":
            self._touch_now(root)
            self.evict(keep=[root])
        return status

    def _touch_now(self, root: str) -> None:
        now = self._clock()
        self._touched[root] = now
        self._store.touch(root, now)

    async def _load_toc(self, root: str) -> LoadStatus:
        guide = self._store.guide_by_root(root)
        state = self._store.guide_state(root)
        if guide is None or state is None:
            return "none"
        adapter = adapter_for(guide.site)
        if state.toc_kind is None:
            self._store.set_toc_kind(root, adapter.toc_kind)
        scope = self._scope(guide.site)
        if adapter.toc_kind == "sitemap":
            return await self._load_sitemap_guide(guide, scope)
        return await self._load_remote_toc(guide, state, adapter, scope)

    async def _load_remote_toc(
        self, guide: Guide, state: GuideState, adapter: SiteAdapter, scope: Scope
    ) -> LoadStatus:
        own_url = adapter.toc_url(guide)
        assert own_url is not None
        stored = state.toc_url
        fetched = await self._get_toc(stored or own_url, state if stored else None)
        if stored and stored != own_url and fetched is not None and fetched.status in GONE:
            stored = None
            fetched = await self._get_toc(own_url, None)
        if fetched is None:
            return "failed"
        if fetched.not_modified:
            self._store.set_checked(
                guide.root,
                self._clock(),
                etag=state.toc_etag,
                last_modified=state.toc_last_modified,
            )
            return "ready"
        if fetched.status in GONE:
            self._store.set_toc_kind(guide.root, "none")
            return "none"
        if fetched.status != 200:
            return "failed"
        followup: str | None = None
        if stored is None:
            followup = adapter.toc_followup(guide, fetched.body, fetched.final_url)
            if followup:
                fetched = await self._fetcher.get(followup, kind="toc")
                if fetched is None or fetched.status != 200:
                    return "failed"
        siblings = (
            adapter.toc_siblings(guide, fetched.body, fetched.final_url, scope)
            if stored is None and followup is None
            else []
        )
        extra: list[Fetched] = []
        if siblings:
            pages = await asyncio.gather(
                *(self._fetcher.get(url, kind="toc") for url in siblings),
                return_exceptions=True,
            )
            extra = [
                page
                for page in pages
                if isinstance(page, Fetched) and page.status == 200
            ]
        return self._write_toc(guide, adapter, scope, fetched, extra)

    async def _get_toc(self, url: str, validators: GuideState | None) -> Fetched | None:
        if validators is not None and validators.complete:
            return await self._fetcher.get(
                url,
                kind="toc",
                etag=validators.toc_etag,
                last_modified=validators.toc_last_modified,
            )
        return await self._fetcher.get(url, kind="toc")

    def _write_toc(
        self,
        guide: Guide,
        adapter: SiteAdapter,
        scope: Scope,
        fetched: Fetched,
        extra: Sequence[Fetched] = (),
    ) -> LoadStatus:
        if adapter.toc_kind == "json" and not _is_json(fetched.body):
            return "failed"
        nodes = adapter.parse_toc(guide, fetched.body, fetched.final_url, scope)
        if extra:
            seen = {node.key for node in nodes}
            for tab in extra:
                tab_key = canonical_key(tab.final_url)
                if tab_key not in seen:
                    seen.add(tab_key)
                    slug = tab_key.rsplit("/", 1)[-1]
                    nodes.append(
                        Node(url=tab.final_url, key=tab_key, title=_deslug(slug), ord=len(nodes))
                    )
                for node in adapter.parse_toc(guide, tab.body, tab.final_url, scope):
                    if node.key not in seen:
                        seen.add(node.key)
                        nodes.append(node)
        if not any(n.url for n in nodes):
            self._store.set_toc_kind(guide.root, "none")
            return "none"
        self._store.replace_guide_tree(
            guide.root,
            nodes,
            toc_hash=toc_hash(nodes),
            toc_url=fetched.final_url,
            etag=fetched.etag,
            last_modified=fetched.last_modified,
            now=self._clock(),
        )
        return "ready"

    async def _load_sitemap_guide(self, guide: Guide, scope: Scope) -> LoadStatus:
        if not guide.sitemaps:
            self._store.set_toc_kind(guide.root, "none")
            return "none"
        entries = []
        for sitemap in guide.sitemaps:
            kind, found = await read_sitemap(sitemap, self._fetcher)
            if kind != "urlset":
                return "failed"
            entries.extend(found)
        nodes = nodes_from_entries(guide, entries, scope, source="toc")
        if not any(n.url for n in nodes):
            self._store.set_toc_kind(guide.root, "none")
            return "none"
        self._store.replace_guide_tree(
            guide.root,
            nodes,
            toc_hash=toc_hash(nodes),
            toc_url=None,
            etag=None,
            last_modified=None,
            now=self._clock(),
        )
        return "ready"

    # ---- L2, page list

    async def ensure_pages(self, root: str, *, budget_s: float | None = None) -> bool:
        guide = self._store.guide_by_root(root)
        state = self._store.guide_state(root)
        if guide is None or state is None:
            return False
        url = adapter_for(guide.site).l2_url(guide)
        if url is None:
            return await self.ensure_guide(root, budget_s=budget_s) == "ready"
        age_limit = timedelta(days=self._config.l2_ttl_days)
        if state.l2_at is not None and self._clock() - state.l2_at < age_limit:
            return True
        task = self._task_for(f"l2:{root}", lambda: self._load_pages(guide, url))
        budget = self._config.load_budget_s if budget_s is None else budget_s
        try:
            status: LoadStatus = await asyncio.wait_for(asyncio.shield(task), budget)
            return status == "ready"
        except TimeoutError:
            return False

    async def _load_pages(self, guide: Guide, url: str) -> LoadStatus:
        try:
            kind, entries = await read_sitemap(url, self._fetcher)
            if kind != "urlset":
                return "failed"
            nodes = nodes_from_entries(guide, entries, self._scope(guide.site), source="sitemap")
            self._store.merge_l2(guide.root, nodes, self._clock())
            self._touch_now(guide.root)
            self.evict(keep=[guide.root])
        except Exception:
            log.warning("page list load failed for %s", guide.root, exc_info=True)
            return "failed"
        return "ready"

    # ---- search

    async def browse(
        self,
        site: str,
        query: str,
        *,
        guide: str | None = None,
        node: str | None = None,
        limit: int = 15,
        offset: int = 0,
    ) -> BrowseResult:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config.load_budget_s

        def remaining() -> float:
            return max(deadline - loop.time(), 0.0)

        await self.ensure_directory(site, budget_s=remaining())
        if query == "" and guide is not None:
            result = await self._tree(guide, node, limit, offset, remaining())
        else:
            result = await self._search(site, query, limit, remaining)
        if result.status == "ok" and any(self._is_stale(g.base) for g in result.groups):
            return result.model_copy(update={"reason": STALE_REASON})
        return result

    async def _tree(
        self, root: str, node: str | None, limit: int, offset: int, budget_s: float
    ) -> BrowseResult:
        status = await self.ensure_guide(root, budget_s=budget_s)
        found = self._store.guide_by_root(root)
        if status != "ready" or found is None:
            return _unverified(f"guide not available ({status})")
        hits, total = self._store.children_of(root, node, limit=limit, offset=offset)
        group = GuideGroup(title=found.name, base=root, hits=hits)
        return BrowseResult(status="ok", groups=[group], more=max(total - offset - len(hits), 0))

    async def _search(
        self, site: str, query: str, limit: int, remaining: Callable[[], float]
    ) -> BrowseResult:
        routed = self._store.route(query, site=site)
        top: str | None = None
        for _ in range(MAX_ROUTE_ATTEMPTS):
            if not routed:
                break
            status = await self.ensure_guide(routed[0].root, budget_s=remaining())
            if status == "ready":
                top = routed[0].root
                break
            if status != "none":
                return _unverified(f"guide {status}")
            routed = self._store.route(query, site=site)
        if top is None:
            return self._search_loaded(site, query, limit)
        return self._search_guides(site, query, limit, top, routed)

    def _search_guides(
        self, site: str, query: str, limit: int, top: str, routed: Sequence[GuideHit]
    ) -> BrowseResult:
        first = next(h for h in routed if h.root == top)
        hits = self._store.search(query, guide_root=top, limit=limit)
        groups = [GuideGroup(title=first.name, base=top, hits=hits)] if hits else []
        total = len(hits)
        later = [h for h in routed if h.root != top][:1]
        if total < MIN_HITS_BEFORE_SECOND_GUIDE and later:
            second = later[0]
            state = self._store.guide_state(second.root)
            if state is not None and state.complete:
                more = self._store.search(query, guide_root=second.root, limit=limit - total)
                if more:
                    groups.append(GuideGroup(title=second.name, base=second.root, hits=more))
                    self._touch(second.root)
                    total += len(more)
            else:
                self._task_for(second.root, lambda: self._load_guide(second.root))
        if total == 0:
            return self._search_loaded(site, query, limit)
        return BrowseResult(status="ok", groups=groups)

    def _search_loaded(self, site: str, query: str, limit: int) -> BrowseResult:
        found = self._store.search_site(query, site=site, limit=limit)
        if found:
            by_guide: dict[str, list[NodeHit]] = {}
            for root, hit in found:
                by_guide.setdefault(root, []).append(hit)
            groups = [
                GuideGroup(title=self._guide_name(root), base=root, hits=hits)
                for root, hits in by_guide.items()
            ]
            return BrowseResult(status="ok", groups=groups)
        if self._store.loaded_roots(site):
            return BrowseResult(status="ok")
        self._start_seed_loads(site)
        return _unverified("no guide is loaded yet; loading seeded guides in the background")

    def _guide_name(self, root: str) -> str:
        found = self._store.guide_by_root(root)
        return found.name if found else root

    def _start_seed_loads(self, site: str) -> None:
        seeds = sorted(self._seeds_for(site), key=lambda g: -len(g.areas))
        for seed in seeds[:BACKGROUND_SEED_LOADS]:
            state = self._store.guide_state(seed.root)
            if state is not None and state.toc_kind != "none":
                self._task_for(seed.root, partial(self._load_guide, seed.root))

    def nearest(self, url_or_claim: str, *, site: str) -> str | None:
        """Best loaded page for the text; never fetches."""
        for routed in self._store.route(url_or_claim, site=site, limit=2):
            for hit in self._store.search(url_or_claim, guide_root=routed.root, limit=1):
                if hit.url:
                    return hit.url
        for _, hit in self._store.search_site(url_or_claim, site=site, limit=1):
            if hit.url:
                return hit.url
        return None

    # ---- checks

    async def is_real(self, url: str) -> Reality:
        if self._store.find(url) is not None:
            return "mapped"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._config.load_budget_s

        def remaining() -> float:
            return max(deadline - loop.time(), 0.0)

        site = site_of(canonical_key(url))
        found = self._store.guide_for(url)
        if found is None and self._is_official(site):
            await self.ensure_directory(site, budget_s=remaining())
            found = self._store.guide_for(url)
        if found is None and not self._is_official(site):
            return "unknown"
        if found is not None:
            outcome = await self._probe_guide(found.root, url, remaining)
            if outcome is not None:
                return outcome
        if remaining() <= 0:
            return "unknown"
        return await self._head(url, remaining())

    async def _probe_guide(
        self, root: str, url: str, remaining: Callable[[], float]
    ) -> Reality | None:
        status = await self.ensure_guide(root, budget_s=remaining())
        if status == "loading":
            return "unknown"
        if self._store.find(url) is not None:
            return "mapped"
        if status == "ready":
            await self.ensure_pages(root, budget_s=remaining())
            if self._store.find(url) is not None:
                return "mapped"
        return None

    async def _head(self, url: str, budget_s: float) -> Reality:
        try:
            response = await asyncio.wait_for(self._fetcher.head(url), budget_s)
        except TimeoutError:
            return "unknown"
        if response is None:
            return "unknown"
        if 200 <= response.status < 300:
            return "head_ok"
        return "missing" if response.status in GONE else "unknown"

    def guide_changed_at(self, url: str) -> datetime | None:
        found = self._store.guide_for(url)
        state = self._store.guide_state(found.root) if found else None
        return state.toc_changed_at if state else None

    # ---- prewarm and lifecycle

    async def prewarm(self, site: str, areas: Iterable[str]) -> None:
        wanted = set(areas)
        try:
            await self.ensure_directory(site)
            chosen = [g for g in self._seeds_for(site) if wanted.intersection(g.areas)]
            for seed in chosen[: self._config.prewarm_max_guides]:
                await self.ensure_guide(seed.root, wait=True)
        except Exception:
            log.warning("prewarm failed for %s", site, exc_info=True)

    def start_prewarm(self, site: str, areas: Iterable[str]) -> None:
        task = asyncio.ensure_future(self.prewarm(site, areas))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        pending = [t for t in (*self._loads.values(), *self._tasks) if not t.done()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
