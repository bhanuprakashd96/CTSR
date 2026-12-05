from __future__ import annotations

import math
from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, field_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Scope(_Frozen):
    """Which URLs belong to a map. `include`/`exclude` are path substrings."""

    root: str
    mode: Literal["root_path", "domain", "subdomains"] = "root_path"
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    locale: str | None = None

    @field_validator("root")
    @classmethod
    def _trailing_slash(cls, value: str) -> str:
        return value if value.endswith("/") else value + "/"


class MapConfig(_Frozen):
    crawl: bool = False
    render: bool = False
    user_agent: str = "sitemapper/0.1 (+docs mapping)"
    concurrency: int = 4
    rate_per_host: float = 2.0
    page_timeout_s: float = 15
    sitemap_timeout_s: float = 120
    page_retries: int = 2
    sitemap_retries: int = 1
    max_sitemap_bytes: int = 150_000_000
    load_budget_s: float = 10.0
    toc_ttl_hours: float = 24
    directory_ttl_hours: float = 24
    robots_ttl_hours: float = 24
    l2_ttl_days: float = 7
    cache_max_mb: int = 100
    prewarm_max_guides: int = 8
    max_pages: int = 500_000
    max_depth: int = 6


class Guide(_Frozen):
    site: str
    root: str
    name: str
    tokens: str
    seeded: bool = False
    areas: tuple[str, ...] = ()
    index_lastmod: str | None = None
    sitemaps: tuple[str, ...] = ()


class Node(_Frozen):
    url: str | None
    key: str
    title: str
    breadcrumbs: tuple[str, ...] = ()
    parent_key: str | None = None
    depth: int = 0
    ord: int = 0
    lastmod: datetime | None = None
    source: Literal["toc", "sitemap", "crawl", "render"] = "toc"


class SitemapEntry(_Frozen):
    loc: str
    lastmod: datetime | None
    lastmod_raw: str | None = None


class GuideHit(_Frozen):
    root: str
    name: str
    score: float


class NodeHit(_Frozen):
    title: str
    breadcrumbs: tuple[str, ...]
    url: str | None
    lastmod: datetime | None
    key: str
    has_children: bool


class GuideState(_Frozen):
    toc_url: str | None = None
    toc_kind: Literal["json", "devsite", "sitemap", "none"] | None = None
    toc_hash: str | None = None
    toc_etag: str | None = None
    toc_last_modified: str | None = None
    toc_changed_at: datetime | None = None
    toc_checked_at: datetime | None = None
    l2_at: datetime | None = None
    index_lastmod: str | None = None
    complete: bool = False
    node_count: int = 0


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 3)


class Renderer(Protocol):
    async def html(self, url: str) -> str | None: ...


class RenderUnavailable(RuntimeError):
    pass
