"""The grounding tools agents call, and the verification of community claims."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Collection, Mapping
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urljoin

import boto3
import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.config import get_store
from pydantic import Field

from csa.cloud.profiles import library_for_cloud, profile_for
from csa.config import Settings
from csa.grounding import fetch as fetching
from csa.grounding.aws_backend import AwsBackend, client_config, price_pages
from csa.grounding.azure_backend import AzureBackend
from csa.grounding.backend import (
    DEFAULT_PRICE_LIMIT,
    MAX_CATALOG_MODELS,
    MAX_PRICE_RESULTS,
    CloudBackend,
    PublisherModel,
    status_json,
)
from csa.grounding.evidence import (
    VendorRegistry,
    all_vendor_hosts,
    canonical_url,
    classify_tier,
    make_evidence,
    unverified,
)
from csa.grounding.fetch import Embed, FetchedPage, cached_embedder, page_json, select_passages
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.mcp_tools import (
    load_aws_docs_tools,
    load_azure_docs_tools,
    load_gcp_docs_tools,
)
from csa.grounding.memo import AsyncMemo
from csa.grounding.oss import OssClient
from csa.grounding.resilient import GroundedResult, with_fallback
from csa.grounding.source_map import SourceMap
from csa.hooks.evidence import Clock, utcnow
from csa.hooks.page_query import MIN_QUERY_CHARS
from csa.hooks.policy import host_allowed
from csa.memory.documents import search_documents as find_documents
from csa.memory.store import NS, build_embeddings
from csa.runtime.attempts import run_config, run_identity
from csa.schemas.cloud import Cloud
from csa.schemas.decision import CoverageArea, Evidence, EvidenceKind
from csa.schemas.profile import OrgProfile
from csa.standards.library import _standards_hosts, load_library, standards_search_tool
from sitemapper.docsmap import BrowseResult, DocsMap
from sitemapper.models import NodeHit, approx_tokens
from sitemapper.store import MapStore
from sitemapper.urls import canonical_key

log = logging.getLogger(__name__)

URL_IN_TEXT = re.compile(r"https?://[^\s\"'<>)\]}\\]+")
NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\s?(?:%|[kmb]\b)?", re.IGNORECASE)
WORD = re.compile(r"[a-z][a-z0-9.+-]{3,}")
STOPWORDS = frozenset(
    {"that", "this", "with", "from", "have", "will", "which", "their", "when", "than", "into",
     "each", "also", "such", "only", "more", "most", "does", "support", "supports", "supported"}
)  # fmt: skip
PRICE_LIST_REGION = "us-east-1"  # the Price List API is served from a few regions only
DEFAULT_BEDROCK_REGION = "us-east-1"
BROWSE_MAX_HITS = 15
PAGE_JSON_OVERHEAD = 1000  # page metadata plus JSON escaping of the text
PageQuery = Annotated[
    str,
    Field(
        min_length=MIN_QUERY_CHARS,
        description="The question you are answering from this page; only matching passages return",
    ),
]
BROWSE_MAX_TOKENS = 600
BROWSE_TITLE_CHARS = 80
BROWSE_PATH_CHARS = 60
BREADCRUMB_SEPARATOR = " \u203a "


def bedrock_region() -> str:
    """`AWS_REGION` wins, then boto3's own region (AWS_DEFAULT_REGION or the profile's)."""
    return os.environ.get("AWS_REGION") or boto3.Session().region_name or DEFAULT_BEDROCK_REGION


Verdict = Literal["confirms", "conflicts", "silent"]


def _failed(result: GroundedResult) -> str:
    return status_json("UNVERIFIED", result.error)


def _browse_row(base: str, hit: NodeHit) -> list[str]:
    url = hit.url or hit.key
    row = [
        hit.title[:BROWSE_TITLE_CHARS],
        BREADCRUMB_SEPARATOR.join(hit.breadcrumbs)[:BROWSE_PATH_CHARS],
        url[len(base) :] if url.startswith(base) else url,
    ]
    return [*row, hit.lastmod.date().isoformat()] if hit.lastmod else row


def browse_json(result: BrowseResult, *, tree: bool) -> str:
    """Compact JSON of a browse result, kept under BROWSE_MAX_TOKENS whatever the titles are.
    Hits are dropped from the end. Tree mode counts each one in `more`, so `offset + len(hits)`
    is the next page; search mode does not page and asks for a narrower query instead."""
    groups = [(g.title, g.base, [_browse_row(g.base, h) for h in g.hits]) for g in result.groups]
    more, trimmed = result.more, False

    def render() -> str:
        body: dict[str, Any] = {
            "guides": [
                {"t": title, "base": base, "hits": rows} for title, base, rows in groups if rows
            ]
        }
        if more:
            body["more"] = more
        if trimmed:
            body["hint"] = "narrow the query"
        if result.reason:
            body["note"] = result.reason
        return json.dumps(body, ensure_ascii=False, separators=(",", ":"))

    text = render()
    while approx_tokens(text) >= BROWSE_MAX_TOKENS and any(rows for _, _, rows in groups):
        next(rows for _, _, rows in reversed(groups) if rows).pop()
        more, trimmed = more + tree, trimmed or not tree
        text = render()
    return text


def _normalised_numbers(text: str) -> set[str]:
    return {re.sub(r"[\s,]", "", n).lower() for n in NUMBER.findall(text)}


def judge_claim(claim: str, page_text: str, subject_match: float) -> Verdict:
    """Does an official page confirm, contradict or say nothing about a claim? The page is
    about the claim when it contains `subject_match` of the claim's subject words. A claim with
    numbers is confirmed only if every number appears on the page, otherwise the page conflicts
    with it; a claim without numbers needs every subject word."""
    text = re.sub(r"(?<=\d),(?=\d)", "", page_text.lower())
    numbers = _normalised_numbers(claim)
    subject = {w for w in WORD.findall(claim.lower()) if w not in STOPWORDS}
    if not subject:
        return "silent"
    present = sum(1 for w in subject if w in text) / len(subject)
    if present < (subject_match if numbers else 1.0):
        return "silent"
    if not numbers:
        return "confirms"
    on_page = all(re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text) for n in numbers)
    return "confirms" if on_page else "conflicts"


async def _search_tavily(client: httpx.AsyncClient, key: str, query: str, n: int) -> list[Any]:
    response = await client.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": n},
    )
    response.raise_for_status()
    return [
        {"title": r.get("title"), "url": r["url"], "snippet": r.get("content"),
         "published": r.get("published_date")}
        for r in response.json().get("results", [])
    ]  # fmt: skip


async def _search_exa(client: httpx.AsyncClient, key: str, query: str, n: int) -> list[Any]:
    response = await client.post(
        "https://api.exa.ai/search",
        headers={"x-api-key": key},
        json={"query": query, "numResults": n},
    )
    response.raise_for_status()
    return [
        {"title": r.get("title"), "url": r["url"], "snippet": None,
         "published": r.get("publishedDate")}
        for r in response.json().get("results", [])
    ]  # fmt: skip


SEARCH_PROVIDERS: dict[str, Callable[[httpx.AsyncClient, str, str, int], Awaitable[list[Any]]]] = {
    "tavily": _search_tavily,
    "exa": _search_exa,
}


def open_docs_map(
    settings: Settings, source_maps: Mapping[str, SourceMap], client: httpx.AsyncClient
) -> DocsMap | None:
    """The shared lazy docs map over `settings.paths.docs_map`, seeded and scoped from every
    source map that has a `docs_map` block; None when no cloud has one."""
    configs = {m.docs_map.site: m.docs_map for m in source_maps.values() if m.docs_map}
    if not configs:
        return None
    return DocsMap(
        MapStore(Path(settings.paths.docs_map)),
        settings.grounding.docs_map,
        client=client,
        seeds={site: cfg.guides() for site, cfg in configs.items()},
        scopes={site: cfg.scope() for site, cfg in configs.items()},
    )


def _node_key(guide: str, node: str) -> str:
    """A hit's `#h…` section marker or url (relative to the guide) as the stored node key."""
    return guide + node if node.startswith("#") else canonical_key(urljoin(guide, node))


class GroundingTools:
    """Official-source research tools plus verified use of community sources. Every tool
    returns text and never raises: a source that cannot be read gives an `UNVERIFIED` result."""

    def __init__(
        self,
        settings: Settings,
        *,
        cloud: Cloud,
        backend: CloudBackend,
        source_maps: Mapping[str, SourceMap],
        vendors: VendorRegistry,
        client: httpx.AsyncClient,
        clock: Clock = utcnow,
        docs_map: DocsMap | None = None,
    ) -> None:
        provider = settings.grounding.web_search.provider
        if provider and provider not in SEARCH_PROVIDERS:
            raise ValueError(
                f"unknown web search provider {provider!r}; use {list(SEARCH_PROVIDERS)}"
            )
        self.settings = settings
        self.cloud = cloud
        self._profile = profile_for(cloud)
        self._backend = backend
        self._map = source_maps[cloud]
        self._vendors = vendors
        self._client = client
        self._clock = clock
        self._docs_map = docs_map
        self._allowed = self._map.official_hosts() | all_vendor_hosts(vendors)
        self._oss = OssClient(client)
        self._standards_cache: tuple[tuple[Any, ...], BaseTool] | None = None
        ttl = settings.cache.tool_ttl_s
        # One memo per evidence kind: every agent and concurrent run of this process shares it.
        self._memo: dict[str, AsyncMemo[Any]] = {
            kind: AsyncMemo(ttl.get(kind, 0), timeout_s=settings.resilience.tool_timeout_s)
            for kind in ("docs", "price", "model")
        }
        self._tools = self._build_tools()

    @classmethod
    async def create_all(
        cls, settings: Settings, *, source_maps: Mapping[str, SourceMap], vendors: VendorRegistry
    ) -> dict[Cloud, GroundingTools]:
        """Production wiring: one tool box per cloud with a backend, sharing an HTTP client
        with the configured tool timeout. When a docs MCP is unreachable its search tool
        reports `UNVERIFIED`. AWS credentials come from boto3's default chain; Azure needs
        none."""
        client = httpx.AsyncClient(timeout=settings.resilience.tool_timeout_s)
        docs_tools: list[BaseTool] = []
        key = settings.secrets.google_api_key
        api_key = key.get_secret_value() if key else ""
        if not api_key:
            log.warning(
                "GOOGLE_API_KEY unset; GCP pricing uses public cloud.google.com pricing pages "
                "and GCP docs search relies on browse_docs"
            )
        else:
            try:
                docs_tools = await load_gcp_docs_tools(api_key)
            except Exception:
                log.warning(
                    "developer knowledge MCP unavailable; docs search disabled", exc_info=True
                )
        aws_docs_tools: list[BaseTool] = []
        try:
            aws_docs_tools = await load_aws_docs_tools()
        except Exception:
            log.warning("AWS knowledge MCP unavailable; docs search disabled", exc_info=True)
        azure_docs_tools: list[BaseTool] = []
        try:
            azure_docs_tools = await load_azure_docs_tools()
        except Exception:
            log.warning("Microsoft Learn MCP unavailable; docs search disabled", exc_info=True)
        timeout_s = settings.resilience.tool_timeout_s
        config = client_config(timeout_s)
        docs_map = open_docs_map(settings, source_maps, client)
        backends: dict[Cloud, CloudBackend] = {
            "gcp": GcpBackend(
                api_key,
                client,
                docs_tools=docs_tools,
                timeout_s=timeout_s,
                price_page_urls=price_pages(source_maps["gcp"]),
            ),
            "aws": AwsBackend(
                docs_tools=aws_docs_tools,
                pricing=boto3.client("pricing", region_name=PRICE_LIST_REGION, config=config),
                bedrock=boto3.client("bedrock", region_name=bedrock_region(), config=config),
                client=client,
                timeout_s=timeout_s,
                price_page_urls=price_pages(source_maps["aws"]),
            ),
            "azure": AzureBackend(client, docs_tools=azure_docs_tools, timeout_s=timeout_s),
        }
        return {
            cloud: cls(
                settings,
                cloud=cloud,
                backend=backend,
                source_maps=source_maps,
                vendors=vendors,
                client=client,
                docs_map=docs_map,
            )
            for cloud, backend in backends.items()
        }

    async def aclose(self) -> None:
        if self._docs_map is not None:
            await self._docs_map.aclose()
            self._docs_map.store.close()
        await self._client.aclose()

    @property
    def docs_map(self) -> DocsMap | None:
        return self._docs_map

    def docs_guide_changed_at(self, url: str) -> datetime | None:
        """When the official guide holding `url` last changed its page list; None when unknown."""
        return self._docs_map.guide_changed_at(url) if self._docs_map else None

    @property
    def _strip(self) -> tuple[str, ...]:
        return self.settings.grounding.strip_query_params

    async def _run(
        self,
        primary: Callable[[], Awaitable[Any]],
        claim: str,
        kind: EvidenceKind,
        fallback: Callable[[], Awaitable[Any]] | None = None,
    ) -> GroundedResult:
        return await with_fallback(
            primary,
            fallback,
            claim,
            kind,
            backoff_s=self.settings.grounding.backoff_base_s,
            retry_attempts=self.settings.grounding.retry_attempts,
            timeout_s=self.settings.resilience.tool_timeout_s,
        )

    async def _official_page(self, url: str) -> FetchedPage:
        page: FetchedPage = await self._memo["docs"].get(
            ("official", url),
            lambda: fetching.fetch_official_page(url, client=self._client, allowed=self._allowed),
        )
        return page

    async def _community_page(self, url: str) -> FetchedPage:
        page: FetchedPage = await self._memo["docs"].get(
            ("community", url),
            lambda: fetching.fetch_community_page(url, client=self._client),
        )
        return page

    async def _catalog(self, model: str | None) -> list[PublisherModel] | None:
        found: list[PublisherModel] | None = await self._memo["model"].get(
            ("catalog", model), lambda: self._backend.catalog_models(model)
        )
        return found

    async def refetch(self, url: str) -> FetchedPage | None:
        """Re-read a cited page (community pages too); None when it cannot be read."""
        if host_allowed(url, self._allowed):
            result = await self._run(lambda: self._official_page(url), url, "docs")
        else:
            result = await self._run(lambda: self._community_page(url), url, "docs")
        return result.value if result.verified else None

    @property
    def credentialed_hosts(self) -> frozenset[str]:
        return self._backend.credentialed_hosts

    async def catalog_models(self, model: str | None = None) -> list[PublisherModel] | None:
        """The cloud's model catalog; None when it cannot be read or the cloud has none."""
        result = await self._run(lambda: self._catalog(model), "model catalog", "model")
        return result.value if result.verified else None

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        """Billable service names, or the confirmed members of `wanted` where the cloud cannot
        list them all; None when they cannot be read."""
        result = await self._run(
            lambda: self._memo["price"].get(
                ("services", tuple(sorted(wanted))), lambda: self._backend.service_names(wanted)
            ),
            "billing services",
            "price",
        )
        return result.value if result.verified else None

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> BaseTool:
        return self._tools[name]

    def as_langchain_tools(self, role: str) -> list[BaseTool]:
        """The grounding tools the role's policy permits."""
        allowed = set(self.settings.hooks.tool_policy.get(role, ()))
        return [t for name, t in self._tools.items() if name in allowed]

    async def verify(self, claim: str, kind: EvidenceKind, community_url: str | None) -> Evidence:
        """Look for the same fact on official pages found through docs search. Confirmed:
        official evidence that cites the community source. Contradicted: official evidence
        marked `conflicts_official`. Nothing official found: `community_unverified`."""
        grounding = self.settings.grounding
        search = await self._search_docs(claim) or ""
        urls = dict.fromkeys(
            canonical_url(u.rstrip(".,;"), self._strip) for u in URL_IN_TEXT.findall(search)
        )
        official = [u for u in urls if host_allowed(u, self._map.official_hosts())]
        conflict: Evidence | None = None
        for url in official[: grounding.verify_max_pages]:
            fetched = await self._run(partial(self._official_page, url), claim, kind)
            if not fetched.verified:
                continue
            page: FetchedPage = fetched.value
            verdict = judge_claim(claim, page.text, grounding.verify_subject_match)
            if verdict == "confirms":
                found = make_evidence(claim, url, kind, page.text, strip_params=self._strip)
                corroborated = [community_url] if community_url else []
                return found.model_copy(update={"corroborated_by": corroborated})
            if verdict == "conflicts" and conflict is None:
                conflict = make_evidence(claim, url, kind, page.text, strip_params=self._strip)
                conflict = conflict.model_copy(update={"verification": "conflicts_official"})
        return conflict or await self._community_evidence(claim, kind, community_url)

    async def _search_docs(self, query: str) -> str | None:
        """None when the backend has no docs search; "" when the search failed."""

        async def call() -> str | None:
            async with asyncio.timeout(self.settings.resilience.tool_timeout_s):
                return await self._backend.search_docs(query)

        found = await self._run(call, query, "docs")
        return found.value if found.verified else ""

    async def _community_evidence(
        self, claim: str, kind: EvidenceKind, url: str | None
    ) -> Evidence:
        page = await self.refetch(url) if url else None
        if page is None or not (page.author and page.published_at):
            return unverified(claim, kind, retrieved_at=self._clock())
        return Evidence(
            claim=claim,
            source_url=canonical_url(url or "", self._strip),
            retrieved_at=page.retrieved_at,
            kind=kind,
            sha256=page.sha256,
            tier="community",
            verification="community_unverified",
            author=page.author,
            published_at=page.published_at,
        )

    def _page_embedder(self) -> Embed | None:
        """Embeds page passages for semantic ranking when an embedding model is configured. The
        model is built on first use, so a missing provider only disables semantic ranking."""
        model = self.settings.models.embedding_model
        if not model:
            return None
        built: list[Embeddings] = []

        async def embed(texts: list[str]) -> list[list[float]]:
            if not built:
                built.append(build_embeddings(model))
            return await built[0].aembed_documents(texts)

        return cached_embedder(embed, timeout_s=self.settings.resilience.tool_timeout_s)

    def _build_tools(self) -> dict[str, BaseTool]:
        max_chars = self.settings.grounding.max_page_chars
        passage_chars = self.settings.grounding.page_passage_chars
        # a page read stays under the tool-output cap so `next_offset` is where the text stopped
        room = self.settings.cache.tool_output_max_chars - PAGE_JSON_OVERHEAD
        read_chars = min(max_chars, room) if room > 0 else max_chars
        embed = self._page_embedder()

        async def search_docs(query: str) -> str:
            text = await self._search_docs(query)
            if text is None:
                return status_json("UNVERIFIED", "docs search is not available")
            return text or status_json("UNVERIFIED", "docs search returned nothing")

        async def page_result(page: FetchedPage, query: str, offset: int | None) -> str:
            if offset is not None:
                return page_json(page, read_chars, offset=offset)
            passages = await select_passages(page.text, query, passage_chars, embed)
            return page_json(page, read_chars, query=query, passages=passages)

        async def fetch_official_page(url: str, query: PageQuery, offset: int | None = None) -> str:
            """Fetch one official or vendor-registry page (https) and return the passages that
            answer `query`. Pass `offset` (a `next_offset` from an earlier read) to read the
            page text from there instead."""
            result = await self._run(lambda: self._official_page(url), f"page {url}", "docs")
            if not result.verified:
                return _failed(result)
            return await page_result(result.value, query, offset)

        async def price_lookup(
            service: str,
            region: str | None = None,
            query: str | None = None,
            limit: int = DEFAULT_PRICE_LIMIT,
        ) -> str:
            result = await self._run(
                lambda: self._memo["price"].get(
                    ("price", service, region, query, min(max(1, limit), MAX_PRICE_RESULTS)),
                    lambda: self._backend.price_lookup(
                        service, region, query, min(max(1, limit), MAX_PRICE_RESULTS)
                    ),
                ),
                f"price of {service}",
                "price",
            )
            return result.value if result.verified else _failed(result)

        profile = self._profile
        page_chars = min(max_chars, profile.model_page_chars or max_chars)

        async def model_catalog(model: str | None = None) -> str:
            async def catalog() -> str:
                models = await self._catalog(model)
                if models is None:
                    raise LookupError(f"{profile.display_name} has no model catalog API")
                shared = self._backend.catalog_source_url
                entries = [
                    m.model_dump(exclude_none=True, exclude={"source_url"} if shared else set())
                    for m in models[: MAX_CATALOG_MODELS if model else profile.unfiltered_model_cap]
                ]
                return json.dumps({"source_url": shared, "models": entries} if shared else entries)

            async def versions_page() -> str:
                url = next(
                    e.url_pattern
                    for e in self._map.entries_for(CoverageArea.models)
                    if e.name == self._backend.models_fallback_entry
                )
                return page_json(await self._official_page(url), page_chars)

            result = await self._run(catalog, "model catalog", "model", versions_page)
            return result.value if result.verified else _failed(result)

        async def oss_project_info(project: str) -> str:
            """Facts about an open-source project from its registry: `owner/repo` reads GitHub
            (last commit, stars, open issues, licence), a bare name reads PyPI (latest
            version, release date, licence)."""
            read = self._oss.github if "/" in project else self._oss.pypi
            result = await self._run(lambda: read(project), f"oss {project}", "oss")
            return json.dumps(result.value) if result.verified else _failed(result)

        async def source_map_lookup(area: str, product: str | None = None) -> str:
            """The official pages, tools and query templates to use for a coverage area, with
            `{product}` filled in when given."""
            try:
                entries = self._map.entries_for(area, product)
            except ValueError:
                return status_json(
                    "UNKNOWN_AREA", f"valid areas: {[a.value for a in CoverageArea]}"
                )
            return json.dumps([e.model_dump() for e in entries])

        async def web_search(query: str) -> str:
            """Search the web (community blogs, forums, vendor sites). Each result is labelled
            official, vendor or community; community results need verification."""
            provider = self.settings.grounding.web_search.provider
            key = self.settings.secrets.web_search_api_key
            if not provider or key is None:
                return status_json("UNVERIFIED", "web search is not configured")
            search = SEARCH_PROVIDERS[provider]
            n = self.settings.grounding.web_search.max_results
            result = await self._run(
                lambda: search(self._client, key.get_secret_value(), query, n), query, "docs"
            )
            if not result.verified:
                return _failed(result)
            blocked = frozenset(self.settings.grounding.community.block_hosts)
            return json.dumps(
                [
                    {**r, "tier": classify_tier(r["url"], self._map, self._vendors)}
                    for r in result.value
                    if not host_allowed(r["url"], blocked)
                ]
            )

        async def fetch_community_page(
            url: str, query: PageQuery, offset: int | None = None
        ) -> str:
            """Fetch any https page (blog, forum) with its author and publish date where the
            page states them. `query` and `offset` work as for `fetch_official_page`."""
            if host_allowed(url, frozenset(self.settings.grounding.community.block_hosts)):
                return status_json("BLOCKED", f"{url!r} is on the community block list")
            result = await self._run(
                lambda: self._community_page(url),
                f"page {url}",
                "docs",
            )
            if not result.verified:
                return _failed(result)
            return await page_result(result.value, query, offset)

        async def verify_claim(
            claim: str, kind: EvidenceKind, community_url: str | None = None
        ) -> str:
            """Check a claim (optionally from a community page) against official sources.
            Returns evidence: official and corroborated, `conflicts_official`, or
            `community_unverified`/UNVERIFIED when nothing official confirms it."""
            return (await self.verify(claim, kind, community_url)).model_dump_json()

        async def search_documents(query: str) -> str:
            """Search the organisation's imported documents (SOPs, standards, meeting notes) and
            this project's. Returns the best-matching passages with their source file."""
            try:
                store = get_store()
            except (RuntimeError, KeyError):
                return "[]"  # outside a graph run there is no store
            try:
                async with asyncio.timeout(self.settings.resilience.tool_timeout_s):
                    hits = await find_documents(
                        store,
                        self.settings.org_id,
                        run_identity().project_id,
                        query,
                        self.settings.memory.search_limit,
                    )
            except Exception as e:
                log.warning("document search failed", exc_info=True)
                return status_json("UNVERIFIED", type(e).__name__)
            return json.dumps(hits)

        async def search_standards(query: str = "", url: str | None = None) -> str:
            """Search the applicable standards, controls and the organisation's imported SOPs. Pass
            `url` (an official standards page cited by a control) for a deeper lookup of that
            page."""
            try:
                store = get_store()
            except (RuntimeError, KeyError):
                return "[]"
            org_id = str(run_config().get("org_id", self.settings.org_id))
            try:
                async with asyncio.timeout(self.settings.resilience.tool_timeout_s):
                    item = await store.aget(NS.profile(org_id), "current")
                    profile = OrgProfile.model_validate(item.value) if item else OrgProfile()
                    library = library_for_cloud(
                        await load_library(self.settings, profile, store, org_id), self.cloud
                    )
                    key = (
                        id(store),
                        org_id,
                        tuple((p.id, p.version, len(p.controls)) for p in library),
                    )
                    if self._standards_cache is None or self._standards_cache[0] != key:
                        hosts = _standards_hosts(library)

                        async def fetch_standard(target: str) -> FetchedPage:
                            return await fetching.fetch_official_page(
                                target, client=self._client, allowed=hosts
                            )

                        tool = standards_search_tool(
                            library,
                            store,
                            fetch_standard,
                            org_id=org_id,
                            max_page_chars=max_chars,
                        )
                        self._standards_cache = (key, tool)
                    return str(await self._standards_cache[1].ainvoke({"query": query, "url": url}))
            except Exception as e:
                log.warning("standards search failed", exc_info=True)
                return status_json("UNVERIFIED", type(e).__name__)

        async def browse_docs(
            query: str = "", guide: str | None = None, node: str | None = None, offset: int = 0
        ) -> str:
            """Find the exact official page by guide, title and section; tree mode (no query, a
            `guide` base url) walks a guide one level at a time, `node` being a hit's url or `#h`
            marker (pass offset to page through `more`); search results do not page, so narrow the
            query instead. Fetch only the page you pick."""
            site = self._map.docs_map.site if self._map.docs_map else None
            if self._docs_map is None or site is None:
                return status_json("UNVERIFIED", f"no docs map; use {profile.docs_tool}")
            root = guide if guide is None or guide.endswith("/") else guide + "/"
            tree = not query.strip() and root is not None
            try:
                result = await self._docs_map.browse(
                    site,
                    query.strip(),
                    guide=root,
                    node=_node_key(root, node) if root and node else None,
                    limit=BROWSE_MAX_HITS,
                    offset=max(offset, 0),
                )
            except Exception:
                log.warning("browse_docs failed", exc_info=True)
                return status_json("UNVERIFIED", f"map error; use {profile.docs_tool}")
            if result.status != "ok":
                reason = f"{result.reason}; retry shortly or use {profile.docs_tool}"
                return status_json("UNVERIFIED", reason)
            return browse_json(result, tree=tree)

        search_docs.__doc__ = (
            f"Search {profile.display_name}'s official documentation. Returns title, url and a "
            "short snippet per hit."
        )
        price_lookup.__doc__ = (
            f"List public USD prices for a {profile.display_name} service name, optionally one "
            "region and a description filter. Returns a capped, compact list."
        )
        model_catalog.__doc__ = (
            f"List {profile.display_name} models with lifecycle status; falls back to the "
            "official model-versions page."
        )
        functions: dict[str, Callable[..., Awaitable[Any]]] = {
            profile.docs_tool: search_docs,
            profile.price_tool: price_lookup,
            profile.model_tool: model_catalog,
            **{
                fn.__name__: fn
                for fn in (
                    browse_docs,
                    fetch_official_page,
                    oss_project_info,
                    source_map_lookup,
                    web_search,
                    fetch_community_page,
                    verify_claim,
                    search_documents,
                    search_standards,
                )  # fmt: skip
            },
        }
        tools = [
            StructuredTool.from_function(coroutine=fn, name=name, description=fn.__doc__ or name)
            for name, fn in functions.items()
        ]
        return {t.name: t for t in tools}
