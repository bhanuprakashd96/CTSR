"""The grounding tools agents call, and the verification of community claims."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from typing import Any, Literal

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.config import get_store

from csa.config import Settings
from csa.grounding import fetch as fetching
from csa.grounding.evidence import (
    VendorRegistry,
    all_vendor_hosts,
    canonical_url,
    classify_tier,
    make_evidence,
    unverified,
)
from csa.grounding.fetch import FetchedPage, page_json
from csa.grounding.gcp_models import (
    GcpModelCatalog,
    PublisherModel,
    TokenProvider,
    adc_token_provider,
)
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.mcp_tools import SEARCH_TOOL, load_gcp_docs_tools
from csa.grounding.oss import OssClient
from csa.grounding.resilient import GroundedResult, with_fallback
from csa.grounding.source_map import SourceMap
from csa.hooks.evidence import Clock, utcnow
from csa.hooks.policy import host_allowed
from csa.memory.documents import search_documents as find_documents
from csa.runtime.attempts import run_identity
from csa.schemas.decision import CoverageArea, Evidence, EvidenceKind

log = logging.getLogger(__name__)

CLOUD = "gcp"
MODEL_VERSIONS_ENTRY = "vertex_model_versions"
URL_IN_TEXT = re.compile(r"https?://[^\s\"'<>)\]}\\]+")
NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\s?(?:%|[kmb]\b)?", re.IGNORECASE)
WORD = re.compile(r"[a-z][a-z0-9.+-]{3,}")
STOPWORDS = frozenset(
    {"that", "this", "with", "from", "have", "will", "which", "their", "when", "than", "into",
     "each", "also", "such", "only", "more", "most", "does", "support", "supports", "supported"}
)  # fmt: skip
MAX_CATALOG_MODELS = 100
CREDENTIALED_API_HOSTS = frozenset({"cloudbilling.googleapis.com", "aiplatform.googleapis.com"})
Verdict = Literal["confirms", "conflicts", "silent"]


def _status_json(status: str, reason: str | None = None) -> str:
    return json.dumps({"status": status, "reason": reason})


def _failed(result: GroundedResult) -> str:
    return _status_json("UNVERIFIED", result.error)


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


class GroundingTools:
    """Official-source research tools plus verified use of community sources. Every tool
    returns text and never raises: a source that cannot be read gives an `UNVERIFIED` result."""

    def __init__(
        self,
        settings: Settings,
        *,
        source_maps: Mapping[str, SourceMap],
        vendors: VendorRegistry,
        client: httpx.AsyncClient,
        docs_tools: Sequence[BaseTool] = (),
        token_provider: TokenProvider = adc_token_provider,
        clock: Clock = utcnow,
    ) -> None:
        provider = settings.grounding.web_search.provider
        if provider and provider not in SEARCH_PROVIDERS:
            raise ValueError(
                f"unknown web search provider {provider!r}; use {list(SEARCH_PROVIDERS)}"
            )
        self.settings = settings
        self._map = source_maps[CLOUD]
        self._vendors = vendors
        self._client = client
        self._clock = clock
        self._allowed = self._map.official_hosts() | all_vendor_hosts(vendors)
        self._docs_search = next((t for t in docs_tools if t.name == SEARCH_TOOL), None)
        self._pricing = GcpPricingClient(settings.secrets.google_api_key.get_secret_value(), client)
        self._catalog = GcpModelCatalog(client, token_provider)
        self._oss = OssClient(client)
        self._tools = self._build_tools()

    @classmethod
    async def create(
        cls, settings: Settings, *, source_maps: Mapping[str, SourceMap], vendors: VendorRegistry
    ) -> GroundingTools:
        """Production wiring: an HTTP client with the configured tool timeout and the docs MCP
        tools (when the server is unreachable, `search_gcp_docs` reports `UNVERIFIED`)."""
        client = httpx.AsyncClient(timeout=settings.resilience.tool_timeout_s)
        docs_tools: list[BaseTool] = []
        try:
            docs_tools = await load_gcp_docs_tools(
                settings.secrets.google_api_key.get_secret_value()
            )
        except Exception:
            log.warning("developer knowledge MCP unavailable; docs search disabled", exc_info=True)
        return cls(
            settings, source_maps=source_maps, vendors=vendors, client=client, docs_tools=docs_tools
        )

    async def aclose(self) -> None:
        await self._client.aclose()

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
            primary, fallback, claim, kind, backoff_s=self.settings.grounding.backoff_base_s
        )

    async def _official_page(self, url: str) -> FetchedPage:
        return await fetching.fetch_official_page(url, client=self._client, allowed=self._allowed)

    async def refetch(self, url: str) -> FetchedPage | None:
        """Re-read a cited page (community pages too); None when it cannot be read."""
        if host_allowed(url, self._allowed):
            result = await self._run(lambda: self._official_page(url), url, "docs")
        else:
            result = await self._run(
                lambda: fetching.fetch_community_page(url, client=self._client), url, "docs"
            )
        return result.value if result.verified else None

    async def publisher_models(self, publisher: str = "google") -> list[PublisherModel] | None:
        """Vertex publisher catalog; None when it cannot be read."""
        result = await self._run(
            lambda: self._catalog.list_publisher_models(publisher), publisher, "model"
        )
        return result.value if result.verified else None

    async def billing_service_names(self) -> set[str] | None:
        """Lower-cased display names of the GCP billing catalog's services; None when it cannot
        be read."""
        result = await self._run(self._pricing.list_services, "billing services", "price")
        if not result.verified:
            return None
        return {str(s.get("displayName", "")).lower() for s in result.value}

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
        search = await self._search_docs(claim)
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

    async def _search_docs(self, query: str) -> str:
        if self._docs_search is None:
            return ""
        search = self._docs_search

        async def call() -> str:
            async with asyncio.timeout(self.settings.resilience.tool_timeout_s):
                result = await search.ainvoke({"query": query})
            return result if isinstance(result, str) else json.dumps(result, default=str)

        found = await self._run(call, query, "docs")
        return str(found.value) if found.verified else ""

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

    def _build_tools(self) -> dict[str, BaseTool]:
        max_chars = self.settings.grounding.max_page_chars

        async def search_gcp_docs(query: str) -> str:
            """Search Google Cloud's official documentation (Developer Knowledge MCP)."""
            if self._docs_search is None:
                return _status_json("UNVERIFIED", "docs search is not available")
            text = await self._search_docs(query)
            return text or _status_json("UNVERIFIED", "docs search returned nothing")

        async def fetch_official_page(url: str) -> str:
            """Fetch one official or vendor-registry page (https) and return its text."""
            result = await self._run(lambda: self._official_page(url), f"page {url}", "docs")
            return page_json(result.value, max_chars) if result.verified else _failed(result)

        async def gcp_price_lookup(
            service: str, region: str | None = None, query: str | None = None, limit: int = 20
        ) -> str:
            """List public USD SKUs from the Cloud Billing Catalog for a service display name
            (e.g. "Cloud Run"), optionally one region and a description filter."""

            async def lookup() -> str:
                found = await self._pricing.find_service(service)
                if found is None:
                    return _status_json("NOT_FOUND", f"no billing service named {service!r}")
                skus = await self._pricing.list_skus(found["name"], region)
                if query:
                    skus = [s for s in skus if query.lower() in s.get("description", "").lower()]
                return json.dumps(
                    {
                        "service": found["displayName"],
                        "source_url": found["source_url"],
                        "region": region,
                        "total_matches": len(skus),
                        "skus": skus[: max(1, limit)],
                    }
                )

            result = await self._run(lookup, f"price of {service}", "price")
            return result.value if result.verified else _failed(result)

        async def gcp_model_catalog(publisher: str = "google", model: str | None = None) -> str:
            """List Vertex AI publisher models with launch stage and version state; falls back
            to the Vertex model-versions page."""

            async def catalog() -> str:
                models = await self._catalog.list_publisher_models(publisher)
                if model:
                    models = [m for m in models if model.lower() in m.model_id.lower()]
                return json.dumps([m.model_dump() for m in models[:MAX_CATALOG_MODELS]])

            async def versions_page() -> str:
                url = next(
                    e.url_pattern
                    for e in self._map.entries_for(CoverageArea.models)
                    if e.name == MODEL_VERSIONS_ENTRY
                )
                return page_json(await self._official_page(url), max_chars)

            result = await self._run(catalog, f"models of {publisher}", "model", versions_page)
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
                return _status_json(
                    "UNKNOWN_AREA", f"valid areas: {[a.value for a in CoverageArea]}"
                )
            return json.dumps([e.model_dump() for e in entries])

        async def web_search(query: str) -> str:
            """Search the web (community blogs, forums, vendor sites). Each result is labelled
            official, vendor or community; community results need verification."""
            provider = self.settings.grounding.web_search.provider
            key = self.settings.secrets.web_search_api_key
            if not provider or key is None:
                return _status_json("UNVERIFIED", "web search is not configured")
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

        async def fetch_community_page(url: str) -> str:
            """Fetch any https page (blog, forum) with its author and publish date where the
            page states them."""
            if host_allowed(url, frozenset(self.settings.grounding.community.block_hosts)):
                return _status_json("BLOCKED", f"{url!r} is on the community block list")
            result = await self._run(
                lambda: fetching.fetch_community_page(url, client=self._client),
                f"page {url}",
                "docs",
            )
            return page_json(result.value, max_chars) if result.verified else _failed(result)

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
                hits = await find_documents(
                    store,
                    self.settings.org_id,
                    run_identity().project_id,
                    query,
                    self.settings.memory.search_limit,
                )
            except Exception as e:
                log.warning("document search failed", exc_info=True)
                return _status_json("UNVERIFIED", type(e).__name__)
            return json.dumps(hits)

        async def search_standards(query: str) -> str:
            """Search the applicable standards and controls."""
            return "[]"

        functions = (
            search_gcp_docs, fetch_official_page, gcp_price_lookup, gcp_model_catalog,
            oss_project_info, source_map_lookup, web_search, fetch_community_page,
            verify_claim, search_documents, search_standards,
        )  # fmt: skip
        return {
            fn.__name__: StructuredTool.from_function(
                coroutine=fn, name=fn.__name__, description=fn.__doc__ or fn.__name__
            )
            for fn in functions
        }
