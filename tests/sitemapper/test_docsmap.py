from __future__ import annotations

import asyncio
import inspect
import json
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from sitemapper.docsmap import DocsMap
from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, MapConfig, Node, Scope
from sitemapper.sites import guide_tokens
from sitemapper.store import MapStore

FIXTURES = Path(__file__).parent / "fixtures"
T0 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)

AWS = "docs.aws.amazon.com"
AWS_INDEX = f"https://{AWS}/sitemap_index.xml"
LAMBDA = f"https://{AWS}/lambda/latest/dg/"
LAMBDA_API = f"https://{AWS}/lambda/latest/api/"
SECRETS = f"https://{AWS}/secretsmanager/latest/userguide/"
LEARN = "learn.microsoft.com"
LEARN_ROOT = f"https://{LEARN}/en-us/azure/"
LEARN_BREAD = f"{LEARN_ROOT}bread/toc.json"
FUNCTIONS = f"{LEARN_ROOT}azure-functions/"
GCP = "docs.cloud.google.com"
GCP_DOCS = f"https://{GCP}/docs"
RUN = f"https://{GCP}/run/docs/"
RUN_LEAF = f"{RUN}overview/what-is-cloud-run"
MONITORING = f"https://{GCP}/monitoring/docs/"
EXAMPLE = "example.test"

SCOPES = {
    AWS: Scope(root=f"https://{AWS}/", mode="domain", locale="en-us"),
    LEARN: Scope(root=LEARN_ROOT, locale="en-us", exclude=("/azure/templates/",)),
    GCP: Scope(root=f"https://{GCP}/", mode="domain"),
}


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _entry(item: str | tuple[str, str]) -> str:
    loc, lastmod = (item, None) if isinstance(item, str) else item
    stamp = f"<lastmod>{lastmod}</lastmod>" if lastmod else ""
    return f"<loc>{loc}</loc>{stamp}"


def sitemap_index(*children: str | tuple[str, str]) -> bytes:
    body = "".join(f"<sitemap>{_entry(c)}</sitemap>" for c in children)
    return f'<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</sitemapindex>'.encode()


def urlset(*pages: str | tuple[str, str]) -> bytes:
    body = "".join(f"<url>{_entry(p)}</url>" for p in pages)
    return f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'.encode()


def aws_directory(*roots: str) -> bytes:
    return sitemap_index(*(f"{r}sitemap.xml" for r in roots))


def aws_toc(*pages: tuple[str, str]) -> bytes:
    return json.dumps({"contents": [{"title": t, "href": f"{s}.html"} for s, t in pages]}).encode()


def learn_directory(*items: tuple[str, str]) -> bytes:
    return json.dumps(
        {"items": [{"href": f"/azure/{p}/", "toc_title": t} for p, t in items]}
    ).encode()


def devsite_directory(*paths: str) -> bytes:
    links = "".join(f'<a href="/{p}/docs">{p}</a>' for p in paths)
    return f"<html><body>{links}</body></html>".encode()


def nav_page(*links: str) -> bytes:
    items = "".join(
        f'<li class="devsite-nav-item"><a href="{h}" class="devsite-nav-title">'
        f'<span class="devsite-nav-text">{h}</span></a></li>'
        for h in links
    )
    return f'<nav class="devsite-book-nav"><ul class="devsite-nav-list">{items}</ul></nav>'.encode()


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, hours: float) -> None:
        self.now += timedelta(hours=hours)


Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


class World:
    """MockTransport handler: robots.txt aside, every request is recorded and routed by URL."""

    def __init__(self, ft: FakeTime, robots: Mapping[str, str]) -> None:
        self.ft = ft
        self.robots = dict(robots)
        self.routes: dict[str, Handler] = {}
        self.sent: list[tuple[str, str, float]] = []

    def serve(self, url: str, body: bytes | str = b"", status: int = 200, **headers: str) -> None:
        content = body.encode() if isinstance(body, str) else body
        self.routes[url] = lambda _r: httpx.Response(status, content=content, headers=headers)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=self.robots.get(request.url.host, ""))
        url = str(request.url)
        self.sent.append((request.method, url, self.ft.now))
        handler = self.routes.get(url)
        if handler is None:
            return httpx.Response(404)
        result = handler(request)
        return await result if inspect.isawaitable(result) else result

    def urls(self, method: str | None = None) -> list[str]:
        return [u for m, u, _ in self.sent if method is None or m == method]


@dataclass
class Env:
    world: World
    clock: Clock
    store: MapStore
    dm: DocsMap

    def serve(self, url: str, body: bytes | str = b"", status: int = 200, **headers: str) -> None:
        self.world.serve(url, body, status, **headers)

    def urls(self, method: str | None = None) -> list[str]:
        return self.world.urls(method)


Make = Callable[..., Env]


@pytest.fixture
async def make(tmp_path: Path) -> AsyncIterator[Make]:
    opened: list[tuple[Env, httpx.AsyncClient]] = []

    def build(
        config: MapConfig | None = None,
        *,
        seeds: Mapping[str, Sequence[Guide]] | None = None,
        scopes: Mapping[str, Scope] | None = None,
        robots: Mapping[str, str] | None = None,
    ) -> Env:
        cfg = config or MapConfig()
        ft, clock = FakeTime(), Clock()
        world = World(ft, robots or {})
        client = httpx.AsyncClient(transport=httpx.MockTransport(world))
        store = MapStore(tmp_path / f"map{len(opened)}.sqlite")
        fetcher = Fetcher(cfg, client, clock=ft.clock, sleep=ft.sleep)
        dm = DocsMap(
            store,
            cfg,
            client=client,
            fetcher=fetcher,
            clock=clock,
            seeds=seeds,
            scopes=SCOPES if scopes is None else scopes,
        )
        env = Env(world, clock, store, dm)
        opened.append((env, client))
        return env

    yield build
    for env, client in opened:
        await env.dm.aclose()
        env.store.close()
        await client.aclose()


def aws_env(make: Make, *roots: str, config: MapConfig | None = None, **kw: object) -> Env:
    env: Env = make(config, **kw)
    env.serve(AWS_INDEX, aws_directory(*roots))
    return env


def titles(result_groups: Sequence[object]) -> list[str]:
    return [h.title for g in result_groups for h in g.hits]  # type: ignore[attr-defined]


LAMBDA_PAGES = (
    ("configuration-memory", "Configuring Lambda function memory"),
    ("welcome", "What is Lambda"),
)


async def test_cold_start_costs_one_directory_request_and_guide_at_most_two(make: Make) -> None:
    env = aws_env(make, LAMBDA, SECRETS)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    result = await env.dm.browse(AWS, "lambda memory")
    assert result.status == "ok"
    assert result.groups[0].hits[0].title == "Configuring Lambda function memory"
    assert env.urls() == [AWS_INDEX, LAMBDA + "toc-contents.json"]
    await env.dm.browse(AWS, "lambda memory")
    assert len(env.urls()) == 2


async def test_gcp_guide_costs_two_requests(make: Make) -> None:
    env = make()
    env.serve(GCP_DOCS, devsite_directory("run"))
    env.serve(RUN, fixture("gcp_run_docs_root.html"))
    env.serve(RUN_LEAF, fixture("gcp_run_docs_leaf.html"))
    result = await env.dm.browse(GCP, "run")
    assert result.status == "ok" and result.groups[0].hits
    assert env.urls() == [GCP_DOCS, RUN, RUN_LEAF]


async def test_learn_guide_with_404_toc_costs_one_request_and_is_never_routed_again(
    make: Make,
) -> None:
    env = make()
    env.serve(LEARN_BREAD, learn_directory(("storage", "Storage")))
    first = await env.dm.browse(LEARN, "storage")
    assert first.status == "unverified"
    assert env.urls() == [LEARN_BREAD, f"{LEARN_ROOT}storage/toc.json"]
    await env.dm.browse(LEARN, "storage")
    assert len(env.urls()) == 2
    assert env.store.route("storage", site=LEARN) == []


async def test_aws_cold_browse_with_crawl_delay(make: Make) -> None:
    env = aws_env(make, LAMBDA, robots={AWS: "User-agent: *\nCrawl-delay: 5\n"})
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    result = await env.dm.browse(AWS, "lambda")
    assert result.status == "ok"
    first, second = (when for _, _, when in env.world.sent)
    assert first == 0 and second >= 5


async def test_no_l2_request_without_page_check(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    await env.dm.browse(AWS, "lambda")
    assert LAMBDA + "sitemap.xml" not in env.urls()
    assert await env.dm.is_real(LAMBDA + "ghost.html") == "missing"
    assert LAMBDA + "sitemap.xml" in env.urls()


async def test_slow_guide_load_returns_unverified_within_budget(make: Make) -> None:
    env = aws_env(make, LAMBDA, config=MapConfig(load_budget_s=0.2))
    gate = asyncio.Event()

    async def slow(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200, content=aws_toc(*LAMBDA_PAGES))

    env.world.routes[LAMBDA + "toc-contents.json"] = slow
    started = time.monotonic()
    result = await env.dm.browse(AWS, "lambda")
    assert result.status == "unverified" and time.monotonic() - started < 0.5
    gate.set()
    await env.dm._loads[LAMBDA]
    assert (await env.dm.browse(AWS, "lambda")).status == "ok"


async def test_toc_recheck_respects_ttl_and_304(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    conditional: list[str | None] = []

    def toc(request: httpx.Request) -> httpx.Response:
        conditional.append(request.headers.get("if-none-match"))
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, content=aws_toc(*LAMBDA_PAGES), headers={"etag": '"v1"'})

    env.world.routes[LAMBDA + "toc-contents.json"] = toc
    await env.dm.browse(AWS, "lambda")
    env.clock.advance(23)
    await env.dm.browse(AWS, "lambda")
    assert conditional == [None]
    env.clock.advance(2)
    await env.dm.browse(AWS, "lambda")
    assert conditional == [None, '"v1"']
    state = env.store.guide_state(LAMBDA)
    assert state is not None
    assert state.toc_changed_at is None and state.toc_checked_at == env.clock.now


async def test_evicted_guide_reloads_on_next_touch(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    await env.dm.browse(AWS, "lambda")
    assert env.store.evict(0) == [LAMBDA]
    before = len(env.urls())
    result = await env.dm.browse(AWS, "lambda")
    assert result.status == "ok" and len(env.urls()) == before + 1
    state = env.store.guide_state(LAMBDA)
    assert state is not None and state.toc_changed_at is None and state.node_count == 2


async def test_gcp_recheck_uses_stored_leaf_and_recovers_from_404(make: Make) -> None:
    env = make(MapConfig(directory_ttl_hours=10_000))
    env.serve(GCP_DOCS, devsite_directory("run"))
    env.serve(RUN, fixture("gcp_run_docs_root.html"))
    env.serve(RUN_LEAF, fixture("gcp_run_docs_leaf.html"))
    await env.dm.browse(GCP, "run")
    start = len(env.urls())

    env.clock.advance(25)
    await env.dm.browse(GCP, "run")
    assert env.urls()[start:] == [RUN_LEAF]

    env.store.evict(0)
    await env.dm.browse(GCP, "run")
    assert env.urls()[start + 1 :] == [RUN_LEAF]

    new_leaf = RUN_LEAF + "-2"
    env.serve(
        RUN, fixture("gcp_run_docs_root.html").replace(b"what-is-cloud-run", b"what-is-cloud-run-2")
    )
    env.serve(new_leaf, fixture("gcp_run_docs_leaf.html"))
    env.serve(RUN_LEAF, status=404)
    env.clock.advance(25)
    mark = len(env.urls())
    await env.dm.browse(GCP, "run")
    assert env.urls()[mark:] == [RUN_LEAF, RUN, new_leaf]
    state = env.store.guide_state(RUN)
    assert state is not None and state.toc_url == new_leaf and state.toc_changed_at is None

    env.clock.advance(25)
    mark = len(env.urls())
    await env.dm.browse(GCP, "run")
    assert env.urls()[mark:] == [new_leaf]


async def test_transient_failure_returns_failed_and_retries_next_touch(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", status=500)
    await env.dm.ensure_directory(AWS)
    assert await env.dm.ensure_guide(LAMBDA, wait=True) == "failed"
    state = env.store.guide_state(LAMBDA)
    assert state is not None and state.toc_kind == "json" and not state.complete
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    assert await env.dm.ensure_guide(LAMBDA, wait=True) == "ready"


async def test_unparseable_toc_is_a_transient_failure(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", b"<html>maintenance</html>")
    await env.dm.ensure_directory(AWS)
    assert await env.dm.ensure_guide(LAMBDA, wait=True) == "failed"
    state = env.store.guide_state(LAMBDA)
    assert state is not None and state.toc_kind == "json"


async def test_zero_node_guide_becomes_none(make: Make) -> None:
    env = make()
    sql = f"https://{GCP}/sql/docs/"
    env.store.upsert_guides(
        [Guide(site=GCP, root=sql, name="Cloud SQL", tokens="cloud sql", seeded=True)]
    )
    env.serve(sql, nav_page("/sql/docs"))
    assert await env.dm.ensure_guide(sql, wait=True) == "none"
    state = env.store.guide_state(sql)
    assert state is not None and state.toc_kind == "none"
    count = len(env.urls())
    assert env.store.route("cloud sql", site=GCP) == []
    assert await env.dm.ensure_guide(sql) == "none" and len(env.urls()) == count


async def test_second_guide_cold_loads_in_background(make: Make) -> None:
    env = aws_env(make, LAMBDA, LAMBDA_API)
    pages = aws_toc(("a1", "Function alias"), ("a2", "Alias routing"))
    env.serve(LAMBDA + "toc-contents.json", pages)
    env.serve(LAMBDA_API + "toc-contents.json", pages)
    await env.dm.ensure_directory(AWS)
    top, second = (g.root for g in env.store.route("lambda alias", site=AWS))
    mark = len(env.urls())
    first = await env.dm.browse(AWS, "lambda alias")
    assert [g.base for g in first.groups] == [top]
    assert env.urls()[mark:] == [top + "toc-contents.json"]
    assert second in env.dm._loads
    await env.dm._loads[second]
    mark = len(env.urls())
    both = await env.dm.browse(AWS, "lambda alias")
    assert [g.base for g in both.groups] == [top, second] and len(env.urls()) == mark


async def test_directory_refresh_keeps_seeds(make: Make) -> None:
    seed = Guide(
        site=AWS,
        root=SECRETS,
        name="AWS Secrets Manager",
        tokens=guide_tokens(SECRETS, name="AWS Secrets Manager", aliases="rotation"),
        seeded=True,
    )
    listed = aws_env(make, SECRETS, seeds={AWS: [seed]})
    assert await listed.dm.ensure_directory(AWS) is True
    broken = make(seeds={AWS: [seed]})
    broken.serve(AWS_INDEX, status=500)
    assert await broken.dm.ensure_directory(AWS) is False
    for env in (listed, broken):
        assert [h.root for h in env.store.route("secrets rotation", site=AWS)] == [SECRETS]
        stored = env.store.guide_by_root(SECRETS)
        assert stored is not None and stored.seeded and "rotation" in stored.tokens


async def test_unrouted_query_searches_loaded_guides(make: Make) -> None:
    env = aws_env(make, LAMBDA, SECRETS)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(("paging", "Paging on-call responders")))
    env.serve(SECRETS + "toc-contents.json", aws_toc(("rotate", "Rotate a secret")))
    await env.dm.ensure_directory(AWS)
    for root in (LAMBDA, SECRETS):
        assert await env.dm.ensure_guide(root, wait=True) == "ready"
    query = "set up paging for on-call"
    assert env.store.route(query, site=AWS) == []
    mark = len(env.urls())
    result = await env.dm.browse(AWS, query)
    assert result.status == "ok" and "Paging on-call responders" in titles(result.groups)
    assert len(env.urls()) == mark


async def test_unrouted_query_without_loaded_guides_starts_seed_loads(make: Make) -> None:
    seeds = [
        Guide(site=AWS, root=LAMBDA, name="AWS Lambda", tokens="lambda", seeded=True, areas=("a",)),
        Guide(
            site=AWS, root=SECRETS, name="Secrets", tokens="secrets", seeded=True, areas=("a", "b")
        ),
    ]
    env = aws_env(make, LAMBDA, SECRETS, seeds={AWS: seeds})
    env.serve(SECRETS + "toc-contents.json", aws_toc(("rotate", "Rotate a secret")))
    result = await env.dm.browse(AWS, "zzz unknown words")
    assert result.status == "unverified"
    assert SECRETS in env.dm._loads


async def test_browse_caps_total_hits_across_two_guides(make: Make) -> None:
    env = aws_env(make, LAMBDA, LAMBDA_API)
    await env.dm.ensure_directory(AWS)
    top, second = (g.root for g in env.store.route("lambda alias", site=AWS))
    env.serve(top + "toc-contents.json", aws_toc(*((f"t{i}", f"Alias {i}") for i in range(3))))
    env.serve(second + "toc-contents.json", aws_toc(*((f"s{i}", f"Alias {i}") for i in range(20))))
    for root in (top, second):
        assert await env.dm.ensure_guide(root, wait=True) == "ready"
    result = await env.dm.browse(AWS, "lambda alias", limit=15)
    assert len(result.groups) == 2
    assert sum(len(g.hits) for g in result.groups) == 15


async def test_tree_mode_pages_children(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    children = [{"title": f"Child {i}", "href": f"c{i}.html"} for i in range(40)]
    toc = {"contents": [{"title": "Parent", "href": "parent.html", "contents": children}]}
    env.serve(LAMBDA + "toc-contents.json", json.dumps(toc))
    parent = LAMBDA + "parent.html"
    seen = []
    for offset, expected_more in ((0, 25), (15, 10), (30, 0)):
        result = await env.dm.browse(AWS, "", guide=LAMBDA, node=parent, offset=offset)
        seen.append((len(result.groups[0].hits), result.more))
        assert result.more == expected_more
    assert seen == [(15, 25), (15, 10), (10, 0)]


async def test_aclose_cancels_background_loads_and_prewarm(make: Make) -> None:
    seed = Guide(site=AWS, root=LAMBDA, name="Lambda", tokens="lambda", seeded=True, areas=("c",))
    env = aws_env(make, LAMBDA, config=MapConfig(load_budget_s=0.1), seeds={AWS: [seed]})
    gate = asyncio.Event()

    async def hang(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200)

    env.world.routes[LAMBDA + "toc-contents.json"] = hang
    assert (await env.dm.browse(AWS, "lambda")).status == "unverified"
    env.dm.start_prewarm(AWS, ["c"])
    await asyncio.sleep(0)
    tasks = [*env.dm._loads.values(), *env.dm._tasks]
    assert tasks
    await env.dm.aclose()
    assert all(task.done() for task in tasks)
    assert env.store.stats()["guides"] == 1
    await env.dm.aclose()


async def test_site_without_scope_uses_domain_scope(make: Make) -> None:
    env = make(scopes={}, robots={EXAMPLE: f"Sitemap: https://{EXAMPLE}/sitemap.xml\n"})
    child = f"https://{EXAMPLE}/docs/sitemap.xml"
    env.serve(f"https://{EXAMPLE}/sitemap.xml", sitemap_index(child))
    env.serve(child, urlset(f"https://{EXAMPLE}/docs/a/page-one", "https://other.test/x/page-two"))
    result = await env.dm.browse(EXAMPLE, "docs page")
    assert result.status == "ok"
    assert [n.url for n in env.store.iter_nodes(f"https://{EXAMPLE}/docs/") if n.url] == [
        f"https://{EXAMPLE}/docs/a/page-one"
    ]


def generic_env(make: Make, docs_lastmod: str | None = None) -> Env:
    env = make(scopes={}, robots={EXAMPLE: f"Sitemap: https://{EXAMPLE}/sitemap.xml\n"})
    serve_generic(env, docs_lastmod)
    return env


def serve_generic(env: Env, docs_lastmod: str | None) -> None:
    kids = ("docs", "blog", "ref")
    children = [
        (f"https://{EXAMPLE}/{k}/sitemap.xml", docs_lastmod or "2026-01-01")
        if k == "docs"
        else (f"https://{EXAMPLE}/{k}/sitemap.xml", "2026-01-01")
        for k in kids
    ]
    env.serve(f"https://{EXAMPLE}/sitemap.xml", sitemap_index(*children))
    for kid in kids:
        env.serve(
            f"https://{EXAMPLE}/{kid}/sitemap.xml",
            urlset(f"https://{EXAMPLE}/{kid}/guide/intro/setup-steps"),
        )


async def test_generic_directory_costs_one_index_request(make: Make) -> None:
    env = generic_env(make)
    assert await env.dm.ensure_directory(EXAMPLE) is True
    assert env.urls() == [f"https://{EXAMPLE}/sitemap.xml"]
    result = await env.dm.browse(EXAMPLE, "docs setup")
    assert len(env.urls()) == 2
    hit = result.groups[0].hits[0]
    assert hit.title == "Setup Steps" and hit.breadcrumbs == ("Guide", "Intro")


async def test_generic_guide_refetched_only_when_index_lastmod_changes(make: Make) -> None:
    env = generic_env(make)
    index, docs = f"https://{EXAMPLE}/sitemap.xml", f"https://{EXAMPLE}/docs/sitemap.xml"
    await env.dm.browse(EXAMPLE, "docs setup")
    env.clock.advance(48)
    mark = len(env.urls())
    await env.dm.browse(EXAMPLE, "docs setup")
    assert env.urls()[mark:] == [index]
    serve_generic(env, "2026-02-02")
    env.clock.advance(48)
    mark = len(env.urls())
    await env.dm.browse(EXAMPLE, "docs setup")
    assert env.urls()[mark:] == [index, docs]


async def test_results_never_off_site_or_other_locale(make: Make) -> None:
    env = make()
    env.serve(LEARN_BREAD, learn_directory(("azure-functions", "Functions")))
    items = [
        {"href": "overview", "toc_title": "Overview page"},
        {"href": "https://github.com/Azure/x", "toc_title": "Overview GitHub"},
        {"href": "/de-de/azure/azure-functions/overview-de", "toc_title": "Overview Deutsch"},
        {"href": "/ja_jp/azure/azure-functions/overview-ja", "toc_title": "Overview Japan"},
    ]
    env.serve(FUNCTIONS + "toc.json", json.dumps({"items": items}))
    result = await env.dm.browse(LEARN, "overview functions")
    urls = [h.url for g in result.groups for h in g.hits]
    assert urls == [FUNCTIONS + "overview"]


async def test_tree_mode_returns_one_level(make: Make) -> None:
    env = make()
    env.serve(LEARN_BREAD, learn_directory(("azure-functions", "Functions")))
    items = [
        {
            "toc_title": "Overview",
            "children": [
                {"href": "alpha", "toc_title": "Alpha"},
                {"href": "beta", "toc_title": "Beta"},
            ],
        },
        {"href": "top", "toc_title": "Top page", "children": [{"href": "kid", "toc_title": "Kid"}]},
    ]
    env.serve(FUNCTIONS + "toc.json", json.dumps({"items": items}))
    top = await env.dm.browse(LEARN, "", guide=FUNCTIONS)
    assert titles(top.groups) == ["Overview", "Top page"]
    assert all(h.has_children for h in top.groups[0].hits)
    heading = await env.dm.browse(LEARN, "", guide=FUNCTIONS, node=f"{FUNCTIONS}#h0")
    assert titles(heading.groups) == ["Alpha", "Beta"]


async def test_is_real_ladder_on_aws(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    env.serve(LAMBDA + "sitemap.xml", urlset(LAMBDA + "extra-page.html"))
    env.serve(LAMBDA + "ghost.html")
    env.serve(LAMBDA + "gone.html", status=404)
    env.serve(f"https://{AWS}/unknownguide/page.html")
    await env.dm.browse(AWS, "lambda")
    mark = len(env.urls())
    assert await env.dm.is_real(LAMBDA + "welcome.html") == "mapped"
    assert len(env.urls()) == mark
    assert await env.dm.is_real(LAMBDA + "extra-page.html") == "mapped"
    assert env.urls("HEAD") == []
    assert await env.dm.is_real(LAMBDA + "ghost.html") == "head_ok"
    assert await env.dm.is_real(LAMBDA + "gone.html") == "missing"
    mark = len(env.urls())
    assert await env.dm.is_real(f"https://{AWS}/unknownguide/page.html") == "head_ok"
    assert len(env.urls()) == mark + 1 and env.urls()[-1].endswith("unknownguide/page.html")
    mark = len(env.urls())
    assert await env.dm.is_real("https://example.org/x") == "unknown"
    assert len(env.urls()) == mark


async def test_is_real_resolves_unloaded_learn_guide_through_guide_for(make: Make) -> None:
    env = make()
    env.serve(LEARN_BREAD, learn_directory(("azure-functions", "Functions")))
    env.serve(FUNCTIONS + "toc.json", json.dumps({"items": [{"href": "x", "toc_title": "X"}]}))
    await env.dm.ensure_directory(LEARN)
    mark = len(env.urls())
    assert await env.dm.is_real(FUNCTIONS + "x") == "mapped"
    assert env.urls()[mark:] == [FUNCTIONS + "toc.json"]
    landing = LEARN_ROOT + "azure-functions"
    env.serve(landing)
    assert await env.dm.is_real(landing) == "head_ok"
    assert env.urls("HEAD") == [landing]


async def test_is_real_finds_gcp_node_outside_guide_root(make: Make) -> None:
    env = make()
    env.serve(GCP_DOCS, devsite_directory("monitoring"))
    env.serve(MONITORING, fixture("gcp_monitoring_leaf.html"))
    await env.dm.ensure_directory(GCP)
    assert await env.dm.ensure_guide(MONITORING, wait=True) == "ready"
    alert = next(
        n.url for n in env.store.iter_nodes(MONITORING) if "/monitoring/alerts/" in str(n.url)
    )
    mark = len(env.urls())
    assert await env.dm.is_real(str(alert)) == "mapped" and len(env.urls()) == mark


async def test_is_real_overrun_is_unknown(make: Make) -> None:
    env = aws_env(make, LAMBDA, config=MapConfig(load_budget_s=0.1))
    gate = asyncio.Event()

    async def hang(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200)

    env.world.routes[LAMBDA + "toc-contents.json"] = hang
    assert await env.dm.is_real(LAMBDA + "welcome.html") == "unknown"


async def test_is_real_l2_overrun_is_unknown_without_head(make: Make) -> None:
    env = aws_env(make, LAMBDA, config=MapConfig(load_budget_s=0.3))
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    gate = asyncio.Event()

    async def hang(_: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200)

    env.world.routes[LAMBDA + "sitemap.xml"] = hang
    assert await env.dm.is_real(LAMBDA + "ghost.html") == "unknown"
    assert not [u for u in env.urls() if u.endswith("ghost.html")]


async def test_ensure_pages_fetches_l2_once_per_ttl(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    env.serve(LAMBDA + "sitemap.xml", urlset(LAMBDA + "extra-page.html"))
    await env.dm.ensure_directory(AWS)
    assert await env.dm.ensure_pages(LAMBDA) is True
    assert await env.dm.ensure_pages(LAMBDA) is True
    assert env.urls().count(LAMBDA + "sitemap.xml") == 1
    env.clock.advance(24 * 8)
    await env.dm.ensure_pages(LAMBDA)
    assert env.urls().count(LAMBDA + "sitemap.xml") == 2


async def test_ensure_pages_touches_guide_and_evicts_keeping_it(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    env.serve(LAMBDA + "sitemap.xml", urlset(LAMBDA + "extra-page.html"))
    kept: list[Sequence[str]] = []
    original = env.dm.evict
    env.dm.evict = lambda keep=(): (kept.append(tuple(keep)), original(keep))[1]  # type: ignore[method-assign]
    await env.dm.ensure_directory(AWS)
    await env.dm.ensure_guide(LAMBDA, wait=True)
    kept.clear()
    env.clock.advance(1)
    assert await env.dm.ensure_pages(LAMBDA) is True
    assert kept == [(LAMBDA,)]
    rows = env.store._query("SELECT last_used_at FROM guides WHERE root = ?", (LAMBDA,))
    assert rows[0][0].startswith(env.clock.now.strftime("%Y-%m-%dT%H"))


async def test_failed_recheck_serves_stored_tree_and_reports_stale(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    fresh = await env.dm.browse(AWS, "lambda memory")
    assert fresh.status == "ok" and fresh.reason is None
    env.clock.advance(25)
    env.serve(LAMBDA + "toc-contents.json", status=500)
    result = await env.dm.browse(AWS, "lambda memory")
    assert result.status == "ok" and result.reason is not None
    assert result.reason.startswith("stale")
    assert titles(result.groups) == titles(fresh.groups)
    tree = await env.dm.browse(AWS, "", guide=LAMBDA)
    assert tree.status == "ok" and tree.reason is not None and tree.reason.startswith("stale")
    assert await env.dm.is_real(LAMBDA + "welcome.html") == "mapped"
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    assert (await env.dm.browse(AWS, "lambda memory")).reason is None


async def test_slow_recheck_serves_stored_tree_within_budget(make: Make) -> None:
    env = aws_env(make, LAMBDA, config=MapConfig(load_budget_s=0.2))
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    await env.dm.browse(AWS, "lambda memory")
    env.clock.advance(25)
    gate = asyncio.Event()

    async def slow(_request: httpx.Request) -> httpx.Response:
        await gate.wait()
        return httpx.Response(200, content=aws_toc(*LAMBDA_PAGES))

    env.world.routes[LAMBDA + "toc-contents.json"] = slow
    result = await env.dm.browse(AWS, "lambda memory")
    assert result.status == "ok" and result.reason is not None and result.reason.startswith("stale")
    assert titles(result.groups)
    gate.set()
    await env.dm._loads[LAMBDA]


async def test_nearest_never_fetches(make: Make) -> None:
    env = make()
    assert env.dm.nearest("lambda memory", site=AWS) is None
    assert env.urls() == []


async def test_nearest_returns_best_loaded_page(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    await env.dm.browse(AWS, "lambda")
    assert (
        env.dm.nearest("lambda function memory", site=AWS) == LAMBDA + "configuration-memory.html"
    )


async def test_guide_changed_at_reads_the_store_only(make: Make) -> None:
    env = aws_env(make, LAMBDA)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES))
    await env.dm.browse(AWS, "lambda")
    assert env.dm.guide_changed_at(LAMBDA + "welcome.html") is None
    env.clock.advance(25)
    env.serve(LAMBDA + "toc-contents.json", aws_toc(*LAMBDA_PAGES, ("new", "A new page")))
    await env.dm.browse(AWS, "lambda")
    assert env.dm.guide_changed_at(LAMBDA + "welcome.html") == env.clock.now


async def test_prewarm_never_raises_and_caps_guides(make: Make) -> None:
    roots = [f"https://{AWS}/svc{i}/latest/ug/" for i in range(6)]
    seeds = [
        Guide(site=AWS, root=r, name=f"Svc {i}", tokens=f"svc{i}", seeded=True, areas=("c",))
        for i, r in enumerate(roots)
    ]
    env = aws_env(make, *roots, config=MapConfig(prewarm_max_guides=3), seeds={AWS: seeds})
    for root in roots:
        env.serve(root + "toc-contents.json", aws_toc(("p", "Page")))
    await env.dm.prewarm(AWS, ["c", "other"])
    assert len([u for u in env.urls() if u.endswith("toc-contents.json")]) == 3

    class Boom(Exception):
        pass

    def explode(_: httpx.Request) -> httpx.Response:
        raise Boom

    broken = make(seeds={AWS: seeds})
    broken.world.routes[AWS_INDEX] = explode
    await broken.dm.prewarm(AWS, ["c"])


@pytest.fixture(scope="module")
def big_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[MapStore]:
    store = MapStore(tmp_path_factory.mktemp("big") / "map.sqlite")
    words = [f"word{i}" for i in range(60)]
    guides = [
        Guide(
            site=AWS,
            root=f"https://{AWS}/svc{i}/latest/ug/",
            name=f"Service {i} {words[i % 60]}",
            tokens=f"service{i} svc{i} {words[i % 60]}",
        )
        for i in range(200)
    ]
    store.replace_directory(AWS, guides, AWS_INDEX, "h", T0)
    for i, guide in enumerate(guides):
        nodes = [
            Node(
                url=f"{guide.root}p{n}.html",
                key=f"{guide.root}p{n}.html",
                title=f"{words[(i + n) % 60]} {words[(i * 3 + n) % 60]} topic {n}",
                breadcrumbs=("Root", words[n % 60]),
                ord=n,
            )
            for n in range(250)
        ]
        store.replace_guide_tree(
            guide.root, nodes, toc_hash=f"h{i}", toc_url=None, etag=None, last_modified=None, now=T0
        )
    yield store
    store.close()


async def test_search_p95_under_50ms(big_store: MapStore) -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise AssertionError("search must not fetch")

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    clock = Clock()
    clock.advance(1)
    dm = DocsMap(big_store, MapConfig(), client=client, clock=clock, scopes=SCOPES)
    samples: list[float] = []
    for i in range(50):
        query = f"service{i * 3} word{i} topic"
        started = time.perf_counter()
        result = await dm.browse(AWS, query)
        samples.append(time.perf_counter() - started)
        assert result.status == "ok" and result.groups
    await dm.aclose()
    await client.aclose()
    limit = 0.15 if sys.gettrace() or "coverage" in sys.modules else 0.05
    assert sorted(samples)[int(len(samples) * 0.95) - 1] < limit
