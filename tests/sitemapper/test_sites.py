from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import httpx
import pytest

from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, MapConfig, Node, Scope, SitemapEntry
from sitemapper.sites import (
    AwsAdapter,
    DevsiteAdapter,
    GenericAdapter,
    LearnAdapter,
    adapter_for,
    guide_tokens,
    nodes_from_entries,
    path_hierarchy,
    toc_hash,
)

FIXTURES = Path(__file__).parent / "fixtures"
LEARN_ROOT = "https://learn.microsoft.com/en-us/azure/"
RUN_ROOT = "https://docs.cloud.google.com/run/docs/"
AWS_SCOPE = Scope(root="https://docs.aws.amazon.com/", mode="domain", locale="en-us")
LEARN_SCOPE = Scope(root=LEARN_ROOT, locale="en-us", exclude=("/azure/templates/",))
GCP_SCOPE = Scope(root="https://docs.cloud.google.com/", mode="domain")


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def guide(root: str, name: str = "G") -> Guide:
    return Guide(site=root.split("/")[2], root=root, name=name, tokens=name.lower())


def fetcher_for(routes: Mapping[str, bytes]) -> tuple[Fetcher, list[str]]:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="")
        seen.append(str(request.url))
        body = routes.get(str(request.url))
        return httpx.Response(404) if body is None else httpx.Response(200, content=body)

    async def no_sleep(_: float) -> None:
        return None

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Fetcher(MapConfig(), client, sleep=no_sleep), seen


def urls(nodes: list[Node]) -> list[str]:
    return [n.url for n in nodes if n.url]


def by_title(nodes: list[Node], title: str) -> Node:
    return next(n for n in nodes if n.title == title)


# ---- AWS


async def test_aws_directory_drops_locales_and_site_map() -> None:
    index = "https://docs.aws.amazon.com/sitemap_index.xml"
    fetcher, _ = fetcher_for({index: fixture("aws_sitemap_index.xml")})
    url, guides = await AwsAdapter().directory(AWS_SCOPE, fetcher)
    assert url == index
    assert [g.root for g in guides] == [
        "https://docs.aws.amazon.com/lambda/latest/dg/",
        "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/",
        "https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/",
    ]
    assert [g.name for g in guides] == ["Lambda", "AWS EC2", "Amazon RDS"]


def test_aws_directory_tokens_split_acronyms() -> None:
    ec2 = guide_tokens("https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/").split()
    assert {"aws", "ec2", "user", "guide"} <= set(ec2)
    sqs_root = "https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/"
    sqs = set(guide_tokens(sqs_root).split())
    assert {"simple", "queue", "service", "sqs", "developer"} <= sqs
    rds = set(guide_tokens("https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/").split())
    assert "rds" in rds
    assert "latest" not in ec2 and "latest" not in rds
    s3 = set(guide_tokens("https://docs.aws.amazon.com/AmazonS3/latest/userguide/").split())
    assert {"amazon", "s3", "userguide"} <= s3
    cache = set(guide_tokens("https://docs.aws.amazon.com/AmazonElastiCache/x/").split())
    assert {"amazon", "elasti", "cache"} <= cache


def test_guide_tokens_join_name_aliases_areas_and_drop_versions() -> None:
    tokens = guide_tokens(
        "https://example.test/svc/2012-04-23/",
        name="Secrets Manager",
        aliases="secrets rotation",
        areas=("secrets_management",),
    ).split()
    assert {"secrets", "manager", "rotation", "management", "svc"} <= set(tokens)
    assert "2012" not in tokens


def test_aws_toc_gives_titles_and_ancestor_breadcrumbs() -> None:
    root = "https://docs.aws.amazon.com/lambda/latest/dg/"
    nodes = AwsAdapter().parse_toc(
        guide(root), fixture("aws_toc-contents.json"), root + "toc-contents.json", AWS_SCOPE
    )
    core = by_title(nodes, "Core concepts")
    assert core.breadcrumbs == ("Event Functions",)
    assert core.parent_key == root + "lambda-functions-chapter.html"
    assert core.url == root + "concepts-basics.html"
    running = by_title(nodes, "Running code")
    assert running.breadcrumbs == ("Event Functions", "Core concepts")
    assert running.parent_key == core.key
    assert [n.ord for n in nodes] == list(range(len(nodes)))


def test_aws_adapter_urls() -> None:
    g = guide("https://docs.aws.amazon.com/lambda/latest/dg/")
    adapter = AwsAdapter()
    assert adapter.toc_url(g) == "https://docs.aws.amazon.com/lambda/latest/dg/toc-contents.json"
    assert adapter.l2_url(g) == "https://docs.aws.amazon.com/lambda/latest/dg/sitemap.xml"
    assert adapter.toc_followup(g, b"{}", "x") is None
    assert adapter.toc_kind == "json"


# ---- Learn


async def test_learn_directory_from_bread_toc() -> None:
    bread = "https://learn.microsoft.com/en-us/azure/bread/toc.json"
    fetcher, seen = fetcher_for({bread: fixture("learn_bread_toc.json")})
    url, guides = await LearnAdapter().directory(LEARN_SCOPE, fetcher)
    assert url == bread
    functions = next(g for g in guides if g.name == "Functions")
    assert functions.root == "https://learn.microsoft.com/en-us/azure/azure-functions/"
    assert LEARN_ROOT not in {g.root for g in guides}
    assert LEARN_ROOT + "templates/" not in {g.root for g in guides}
    assert seen == [bread]


def learn_nodes() -> list[Node]:
    root = LEARN_ROOT + "azure-functions/"
    return LearnAdapter().parse_toc(
        guide(root), fixture("learn_functions_toc.json"), root + "toc.json", LEARN_SCOPE
    )


def test_learn_toc_dotdot_and_toc_query_stripped() -> None:
    nodes = learn_nodes()
    assert LEARN_ROOT + "x" in urls(nodes)
    assert not any("toc=" in u or "bc=" in u for u in urls(nodes))
    durable = by_title(nodes, "Durable Functions")
    assert durable.url == LEARN_ROOT + "durable-task/durable-functions/durable-functions-overview"


def test_learn_toc_localeless_azure_path() -> None:
    assert LEARN_ROOT + "azure-monitor/overview" in urls(learn_nodes())


def test_learn_toc_keeps_view_query() -> None:
    assert LEARN_ROOT + "azure-functions/functions-view?view=azure-python" in urls(learn_nodes())


def test_learn_toc_headings_are_keyed_nodes_never_hits() -> None:
    nodes = learn_nodes()
    overview = by_title(nodes, "Overview")
    assert overview.url is None
    assert overview.key == f"{LEARN_ROOT}azure-functions/#h{overview.ord}"
    child = by_title(nodes, "Functions overview")
    assert child.parent_key == overview.key
    assert child.breadcrumbs == ("Overview",)


def test_learn_toc_drops_external_and_training() -> None:
    nodes = learn_nodes()
    joined = " ".join(urls(nodes))
    assert "github.com" not in joined and "/training/" not in joined
    assert "/de-de/" not in joined


def test_learn_toc_redirect_resolves_against_final_url() -> None:
    root = LEARN_ROOT + "azure-sql/"
    body = json.dumps({"items": [{"href": "./x", "toc_title": "X"}]}).encode()
    nodes = LearnAdapter().parse_toc(
        guide(root), body, root + "toc.json?view=azuresql", LEARN_SCOPE
    )
    assert urls(nodes) == [LEARN_ROOT + "azure-sql/x"]


def test_learn_adapter_urls() -> None:
    g = guide(LEARN_ROOT + "azure-functions/")
    adapter = LearnAdapter()
    assert adapter.toc_url(g) == LEARN_ROOT + "azure-functions/toc.json"
    assert adapter.toc_followup(g, b"", "x") is None
    assert adapter.l2_url(g) is None


# ---- Devsite


async def test_gcp_directory_from_docs_page() -> None:
    fetcher, _ = fetcher_for(
        {"https://docs.cloud.google.com/docs": fixture("gcp_docs_directory.html")}
    )
    scope = Scope(
        root="https://docs.cloud.google.com/",
        mode="domain",
        exclude=("/java/docs/reference/", "/sdk/gcloud/reference/"),
    )
    _, guides = await DevsiteAdapter().directory(scope, fetcher)
    roots = {g.root for g in guides}
    assert "https://docs.cloud.google.com/run/docs/" in roots
    assert "https://docs.cloud.google.com/bigquery/docs/" in roots
    assert not any("reference" in r for r in roots)
    assert len(guides) > 100


def devsite_guide(root: str = RUN_ROOT) -> Guide:
    return guide(root, "Cloud Run")


def run_leaf() -> list[Node]:
    return DevsiteAdapter().parse_toc(
        devsite_guide(),
        fixture("gcp_run_docs_leaf.html"),
        RUN_ROOT + "overview/what-is-cloud-run",
        GCP_SCOPE,
    )


def test_devsite_toc_followup_picks_guides_tab() -> None:
    followup = DevsiteAdapter().toc_followup(
        devsite_guide(), fixture("gcp_run_docs_root.html"), "https://docs.cloud.google.com/run/docs"
    )
    assert followup == "https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run"


def test_devsite_root_with_full_nav_needs_no_followup() -> None:
    root = "https://docs.cloud.google.com/gemini-enterprise-agent-platform/"
    g = guide(root, "Agent Platform")
    body = fixture("gcp_agent_platform_root.html")
    adapter = DevsiteAdapter()
    assert adapter.toc_followup(g, body, root.rstrip("/")) is None
    nodes = adapter.parse_toc(g, body, root.rstrip("/"), GCP_SCOPE)
    assert len(urls(nodes)) >= 20


def nav_page(*links: str, tabs: str = "") -> bytes:
    items = "".join(
        f'<li class="devsite-nav-item"><a href="{h}" class="devsite-nav-title">'
        f'<span class="devsite-nav-text">{h}</span></a></li>'
        for h in links
    )
    html = f'{tabs}<nav class="devsite-book-nav"><ul class="devsite-nav-list">{items}</ul></nav>'
    return html.encode()


def test_devsite_root_without_tab_bar_falls_back_to_book_nav() -> None:
    root = "https://docs.cloud.google.com/x/docs/"
    g = guide(root)
    adapter = DevsiteAdapter()
    body = nav_page("/x/docs", "/x/docs/intro", "/x/docs/more")
    assert adapter.toc_followup(g, body, root.rstrip("/")) == root + "intro"
    assert adapter.toc_followup(g, nav_page("/x/docs"), root.rstrip("/")) is None


def test_devsite_root_with_only_its_tab_link_parses_to_zero_nodes() -> None:
    root = "https://docs.cloud.google.com/sql/docs/"
    g = guide(root)
    body = nav_page("/sql/docs")
    adapter = DevsiteAdapter()
    assert adapter.toc_followup(g, body, root.rstrip("/")) is None
    assert urls(adapter.parse_toc(g, body, root.rstrip("/"), GCP_SCOPE)) == []


def test_devsite_leaf_nav_has_at_least_50_nodes() -> None:
    found = set(urls(run_leaf()))
    assert len([u for u in found if "/run/" in u]) >= 50
    for dropped in ("docs", "docs/apis", "docs/samples", "docs/resources"):
        assert f"https://docs.cloud.google.com/run/{dropped}" not in found


def test_devsite_tree_keeps_sibling_prefixes() -> None:
    root = "https://docs.cloud.google.com/monitoring/docs/"
    nodes = DevsiteAdapter().parse_toc(
        guide(root),
        fixture("gcp_monitoring_leaf.html"),
        root + "monitoring-overview",
        GCP_SCOPE,
    )
    found = urls(nodes)
    assert any("/monitoring/alerts/" in u for u in found)
    assert any("/monitoring/agent/" in u for u in found)
    assert len(found) >= 150


def test_devsite_nav_headings_become_breadcrumbs() -> None:
    nodes = run_leaf()
    node = by_title(nodes, "Deploy a container")
    assert node.breadcrumbs == (
        "Get started",
        "Deploy workloads to Cloud Run",
        "Deploy a sample web service",
    )
    heading = by_title(nodes, "Deploy a sample web service")
    assert heading.url is None
    assert heading.key == f"{RUN_ROOT}#h{heading.ord}"
    assert node.parent_key == heading.key


def test_devsite_nav_ignores_product_switcher() -> None:
    adapter = DevsiteAdapter()
    root_nodes = adapter.parse_toc(
        devsite_guide(), fixture("gcp_run_docs_root.html"), RUN_ROOT.rstrip("/"), GCP_SCOPE
    )
    for nodes in (root_nodes, run_leaf()):
        for url in urls(nodes):
            assert url.startswith("https://docs.cloud.google.com/run/")
    assert not any(n.title in {"More", "Documentation", "Console"} for n in run_leaf())


def test_devsite_noise_does_not_change_toc_hash() -> None:
    html = fixture("gcp_run_docs_leaf.html").decode()
    noisy = html.replace('userCountry="IN"', 'userCountry="DE" data-x="1"')
    assert noisy != html
    adapter = DevsiteAdapter()
    base = RUN_ROOT + "overview/what-is-cloud-run"
    a = adapter.parse_toc(devsite_guide(), html.encode(), base, GCP_SCOPE)
    b = adapter.parse_toc(devsite_guide(), noisy.encode(), base, GCP_SCOPE)
    assert toc_hash(a) == toc_hash(b)


def test_toc_hash_changes_when_a_node_is_added() -> None:
    nodes = run_leaf()
    extra = Node(url="https://docs.cloud.google.com/run/docs/new", key="k", title="New")
    assert toc_hash(nodes) != toc_hash([*nodes, extra])
    assert toc_hash(nodes) == toc_hash(list(reversed(nodes)))


def test_devsite_adapter_urls() -> None:
    g = devsite_guide()
    adapter = DevsiteAdapter()
    assert adapter.toc_url(g) == RUN_ROOT
    assert adapter.l2_url(g) is None
    assert adapter.toc_kind == "devsite"


# ---- Generic


async def test_generic_directory_groups_children_sharing_a_root() -> None:
    ns = "http://www.sitemaps.org/schemas/sitemap/0.9"
    index = (
        f'<sitemapindex xmlns="{ns}">'
        "<sitemap><loc>https://example.test/sitemap-0.xml</loc><lastmod>a</lastmod></sitemap>"
        "<sitemap><loc>https://example.test/sitemap-1.xml</loc><lastmod>b</lastmod></sitemap>"
        "<sitemap><loc>https://example.test/blog/sitemap.xml</loc></sitemap>"
        "</sitemapindex>"
    ).encode()
    fetcher, seen = fetcher_for({"https://example.test/sitemap.xml": index})
    scope = Scope(root="https://example.test/", mode="domain")
    url, guides = await GenericAdapter().directory(scope, fetcher)
    assert url == "https://example.test/sitemap.xml"
    top = next(g for g in guides if g.root == "https://example.test/")
    assert top.sitemaps == (
        "https://example.test/sitemap-0.xml",
        "https://example.test/sitemap-1.xml",
    )
    assert top.index_lastmod == "a|b"
    blog = next(g for g in guides if g.root == "https://example.test/blog/")
    assert blog.index_lastmod is None and blog.name == "Blog"
    assert GenericAdapter().toc_url(top) == top.sitemaps[0]
    assert all("sitemap-" not in s for s in seen)


def entries(*locs: str) -> list[SitemapEntry]:
    return [SitemapEntry(loc=loc, lastmod=None) for loc in locs]


def test_generic_nodes_from_entries_have_titles_and_hierarchy() -> None:
    root = "https://example.test/guide/"
    g = guide(root)
    nodes = nodes_from_entries(
        g,
        entries(
            root + "getting-started/install-cli.html",
            root + "getting-started/intro.html",
            root + "other.html",
        ),
        Scope(root=root),
    )
    install = by_title(nodes, "Install Cli")
    assert install.breadcrumbs == ("Getting Started",)
    heading = by_title(nodes, "Getting Started")
    assert heading.url is None and heading.key == f"{root}#h{heading.ord}"
    assert install.parent_key == heading.key
    assert by_title(nodes, "Intro").parent_key == heading.key
    assert by_title(nodes, "Other").parent_key is None
    assert install.source == "toc"


def test_generic_nodes_attach_to_directory_pages_and_skip_duplicates_and_off_scope() -> None:
    root = "https://example.test/guide/"
    nodes = nodes_from_entries(
        guide(root),
        entries(
            root + "setup/child",
            root + "setup",
            root + "setup/child",
            "https://other.test/guide/x",
        ),
        Scope(root=root),
    )
    assert len(nodes) == 2
    child = by_title(nodes, "Child")
    assert child.parent_key == "https://example.test/guide/setup"


def test_sitemap_source_nodes_are_flat_with_lastmod() -> None:
    root = "https://docs.aws.amazon.com/lambda/latest/dg/"
    from datetime import UTC, datetime

    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    nodes = nodes_from_entries(
        guide(root),
        [SitemapEntry(loc=root + "a/b-c.html", lastmod=stamp)],
        AWS_SCOPE,
        source="sitemap",
    )
    assert len(nodes) == 1
    assert nodes[0].parent_key is None and nodes[0].source == "sitemap"
    assert nodes[0].title == "B C" and nodes[0].lastmod == stamp
    assert nodes[0].breadcrumbs == ("A",)


def test_path_fallback_drops_structural_segments() -> None:
    url = "https://docs.aws.amazon.com/lambda/latest/dg/foo-bar.html"
    assert path_hierarchy([url], "https://docs.aws.amazon.com/") == {url: ("Lambda",)}


def test_adapter_for_picks_by_host() -> None:
    assert isinstance(adapter_for("docs.aws.amazon.com"), AwsAdapter)
    assert isinstance(adapter_for("learn.microsoft.com"), LearnAdapter)
    for host in ("docs.cloud.google.com", "cloud.google.com", "firebase.google.com"):
        assert isinstance(adapter_for(host), DevsiteAdapter)
    generic = adapter_for("example.test")
    assert isinstance(generic, GenericAdapter) and generic.toc_kind == "sitemap"


@pytest.mark.parametrize("body", [b"not json", b"[]", b"{}"])
def test_json_adapters_tolerate_bad_bodies(body: bytes) -> None:
    root = LEARN_ROOT + "x/"
    assert LearnAdapter().parse_toc(guide(root), body, root + "toc.json", LEARN_SCOPE) == []
    assert AwsAdapter().parse_toc(guide(root), body, root + "toc.json", AWS_SCOPE) == []
