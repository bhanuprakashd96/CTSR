import asyncio
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sitemapper.models import Guide, Node
from sitemapper.store import MapStore

T0 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
SITE = "docs.aws.amazon.com"
LAMBDA = f"https://{SITE}/lambda/latest/dg/"
LAMBDA_API = f"https://{SITE}/lambda/latest/api/"
SECRETS = f"https://{SITE}/secretsmanager/latest/userguide/"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MapStore]:
    opened = MapStore(tmp_path / "map.sqlite")
    yield opened
    opened.close()


def guide(root: str, *, name: str | None = None, tokens: str = "", **kw: object) -> Guide:
    return Guide(
        site=SITE,
        root=root,
        name=name or root.split("/")[3],
        tokens=tokens or root.split("/")[3],
        **kw,  # type: ignore[arg-type]
    )


def node(
    root: str,
    slug: str,
    title: str,
    *,
    parent: str | None = None,
    ord_: int = 0,
    source: str = "toc",
    crumbs: tuple[str, ...] = (),
    lastmod: datetime | None = None,
) -> Node:
    return Node(
        url=f"{root}{slug}.html",
        key=f"{root}{slug}.html".rstrip("/"),
        title=title,
        breadcrumbs=crumbs,
        parent_key=parent,
        ord=ord_,
        lastmod=lastmod,
        source=source,  # type: ignore[arg-type]
    )


def seed(store: MapStore, *guides: Guide) -> None:
    store.replace_directory(SITE, list(guides), f"https://{SITE}/sitemap_index.xml", "d1", T0)


def load(
    store: MapStore, root: str, nodes: list[Node], *, hash_: str = "h1", now: datetime = T0
) -> bool:
    return store.replace_guide_tree(
        root, nodes, toc_hash=hash_, toc_url=f"{root}toc-contents.json", etag=None,
        last_modified=None, now=now,
    )  # fmt: skip


def hit_titles(store: MapStore, query: str, root: str) -> list[str]:
    return [h.title for h in store.search(query, guide_root=root)]


def test_replace_guide_tree_is_atomic_and_dedups_fts(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    nodes = [node(LAMBDA, "a", "Alpha page"), node(LAMBDA, "b", "Beta page", ord_=1)]
    load(store, LAMBDA, nodes)
    load(store, LAMBDA, nodes, hash_="h2")
    assert len(store.search("page", guide_root=LAMBDA)) == 2
    load(store, LAMBDA, nodes[:1], hash_="h3")
    assert hit_titles(store, "page", LAMBDA) == ["Alpha page"]


def test_unchanged_hash_writes_nothing(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    nodes = [node(LAMBDA, "a", "Alpha")]
    assert load(store, LAMBDA, nodes) is True
    later = T0 + timedelta(hours=1)
    assert load(store, LAMBDA, nodes, now=later) is False
    state = store.guide_state(LAMBDA)
    assert state is not None
    assert state.toc_checked_at == later and state.toc_changed_at is None
    assert state.node_count == 1
    moved = store.replace_guide_tree(
        LAMBDA, nodes, toc_hash="h1", toc_url="https://x.test/moved.json", etag="e",
        last_modified="lm", now=later,
    )  # fmt: skip
    state = store.guide_state(LAMBDA)
    assert moved is False and state is not None
    assert state.toc_url == "https://x.test/moved.json"
    assert (state.toc_etag, state.toc_last_modified) == ("e", "lm")


def test_first_load_leaves_toc_changed_at_null_and_change_sets_it(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    load(store, LAMBDA, [node(LAMBDA, "a", "Alpha")])
    state = store.guide_state(LAMBDA)
    assert state is not None and state.toc_changed_at is None and state.complete
    later = T0 + timedelta(days=1)
    load(store, LAMBDA, [node(LAMBDA, "b", "Beta")], hash_="h2", now=later)
    state = store.guide_state(LAMBDA)
    assert state is not None and state.toc_changed_at == later


def test_toc_change_keeps_l2_pages_and_resets_l2_at(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    load(store, LAMBDA, [node(LAMBDA, "a", "Alpha")])
    p = node(LAMBDA, "p", "p page", source="sitemap")
    q = node(LAMBDA, "q", "q page", source="sitemap")
    assert store.merge_l2(LAMBDA, [p, q], T0) == 2
    load(store, LAMBDA, [node(LAMBDA, "q", "Q from toc")], hash_="h2")
    found = store.find(p.key)
    assert found is not None and found[1].title == "p page"
    assert [n.source for n in store.iter_nodes(LAMBDA) if n.key == q.key] == ["toc"]
    assert hit_titles(store, "q", LAMBDA) == ["Q from toc"]
    state = store.guide_state(LAMBDA)
    assert state is not None and state.l2_at is None


def test_crawl_title_never_overwrites_toc_title(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    toc = node(LAMBDA, "m", "Configure memory")
    load(store, LAMBDA, [toc])
    crawled = toc.model_copy(update={"title": "Memory | AWS", "source": "crawl"})
    store.upsert_crawl_node(LAMBDA, crawled, etag="e1", last_modified="lm1")
    assert hit_titles(store, "memory", LAMBDA) == ["Configure memory"]
    assert store.node_validators(toc.key) == ("e1", "lm1")
    assert store.node_validators("https://nope.test/x") == (None, None)


def test_removed_sitemap_url_is_deleted_on_l2_remerge(store: MapStore) -> None:
    seed(store, guide(LAMBDA), guide(SECRETS))
    load(store, LAMBDA, [node(LAMBDA, "t", "Toc page")])
    load(store, SECRETS, [node(SECRETS, "s", "Secret page")])
    a = node(LAMBDA, "a", "Apple", source="sitemap")
    b = node(LAMBDA, "b", "Banana", source="sitemap")
    store.merge_l2(LAMBDA, [a, b], T0)
    store.merge_l2(LAMBDA, [a], T0)
    assert store.find(b.key) is None
    assert hit_titles(store, "banana", LAMBDA) == []
    assert hit_titles(store, "toc", LAMBDA) == ["Toc page"]
    assert hit_titles(store, "secret", SECRETS) == ["Secret page"]


def test_l2_merge_keeps_toc_titles_and_removes_retired_sitemap_pages(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    toc = node(LAMBDA, "m", "Configure memory")
    load(store, LAMBDA, [toc])
    stamp = datetime(2026, 11, 1, tzinfo=UTC)
    page = toc.model_copy(update={"title": "raw slug", "source": "sitemap", "lastmod": stamp})
    store.merge_l2(LAMBDA, [page], T0)
    kept = next(n for n in store.iter_nodes(LAMBDA) if n.key == toc.key)
    assert (kept.title, kept.source, kept.lastmod) == ("Configure memory", "toc", stamp)
    state = store.guide_state(LAMBDA)
    assert state is not None and state.l2_at == T0


def test_directory_refresh_keeps_seed_tokens(store: MapStore) -> None:
    seeded = guide(
        SECRETS,
        name="AWS Secrets Manager",
        tokens="aws secrets manager rotation secretsmanager",
        seeded=True,
        areas=("security",),
    )
    seed(store, seeded)
    plain = guide(SECRETS, name="Secretsmanager", tokens="secretsmanager", index_lastmod="2026-12")
    seed(store, plain)
    got = store.guide_by_root(SECRETS)
    assert got is not None
    assert (got.name, got.tokens, got.areas, got.seeded) == (
        seeded.name, seeded.tokens, seeded.areas, True,
    )  # fmt: skip
    assert got.index_lastmod == "2026-12"
    assert [h.root for h in store.route("rotation", site=SITE)] == [SECRETS]


def test_generic_guide_sitemaps_roundtrip(store: MapStore) -> None:
    g = Guide(
        site="x.test",
        root="https://x.test/",
        name="x",
        tokens="x",
        sitemaps=("https://x.test/sitemap-0.xml", "https://x.test/sitemap-1.xml"),
        index_lastmod="a|b",
    )
    store.replace_directory("x.test", [g], "https://x.test/sitemap.xml", "d", T0)
    assert store.guide_by_root("https://x.test/") == g
    assert list(store.iter_guides("x.test")) == [g]
    assert list(store.iter_guides("other.test")) == []


def test_heading_nodes_are_parents_not_hits(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    heading = Node(url=None, key=f"{LAMBDA}#h0", title="Getting started", ord=0, breadcrumbs=())
    kids = [
        node(LAMBDA, "k1", "Kid one", parent=heading.key, ord_=0, crumbs=("Getting started",)),
        node(LAMBDA, "k2", "Kid two", parent=heading.key, ord_=1, crumbs=("Getting started",)),
    ]
    load(store, LAMBDA, [heading, *kids])
    page, total = store.children_of(LAMBDA, heading.key)
    assert [h.title for h in page] == ["Kid one", "Kid two"] and total == 2
    roots, _ = store.children_of(LAMBDA, None)
    assert roots[0].url is None and roots[0].has_children
    assert sorted(hit_titles(store, "getting started", LAMBDA)) == ["Kid one", "Kid two"]


def test_search_ranks_title_over_url_and_ors_terms(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    nodes = [
        node(LAMBDA, "limits", "Lambda quotas", ord_=0),
        node(LAMBDA, "memory", "Configure Lambda function memory", ord_=1),
        node(LAMBDA, "memory-size-limit", "Other topic", ord_=2),
    ]
    load(store, LAMBDA, nodes)
    got = hit_titles(store, "configure lambda memory size limit", LAMBDA)
    assert got and got[0] == "Configure Lambda function memory"
    assert store.search("!!!", guide_root=LAMBDA) == []


def test_route_prefers_seeded_guide_and_skips_toc_none(store: MapStore) -> None:
    storage = f"https://{SITE}/storage/"
    blobs = f"https://{SITE}/storage/blobs/"
    seed(
        store,
        guide(LAMBDA, name="AWS Lambda", tokens="aws lambda functions", seeded=True),
        guide(LAMBDA_API, name="Lambda API", tokens="lambda api reference"),
        guide(storage, name="Storage", tokens="storage"),
        guide(blobs, name="Blob storage", tokens="storage blobs"),
    )
    store.set_toc_kind(storage, "none")
    hits = store.route("lambda", site=SITE)
    assert [h.root for h in hits] == [LAMBDA, LAMBDA_API]
    assert [h.root for h in store.route("storage", site=SITE)] == [blobs]


def test_route_puts_seeded_guides_before_stronger_unseeded_matches(store: MapStore) -> None:
    advisor = f"https://{SITE}/startupadvisor/latest/userguide/"
    lambda_tokens = "aws lambda serverless function compute model scale capacity latency dg"
    seed(
        store,
        guide(LAMBDA, name="AWS Lambda", tokens=lambda_tokens, seeded=True),
        guide(advisor, name="Startupadvisor", tokens="startupadvisor userguide"),
        *(
            guide(f"https://{SITE}/lambda{i}/latest/api/", name="Lambda API", tokens="lambda api")
            for i in range(20)
        ),
    )
    query = "Lambda provisioned concurrency to avoid cold starts"
    assert store.route(query, site=SITE)[0].root == LAMBDA


def test_route_ors_prefix_terms_and_uses_aliases(store: MapStore) -> None:
    ec2 = f"https://{SITE}/AWSEC2/latest/UserGuide/"
    gw = f"https://{SITE}/apigateway/latest/developerguide/"
    seed(
        store,
        guide(
            SECRETS,
            tokens="aws secrets manager secrets rotation secretsmanager userguide",
            seeded=True,
        ),
        guide(
            ec2,
            name="AWSEC2",
            tokens="amazon ec2 ec2 compute instance aws ec2 user guide",
            seeded=True,
        ),  # fmt: skip
        guide(gw, name="apigateway", tokens="apigateway api"),
    )
    assert store.route("rotate secrets manager secret", site=SITE)[0].root == SECRETS
    assert [h.root for h in store.route("api throttling", site=SITE)] == [gw]
    assert store.route("ec2 instance", site=SITE)[0].root == ec2
    assert store.route("zzz qqq", site=SITE) == []
    assert store.route("lambda", site="other.test") == []


def test_search_site_covers_loaded_guides_only(store: MapStore) -> None:
    other = f"https://{SITE}/other/latest/guide/"
    cold = f"https://{SITE}/cold/latest/guide/"
    seed(store, guide(LAMBDA, seeded=True), guide(other), guide(cold))
    load(store, LAMBDA, [node(LAMBDA, "a", "Throttling basics")])
    load(store, other, [node(other, "a", "Throttling basics")])
    store.replace_directory(SITE, [guide(cold)], "u", "d2", T0)
    got = store.search_site("throttling", site=SITE)
    assert [root for root, _ in got] == [LAMBDA, other]
    assert all(h.title == "Throttling basics" for _, h in got)


def test_children_of_pages(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    parent = Node(url=None, key=f"{LAMBDA}#h0", title="Parent")
    kids = [node(LAMBDA, f"c{i:02d}", f"Child {i}", parent=parent.key, ord_=i) for i in range(40)]
    load(store, LAMBDA, [parent, *kids])
    first, total = store.children_of(LAMBDA, parent.key)
    second, _ = store.children_of(LAMBDA, parent.key, offset=15)
    assert total == 40 and len(first) == 15 and len(second) == 15
    assert [h.title for h in first + second] == [f"Child {i}" for i in range(30)]


def test_eviction_keeps_directory_and_drops_lru_guide(store: MapStore) -> None:
    roots = [f"https://{SITE}/g{i}/latest/guide/" for i in range(3)]
    seed(store, *(guide(r) for r in roots))
    for i, root in enumerate(roots):
        nodes = [node(root, f"p{n}", f"Topic {n} " + "word " * 20, ord_=n) for n in range(2000)]
        load(store, root, nodes)
        store.touch(root, T0 + timedelta(minutes=i))
    sizes = store.stats()["size_bytes"]
    cap = int(sizes * 0.75)
    assert store.evict(cap) == [roots[0]]
    states = [store.guide_state(r) for r in roots]
    assert all(s is not None for s in states)
    assert [s.complete for s in states if s] == [False, True, True]
    assert [s.node_count for s in states if s] == [0, 2000, 2000]
    assert [s.toc_hash for s in states if s] == ["h1"] * 3
    assert len(list(store.iter_guides(SITE))) == 3
    load(store, roots[0], [node(roots[0], "p0", "Topic", ord_=0)])
    tight = int(store.stats()["size_bytes"] * 0.7)
    assert store.evict(tight, keep=(roots[0],)) == [roots[1]]


def test_index_lastmod_change_marks_guide_incomplete(store: MapStore) -> None:
    g = guide(LAMBDA, index_lastmod="2026-01-01")
    seed(store, g)
    load(store, LAMBDA, [node(LAMBDA, "a", "Alpha")])
    seed(store, g)
    state = store.guide_state(LAMBDA)
    assert state is not None and state.complete
    seed(store, g.model_copy(update={"index_lastmod": "2026-02-01"}))
    state = store.guide_state(LAMBDA)
    assert state is not None and not state.complete and state.index_lastmod == "2026-02-01"


def test_robots_cache_roundtrip(store: MapStore) -> None:
    assert store.robots_get("a.test") is None
    store.robots_put("a.test", "User-agent: *", T0)
    store.robots_put("a.test", "User-agent: x", T0 + timedelta(hours=1))
    assert store.robots_get("a.test") == ("User-agent: x", T0 + timedelta(hours=1))


def test_l2_merge_is_atomic(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    a = node(LAMBDA, "a", "Apple", source="sitemap")
    store.merge_l2(LAMBDA, [a], T0)
    with pytest.raises(AttributeError):
        store.merge_l2(
            LAMBDA, [node(LAMBDA, "b", "Banana", source="sitemap"), None], T0 + timedelta(1)
        )  # type: ignore[list-item]
    assert store.find(f"{LAMBDA}b.html") is None
    assert hit_titles(store, "banana", LAMBDA) == []
    state = store.guide_state(LAMBDA)
    assert state is not None and state.l2_at == T0


def test_crawl_writes_roundtrip(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    page = node(LAMBDA, "c", "Crawled", source="crawl")
    store.upsert_crawl_node(LAMBDA, page, etag="e", last_modified=None)
    store.put_alias("https://x.test/old", page.key)
    found = store.find("https://x.test/old")
    assert found is not None and found[0] == LAMBDA and found[1].title == "Crawled"
    store.put_links(page.key, ["https://a.test/1", "https://a.test/2"])
    store.put_links(page.key, ["https://a.test/3"])
    assert store.links_of(page.key) == ["https://a.test/3"]
    assert store.node_validators(page.key) == ("e", None)


def test_iter_guides_and_nodes(store: MapStore) -> None:
    seed(store, guide(LAMBDA), guide(SECRETS))
    load(store, LAMBDA, [node(LAMBDA, "a", "A"), node(LAMBDA, "b", "B", ord_=1)])
    assert {g.root for g in store.iter_guides()} == {LAMBDA, SECRETS}
    assert [n.title for n in store.iter_nodes(LAMBDA)] == ["A", "B"]
    assert store.guide_for(f"{LAMBDA}anything/deeper") is not None
    landing = store.guide_for(LAMBDA.rstrip("/"))
    assert landing is not None and landing.root == LAMBDA
    assert store.guide_for("https://other.test/x") is None


def test_guide_for_prefers_longest_root(store: MapStore) -> None:
    outer = f"https://{SITE}/storage/"
    inner = f"https://{SITE}/storage/blobs/"
    seed(store, guide(outer), guide(inner))
    got = store.guide_for(f"{inner}page.html")
    assert got is not None and got.root == inner


def test_store_usable_from_worker_thread(store: MapStore) -> None:
    seed(store, guide(LAMBDA))
    load(store, LAMBDA, [node(LAMBDA, "a", "Alpha")])
    got = asyncio.run(asyncio.to_thread(store.search, "alpha", guide_root=LAMBDA))
    assert [h.title for h in got] == ["Alpha"]


def test_upsert_guides_does_not_mark_directory_read(store: MapStore) -> None:
    store.upsert_guides([guide(LAMBDA, seeded=True)])
    assert store.directory_at(SITE) is None
    assert store.guide_by_root(LAMBDA) is not None
    seed(store, guide(SECRETS))
    assert store.directory_at(SITE) == T0


def test_loaded_roots_lists_complete_guides_of_the_site(store: MapStore) -> None:
    seed(store, guide(LAMBDA), guide(SECRETS))
    assert store.loaded_roots(SITE) == []
    load(store, SECRETS, [node(SECRETS, "a", "Alpha")])
    assert store.loaded_roots(SITE) == [SECRETS]
    assert store.loaded_roots("other.test") == []


def test_question_filler_words_never_route_or_match(store: MapStore) -> None:
    mainframe = f"https://{SITE}/mainframe/latest/guide/"
    seed(
        store,
        guide(LAMBDA, name="AWS Lambda", tokens="aws lambda functions", seeded=True),
        guide(mainframe, name="Mainframe assessment", tokens="mainframe assessment tool"),
    )
    load(
        store,
        LAMBDA,
        [
            node(LAMBDA, "timeout", "Configure Lambda function timeout", ord_=0),
            node(LAMBDA, "other", "A guide to how it is done", ord_=1),
        ],
    )
    question = "How long can a function run before it is cut off?"
    assert store.route(question, site=SITE)[0].root == LAMBDA
    assert [h.root for h in store.route(question, site=SITE)] == [LAMBDA]
    assert hit_titles(store, question, LAMBDA) == ["Configure Lambda function timeout"]
    assert store.route("how is it a the", site=SITE) == []


def test_search_and_route_match_word_forms(store: MapStore) -> None:
    seed(store, guide(LAMBDA, name="AWS Lambda", tokens="aws lambda functions", seeded=True))
    load(store, LAMBDA, [node(LAMBDA, "t", "Terminate a running function", ord_=0)])
    assert hit_titles(store, "functions terminated", LAMBDA) == ["Terminate a running function"]
    assert [h.root for h in store.route("a lambda function", site=SITE)] == [LAMBDA]


def test_cache_from_an_older_schema_is_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE guides(id INTEGER PRIMARY KEY, root TEXT)")
    old.execute("INSERT INTO guides VALUES(1, 'stale')")
    old.commit()
    old.close()
    store = MapStore(path)
    try:
        assert list(store.iter_guides()) == []
        seed(store, guide(LAMBDA, tokens="lambda"))
        assert len(list(store.iter_guides())) == 1
    finally:
        store.close()
