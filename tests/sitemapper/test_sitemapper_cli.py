from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from sitemapper import build as build_module
from sitemapper import cli
from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, MapConfig, Node, RenderUnavailable
from sitemapper.store import MapStore
from tests.sitemapper.test_docsmap import (
    AWS,
    AWS_INDEX,
    EXAMPLE,
    LAMBDA,
    T0,
    FakeTime,
    World,
    aws_directory,
    aws_toc,
    sitemap_index,
    urlset,
)

EXAMPLE_INDEX = f"https://{EXAMPLE}/sitemap.xml"
DOCS = f"https://{EXAMPLE}/docs/"


class Cli:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ft = FakeTime()
        self.world = World(self.ft, {EXAMPLE: f"Sitemap: {EXAMPLE_INDEX}\n"})
        self.db = tmp_path / "map.sqlite"
        self.tmp_path = tmp_path
        monkeypatch.setattr(
            cli, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(self.world))
        )
        monkeypatch.setattr(
            cli,
            "_fetcher",
            lambda config, client: Fetcher(
                config, client, clock=self.ft.clock, sleep=self.ft.sleep
            ),
        )

    def run(self, *args: str) -> int:
        return cli.main([*args])

    def map(self, root: str, *args: str) -> int:
        return self.run("map", root, "--db", str(self.db), *args)

    def serve_docs(self, *, failing: str | None = None) -> None:
        names = ("guide", "api")
        children = [(f"https://{EXAMPLE}/docs/{n}/sitemap.xml", "2026-01-01") for n in names]
        self.world.serve(EXAMPLE_INDEX, sitemap_index(*children))
        for name, (url, _) in zip(names, children, strict=True):
            bad = name == failing
            pages = (
                f"https://{EXAMPLE}/docs/{name}/intro/setup-steps",
                f"https://{EXAMPLE}/docs/{name}/intro/install",
            )
            self.world.serve(url, b"" if bad else urlset(*pages), 500 if bad else 200)

    def export(self, fmt: str) -> str:
        out = self.tmp_path / f"out.{fmt}"
        assert self.run("export", "--db", str(self.db), "--format", fmt, "--out", str(out)) == 0
        return out.read_text()


@pytest.fixture
def tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    return Cli(tmp_path, monkeypatch)


def test_generic_site_default_map_has_titles_and_hierarchy(tool: Cli) -> None:
    tool.serve_docs()
    assert tool.map(DOCS) == 0
    data = json.loads(tool.export("json"))
    guide = [n for n in data["nodes"] if n["key"].startswith(f"{DOCS}guide/")]
    by_title = {n["title"]: n for n in guide if n["url"]}
    heading = next(n for n in guide if n["title"] == "Intro" and n["url"] is None)
    assert by_title["Setup Steps"]["parent_key"] == heading["key"]
    assert by_title["Setup Steps"]["breadcrumbs"] == ["Intro"]
    assert {g["name"] for g in data["guides"]} == {"Guide", "Api"}


def test_map_cloud_guide_root_loads_that_guide(tool: Cli) -> None:
    other = f"https://{AWS}/secretsmanager/latest/userguide/"
    tool.world.serve(AWS_INDEX, aws_directory(LAMBDA, other))
    tool.world.serve(LAMBDA + "toc-contents.json", aws_toc(("welcome", "What is Lambda")))
    assert tool.map(LAMBDA) == 0
    assert tool.world.urls() == [AWS_INDEX, LAMBDA + "toc-contents.json"]
    assert json.loads(tool.export("json"))["nodes"][0]["title"] == "What is Lambda"


def test_map_cloud_site_root_is_directory_only(
    tool: Cli, capsys: pytest.CaptureFixture[str]
) -> None:
    tool.world.serve(AWS_INDEX, aws_directory(LAMBDA))
    assert tool.map(f"https://{AWS}/") == 0
    assert tool.world.urls() == [AWS_INDEX]
    assert "directory only: 1 guides; pass --guide URL or --all" in capsys.readouterr().out


def test_all_prints_estimate_with_crawl_delay(
    tool: Cli, capsys: pytest.CaptureFixture[str]
) -> None:
    tool.world.robots[AWS] = "User-agent: *\nCrawl-delay: 5\n"
    roots = [f"https://{AWS}/svc{i}/latest/userguide/" for i in range(6)]
    tool.world.serve(AWS_INDEX, aws_directory(*roots))
    printed: list[str] = []
    for root in roots:
        tool.world.serve(root + "sitemap.xml", urlset(root + "a.html"))
        tool.world.serve(root + "toc-contents.json", aws_toc(("a", "A")))
        inner = tool.world.routes[root + "toc-contents.json"]

        def watch(
            request: httpx.Request, inner: Callable[..., httpx.Response] = inner
        ) -> httpx.Response:
            printed.append(capsys.readouterr().out)
            return inner(request)

        tool.world.routes[root + "toc-contents.json"] = watch
    assert tool.map(f"https://{AWS}/", "--all") == 0
    assert "estimate: 12 requests, ~1 min" in printed[0]
    assert tool.world.urls()[0] == AWS_INDEX


def test_one_guide_500_exits_3_then_retries_only_that_guide(tool: Cli) -> None:
    tool.serve_docs(failing="api")
    assert tool.map(DOCS) == 3
    tool.world.sent.clear()
    tool.serve_docs()
    assert tool.map(DOCS) == 0
    assert tool.world.urls() == [EXAMPLE_INDEX, f"https://{EXAMPLE}/docs/api/sitemap.xml"]


def test_empty_store_exits_1(tool: Cli) -> None:
    assert tool.map(DOCS) == 1


def test_render_unavailable_exits_2(tool: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    class Missing:
        def __init__(self, config: MapConfig) -> None: ...

        async def __aenter__(self) -> Missing:
            raise RenderUnavailable("uv sync --extra render")

        async def __aexit__(self, *exc: object) -> None: ...

    monkeypatch.setattr(build_module, "PlaywrightRenderer", Missing)
    tool.serve_docs()
    assert tool.map(DOCS, "--crawl", "--render") == 2


def test_crawl_flags_reach_the_crawler(tool: Cli) -> None:
    tool.serve_docs()
    tool.world.routes[DOCS] = lambda _r: httpx.Response(
        200, text="<html><title>Home</title></html>", headers={"content-type": "text/html"}
    )
    assert tool.map(DOCS, "--crawl", "--dfs", "--max-pages", "5") == 0
    assert DOCS in tool.world.urls("GET")


def test_search_tree_and_stats(tool: Cli, capsys: pytest.CaptureFixture[str]) -> None:
    tool.serve_docs()
    tool.map(DOCS)
    capsys.readouterr()
    guide = f"https://{EXAMPLE}/docs/guide/"
    assert tool.run("search", "setup", "--db", str(tool.db)) == 0
    assert "Setup Steps" in capsys.readouterr().out
    assert tool.run("search", "setup", "--db", str(tool.db), "--guide", guide) == 0
    assert "Setup Steps" in capsys.readouterr().out
    assert tool.run("search", "setup", "--db", str(tool.db), "--guide", "https://nope.test/") == 1
    capsys.readouterr()
    assert tool.run("tree", "--db", str(tool.db), "--guide", guide) == 0
    top = capsys.readouterr().out
    assert "Intro" in top and "Setup Steps" not in top
    exported = json.loads(tool.export("json"))["nodes"]
    key = next(n["key"] for n in exported if n["title"] == "Intro" and n["key"].startswith(guide))
    assert tool.run("tree", "--db", str(tool.db), "--guide", guide, "--node", key) == 0
    assert "Setup Steps" in capsys.readouterr().out
    assert tool.run("stats", "--db", str(tool.db)) == 0
    assert json.loads(capsys.readouterr().out)["loaded_guides"] == 2


def test_export_json_roundtrips_and_md_nests(tool: Cli) -> None:
    store = MapStore(tool.db)
    root = "https://docs.test/g/"
    store.upsert_guides([Guide(site="docs.test", root=root, name="G [x]", tokens="g")])
    nodes = [
        Node(url=None, key=f"{root}#h0", title="Part", ord=0),
        Node(
            url=f"{root}a", key=f"{root}a", title="A [one]", parent_key=f"{root}#h0",
            breadcrumbs=("Part",), depth=1, ord=1,
        ),
        Node(url=f"{root}b", key=f"{root}b", title="B", ord=2),
    ]  # fmt: skip
    store.replace_guide_tree(
        root, nodes, toc_hash="h", toc_url=None, etag=None, last_modified=None, now=T0
    )
    store.close()
    data = json.loads(tool.export("json"))
    assert [Node.model_validate(n) for n in data["nodes"]] == nodes
    assert data["guides"][0]["root"] == root
    md = tool.export("md").splitlines()
    assert "- Part" in md
    assert r"  - [A \[one\]](https://docs.test/g/a)" in md
    assert "- [B](https://docs.test/g/b)" in md


def test_help_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0
    assert "map" in capsys.readouterr().out
