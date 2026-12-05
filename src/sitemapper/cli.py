from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from math import ceil
from pathlib import Path

import httpx

from sitemapper.build import BuildReport, build
from sitemapper.fetcher import Fetcher
from sitemapper.models import MapConfig, Node, RenderUnavailable, Scope
from sitemapper.store import MapStore
from sitemapper.urls import site_of

EXIT_PARTIAL = 3
EXIT_RENDER_UNAVAILABLE = 2
SECONDS_PER_MINUTE = 60
MAX_TREE_CHILDREN = 100_000


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


def _fetcher(config: MapConfig, client: httpx.AsyncClient) -> Fetcher:
    return Fetcher(config, client)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sitemapper", description="Map a documentation site.")
    commands = parser.add_subparsers(dest="command", required=True)

    def with_db(name: str, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--db", required=True, help="SQLite map file")
        return command

    build_cmd = with_db("map", "build or refresh the map of a site")
    build_cmd.add_argument("root")
    build_cmd.add_argument("--guide", action="append", default=[], metavar="URL")
    build_cmd.add_argument("--all", action="store_true", help="load every guide of the site")
    build_cmd.add_argument(
        "--mode", choices=["root_path", "domain", "subdomains"], default="root_path"
    )
    build_cmd.add_argument("--include", action="append", default=[], metavar="SUBSTR")
    build_cmd.add_argument("--exclude", action="append", default=[], metavar="SUBSTR")
    build_cmd.add_argument("--locale")
    build_cmd.add_argument("--crawl", action="store_true")
    build_cmd.add_argument("--render", action="store_true")
    build_cmd.add_argument("--dfs", action="store_true")
    build_cmd.add_argument("--max-pages", type=int)

    search = with_db("search", "search the loaded guides")
    search.add_argument("query")
    search.add_argument("--guide", metavar="URL")

    tree = with_db("tree", "list one level of a guide's tree")
    tree.add_argument("--guide", required=True, metavar="URL")
    tree.add_argument("--node", metavar="KEY")

    export = with_db("export", "dump the map")
    export.add_argument("--format", choices=["json", "md"], required=True)
    export.add_argument("--out", required=True)

    with_db("stats", "show map sizes")
    return parser


def _print_estimate(requests: int, seconds: float) -> None:
    minutes = max(1, ceil(seconds / SECONDS_PER_MINUTE))
    print(f"estimate: {requests} requests, ~{minutes} min", flush=True)


def _report(report: BuildReport, store: MapStore, site: str) -> int:
    print(f"mapped {report.guides} guides, {report.nodes} nodes, {report.requests} requests")
    if report.directory_only:
        total = sum(1 for _ in store.iter_guides(site))
        print(f"directory only: {total} guides; pass --guide URL or --all")
    for root in report.failed:
        print(f"failed: {root}", file=sys.stderr)
    for root in report.capped:
        print(f"capped: {root}", file=sys.stderr)
    return 0 if report.complete else EXIT_PARTIAL


async def _map(args: argparse.Namespace) -> int:
    config = MapConfig(
        crawl=args.crawl, render=args.render, max_pages=args.max_pages or MapConfig().max_pages
    )
    scope = Scope(
        root=args.root,
        mode=args.mode,
        include=tuple(args.include),
        exclude=tuple(args.exclude),
        locale=args.locale,
    )
    store = MapStore(Path(args.db))
    client = _client()
    try:
        report = await build(
            scope,
            store,
            config,
            client=client,
            fetcher=_fetcher(config, client),
            all_guides=args.all,
            guides=[g if g.endswith("/") else g + "/" for g in args.guide],
            strategy="dfs" if args.dfs else "bfs",
            on_estimate=_print_estimate,
        )
        if store.stats()["guides"] == 0:
            print("no guides were mapped", file=sys.stderr)
            return 1
        return _report(report, store, site_of(scope.root))
    except RenderUnavailable as exc:
        print(f"render unavailable; install with: {exc}", file=sys.stderr)
        return EXIT_RENDER_UNAVAILABLE
    finally:
        await client.aclose()
        store.close()


def _guide_root(store: MapStore, url: str) -> str | None:
    for candidate in (url, url if url.endswith("/") else url + "/"):
        if store.guide_by_root(candidate) is not None:
            return candidate
    return None


def _print_hit(title: str, breadcrumbs: Sequence[str], url: str | None) -> None:
    trail = " > ".join(breadcrumbs)
    print(f"{title}  {url or ''}" + (f"  [{trail}]" if trail else ""))


def _search(args: argparse.Namespace) -> int:
    store = MapStore(Path(args.db))
    try:
        if args.guide:
            root = _guide_root(store, args.guide)
            if root is None:
                print(f"unknown guide: {args.guide}", file=sys.stderr)
                return 1
            hits = store.search(args.query, guide_root=root)
        else:
            sites = dict.fromkeys(g.site for g in store.iter_guides())
            hits = [h for site in sites for _, h in store.search_site(args.query, site=site)]
        for hit in hits:
            _print_hit(hit.title, hit.breadcrumbs, hit.url)
        return 0
    finally:
        store.close()


def _tree(args: argparse.Namespace) -> int:
    store = MapStore(Path(args.db))
    try:
        root = _guide_root(store, args.guide)
        if root is None:
            print(f"unknown guide: {args.guide}", file=sys.stderr)
            return 1
        children, _ = store.children_of(root, args.node, limit=MAX_TREE_CHILDREN)
        for child in children:
            print(f"{'+' if child.has_children else ' '} {child.title}  {child.key}")
        return 0
    finally:
        store.close()


def _md_tree(nodes: Sequence[Node]) -> list[str]:
    keys = {n.key for n in nodes}
    children: dict[str | None, list[Node]] = {}
    for node in nodes:
        parent = node.parent_key if node.parent_key in keys else None
        children.setdefault(parent, []).append(node)
    lines: list[str] = []

    def emit(parent: str | None, depth: int) -> None:
        for node in children.get(parent, ()):
            title = node.title.replace("[", "\\[").replace("]", "\\]")
            label = f"[{title}]({node.url})" if node.url else title
            lines.append("  " * depth + f"- {label}")
            emit(node.key, depth + 1)

    emit(None, 0)
    return lines


def _md_lines(store: MapStore) -> list[str]:
    lines: list[str] = []
    for guide in store.iter_guides():
        nodes = list(store.iter_nodes(guide.root))
        if nodes:
            lines += [f"## {guide.name}", *_md_tree(nodes), ""]
    return lines


def _export(args: argparse.Namespace) -> int:
    store = MapStore(Path(args.db))
    try:
        if args.format == "json":
            guides = list(store.iter_guides())
            payload = {
                "guides": [g.model_dump(mode="json") for g in guides],
                "nodes": [
                    n.model_dump(mode="json") for g in guides for n in store.iter_nodes(g.root)
                ],
            }
            text = json.dumps(payload, indent=2)
        else:
            text = "\n".join(_md_lines(store)) + "\n"
        Path(args.out).write_text(text)
        return 0
    finally:
        store.close()


def _stats(args: argparse.Namespace) -> int:
    store = MapStore(Path(args.db))
    try:
        print(json.dumps(store.stats()))
        return 0
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "map":
        return asyncio.run(_map(args))
    handlers = {"search": _search, "tree": _tree, "export": _export, "stats": _stats}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
