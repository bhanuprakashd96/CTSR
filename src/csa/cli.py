"""The `csa` command line: source-map link checks, design versions, the org profile, document
import and purge, "what if" forks of a thread, and the `langgraph.json` the dev server reads."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from csa.config import Settings, load_settings
from csa.context import build_context
from csa.graph.build import build_graph, production_context
from csa.grounding.fetch import check_links
from csa.grounding.source_map import SourceMap, load_source_maps
from csa.grounding.tools import open_docs_map
from csa.memory.documents import DocumentRejected, import_document
from csa.memory.retention import purge_document, purge_expired
from csa.memory.store import NS, make_checkpointer, make_store
from csa.memory.versions import list_versions
from csa.program.model import ProgramProject
from csa.program.service import ProgramService
from csa.prompts import PromptRegistry
from csa.schemas.profile import load_profile
from csa.stages.intake import PROFILE_KEY
from csa.standards.conformance import impacted_by_standards
from sitemapper.build import build as build_docs_map
from sitemapper.fetcher import Fetcher
from sitemapper.models import MapConfig, RenderUnavailable
from sitemapper.store import MapStore

GRAPH_PATH = "./src/csa/graph/build.py:make_graph"
LANGGRAPH_JSON = "langgraph.json"
FORK_AS_NODE = "composer"
EXIT_DOCS_MAP_PARTIAL = 3
EXIT_RENDER_UNAVAILABLE = 2

CliHandler = Callable[[argparse.Namespace, Settings], Coroutine[Any, Any, int]]


def langgraph_config(settings: Settings) -> dict[str, Any]:
    """The dev-server config: the graph factory and the store's semantic index from config."""
    config: dict[str, Any] = {"dependencies": ["."], "graphs": {"csa": GRAPH_PATH}, "env": ".env"}
    if settings.models.embedding_model:
        config["store"] = {
            "index": {
                "embed": settings.models.embedding_model,
                "dims": settings.models.embedding_dims,
            }
        }
    return config


def parse_sets(pairs: Sequence[str]) -> dict[str, Any]:
    """`key=value` pairs; each value is parsed as YAML (`500`, `[a, b]`, `{k: v}`)."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects key=value, got {pair!r}")
        out[key.strip()] = yaml.safe_load(raw)
    return out


async def fork(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    thread: str,
    checkpoint: str,
    sets: Mapping[str, Any],
) -> str:
    """Copy the state at `checkpoint` of `thread` (with `sets` applied) onto a new thread and
    return its id. The original thread is untouched; the new one continues like any design."""
    source = await graph.aget_state(
        {"configurable": {"thread_id": thread, "checkpoint_id": checkpoint}}
    )
    if not source.values:
        raise ValueError(f"no state at checkpoint {checkpoint} of thread {thread}")
    new_thread = f"{thread}-fork-{uuid.uuid4().hex[:8]}"
    await graph.aupdate_state(
        {"configurable": {"thread_id": new_thread}},
        {**source.values, **sets},
        as_node=FORK_AS_NODE,
    )
    return new_thread


async def resume(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    thread: str,
    answer: Any = None,
) -> dict[str, Any]:
    """Resume an interrupted or failed thread from its last checkpoint."""
    config: RunnableConfig = {"configurable": {"thread_id": thread}}
    snapshot = await graph.aget_state(config)
    if not snapshot.values:
        raise ValueError(f"no state for thread {thread}")
    failed = snapshot.values.get("failed_stage")
    if failed:
        payload: Any = Command(goto=failed, update={"error": None, "failed_stage": None})
        return dict(await graph.ainvoke(payload, config))
    if snapshot.next:
        payload = Command(resume=answer) if answer is not None else None
        return dict(await graph.ainvoke(payload, config))
    raise ValueError(f"thread {thread} has no pending or failed stage to resume")


async def _emit_langgraph(args: argparse.Namespace, settings: Settings) -> int:
    Path(args.out).write_text(json.dumps(langgraph_config(settings), indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


async def _sources_check(args: argparse.Namespace, settings: Settings) -> int:
    maps = load_source_maps(settings.paths.sources_dir)
    clouds = [args.cloud] if args.cloud else sorted(maps)
    targets = [u for c in clouds for u in maps[c].link_targets()]
    async with httpx.AsyncClient(timeout=settings.resilience.tool_timeout_s) as client:
        from_map = await _resolve_from_map(targets, settings, maps, client) if args.use_map else []
        results = await check_links([u for u in targets if u not in from_map], client)
    results.update(dict.fromkeys(from_map, "ok"))
    broken = {url: status for url, status in results.items() if status != "ok"}
    for url, status in sorted(broken.items()):
        print(f"BROKEN {status} {url}")
    suffix = f" ({len(from_map)} from map)" if args.use_map else ""
    print(f"{len(results) - len(broken)}/{len(results)} links ok{suffix}")
    return 1 if broken else 0


async def _resolve_from_map(
    targets: Sequence[str],
    settings: Settings,
    maps: Mapping[str, SourceMap],
    client: httpx.AsyncClient,
) -> list[str]:
    """The targets the docs map vouches for (mapped, or one HEAD ok); the rest need a live check."""
    docs_map = open_docs_map(settings, maps, client)
    if docs_map is None:
        return []
    try:
        return [u for u in targets if await docs_map.is_real(u) in ("mapped", "head_ok")]
    finally:
        await docs_map.aclose()
        docs_map.store.close()


def _docs_client() -> httpx.AsyncClient:
    return httpx.AsyncClient()


def _docs_fetcher(config: MapConfig, client: httpx.AsyncClient) -> Fetcher:
    return Fetcher(config, client)


def _docs_map_progress(requests: int, seconds: float) -> None:
    print(f"estimate: {requests} requests, ~{max(1, round(seconds / 60))} min", flush=True)


async def _docs_map(args: argparse.Namespace, settings: Settings) -> int:
    cfg = load_source_maps(settings.paths.sources_dir)[args.cloud].docs_map
    if cfg is None:
        print(f"no docs_map block in the {args.cloud} source map", file=sys.stderr)
        return 1
    config = settings.grounding.docs_map.model_copy(
        update={"crawl": args.crawl or cfg.crawl, "render": args.render or cfg.render}
    )
    guides = [g if g.endswith("/") else g + "/" for g in args.guide] or [s.root for s in cfg.seeds]
    store = MapStore(Path(settings.paths.docs_map))
    client = _docs_client()
    try:
        report = await build_docs_map(
            cfg.scope(),
            store,
            config,
            client=client,
            fetcher=_docs_fetcher(config, client),
            all_guides=args.all,
            guides=guides,
            on_estimate=_docs_map_progress,
            seeds={cfg.site: cfg.guides()},
        )
    except RenderUnavailable as err:
        print(f"render unavailable; install with: {err}", file=sys.stderr)
        return EXIT_RENDER_UNAVAILABLE
    finally:
        await client.aclose()
        store.close()
    print(f"mapped {report.guides} guides, {report.nodes} nodes, {report.requests} requests")
    for root in report.failed:
        print(f"failed: {root}", file=sys.stderr)
    return 0 if report.complete else EXIT_DOCS_MAP_PARTIAL


async def _versions(args: argparse.Namespace, settings: Settings) -> int:
    store = make_store(settings)
    for v in await list_versions(store, settings.org_id, args.project):
        print(f"v{v.version} {v.status} {v.created_at:%Y-%m-%d %H:%M} {v.package_path}")
        print(f"    {v.change_summary}")
    for project, controls in await impacted_by_standards(store, settings.org_id):
        if project == args.project:
            print(f"impacted by standards change: {', '.join(controls)}")
    return 0


async def _profile_set(args: argparse.Namespace, settings: Settings) -> int:
    profile = load_profile(args.org)
    await make_store(settings).aput(
        NS.profile(settings.org_id), PROFILE_KEY, profile.model_dump(mode="json"), index=False
    )
    print(f"profile set for org {settings.org_id}")
    return 0


async def _import(args: argparse.Namespace, settings: Settings) -> int:
    store = make_store(settings)
    ctx = build_context(settings, prompts=PromptRegistry())
    org = args.org or settings.org_id
    rejected = 0
    for raw in args.files:
        path = Path(raw)
        try:
            insights = await import_document(
                store, org_id=org, project_id=args.project, path=path, scope=args.scope, ctx=ctx
            )
        except DocumentRejected as err:
            print(f"REJECTED {err}")
            rejected += 1
            continue
        print(f"{path.name}: {len(insights)} insight(s)")
        for i in insights:
            where = f" @ {i.location}" if i.location else ""
            who = f" ({i.raised_by})" if i.raised_by else ""
            print(f'  [{i.kind}]{who} {i.text} -- "{i.quote}"{where}')
    return 1 if rejected else 0


async def _purge(args: argparse.Namespace, settings: Settings) -> int:
    store = make_store(settings)
    removed = (
        await purge_document(store, args.doc)
        if args.doc
        else await purge_expired(store, datetime.now(UTC))
    )
    print(f"purged {removed} chunk(s)")
    return 0


async def _fork(args: argparse.Namespace, settings: Settings) -> int:
    saver = await make_checkpointer(settings)
    try:
        graph = build_graph(build_context(settings), checkpointer=saver, store=None)
        print(await fork(graph, args.thread, args.checkpoint, parse_sets(args.set)))
    finally:
        conn = getattr(saver, "conn", None)
        if conn is not None:
            await conn.close()
    return 0


async def _resume(args: argparse.Namespace, settings: Settings) -> int:
    saver = await make_checkpointer(settings)
    store = make_store(settings)
    try:
        ctx = await production_context(settings)
        graph = build_graph(ctx, checkpointer=saver, store=store)
        answer = json.loads(args.answer) if args.answer else None
        result = await resume(graph, args.thread, answer=answer)
    finally:
        conn = getattr(saver, "conn", None)
        if conn is not None:
            await conn.close()
    print(f"resumed {args.thread}: status={result.get('status', 'ok')}")
    return 0


async def _program_create(args: argparse.Namespace, settings: Settings) -> int:
    program = await ProgramService(settings.org_id).create(
        make_store(settings), args.goal, program_id=args.id
    )
    print(program.id)
    return 0


async def _program_show(args: argparse.Namespace, settings: Settings) -> int:
    program = await ProgramService(settings.org_id).get(make_store(settings), args.program)
    if program is None:
        print(f"no program {args.program}")
        return 1
    print(f"Program {program.id}: {program.goal}")
    for p in program.projects:
        version = f" v{p.latest_version}" if p.latest_version else ""
        after = f" (depends on {', '.join(p.depends_on)})" if p.depends_on else ""
        print(f"  {p.project_id} {p.title}: {p.status}{version}{after}")
    for d in program.shared_decisions:
        print(f"  shared {d.id}: {d.record.chosen} (owner {d.owner_project_id})")
    for i in program.interfaces:
        print(f"  interface {i.id}: {i.provider_project_id} -> {i.consumer_project_id}: "
              f"{i.description}")  # fmt: skip
    return 0


async def _program_add_project(args: argparse.Namespace, settings: Settings) -> int:
    project = ProgramProject(
        project_id=args.project_id or str(uuid.uuid4()),
        title=args.title,
        scope=args.scope or args.title,
        depends_on=args.depends_on,
    )
    try:
        await ProgramService(settings.org_id).add_project(
            make_store(settings), args.program, project
        )
    except KeyError as err:
        print(err.args[0])
        return 1
    print(project.project_id)
    return 0


async def _program_remove_project(args: argparse.Namespace, settings: Settings) -> int:
    try:
        flags = await ProgramService(settings.org_id).remove_project(
            make_store(settings), args.program, args.project
        )
    except KeyError as err:
        print(err.args[0])
        return 1
    print(f"removed {args.project}")
    for project_id, reason in flags:
        print(f"impacted {project_id}: {reason}")
    return 0


def _program_parser(groups: Any) -> None:
    program = groups.add_parser("program", help="programs of related projects").add_subparsers(
        dest="command", required=True
    )
    create = program.add_parser("create", help="create an empty program")
    create.add_argument("--goal", required=True)
    create.add_argument("--id", help="program id (default: generated)")
    create.set_defaults(run=_program_create)
    show = program.add_parser("show", help="projects, shared decisions and interfaces")
    show.add_argument("--program", required=True)
    show.set_defaults(run=_program_show)
    add = program.add_parser("add-project", help="add or replace a project of the program")
    add.add_argument("--program", required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--scope")
    add.add_argument("--project-id")
    add.add_argument("--depends-on", action="append", default=[], metavar="PROJECT_ID")
    add.set_defaults(run=_program_add_project)
    remove = program.add_parser("remove-project", help="remove a project and flag its consumers")
    remove.add_argument("--program", required=True)
    remove.add_argument("--project", required=True)
    remove.set_defaults(run=_program_remove_project)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="csa")
    groups = parser.add_subparsers(dest="group", required=True)

    config = groups.add_parser("config").add_subparsers(dest="command", required=True)
    emit = config.add_parser("emit-langgraph", help="write langgraph.json from config")
    emit.add_argument("--out", default=LANGGRAPH_JSON)
    emit.set_defaults(run=_emit_langgraph)

    sources = groups.add_parser("sources").add_subparsers(dest="command", required=True)
    check = sources.add_parser("check", help="link-check the official source maps")
    check.add_argument("--cloud", choices=["gcp", "aws", "azure"])
    check.add_argument("--use-map", action="store_true", help="resolve links through the docs map")
    check.set_defaults(run=_sources_check)

    docs = groups.add_parser("docs").add_subparsers(dest="command", required=True)
    mapper = docs.add_parser("map", help="build the lazy official-docs map for a cloud")
    mapper.add_argument("--cloud", required=True, choices=["gcp", "aws", "azure"])
    mapper.add_argument("--guide", action="append", default=[], metavar="URL")
    mapper.add_argument("--all", action="store_true", help="load every guide of the site")
    mapper.add_argument("--crawl", action="store_true")
    mapper.add_argument("--render", action="store_true")
    mapper.set_defaults(run=_docs_map)

    versions = groups.add_parser("versions", help="list a project's design versions")
    versions.add_argument("--project", required=True)
    versions.set_defaults(run=_versions)

    profile = groups.add_parser("profile").add_subparsers(dest="command", required=True)
    put = profile.add_parser("set", help="store the organisation profile from a YAML/JSON file")
    put.add_argument("--org", required=True, metavar="FILE")
    put.set_defaults(run=_profile_set)

    ingest = groups.add_parser("import", help="import documents into the project's memory")
    ingest.add_argument("--org", help="organisation id (default: the configured org)")
    ingest.add_argument("--project", required=True)
    ingest.add_argument("--scope", choices=["org", "project"], default="project")
    ingest.add_argument("files", nargs="+", metavar="FILES")
    ingest.set_defaults(run=_import)

    purge = groups.add_parser("purge", help="delete imported documents and their index entries")
    which = purge.add_mutually_exclusive_group(required=True)
    which.add_argument("--expired", action="store_true", help="documents past their retention")
    which.add_argument("--doc", metavar="ID", help="one document by id")
    purge.set_defaults(run=_purge)

    branch = groups.add_parser("fork", help="'what if' variant of a thread from a checkpoint")
    branch.add_argument("--thread", required=True)
    branch.add_argument("--checkpoint", required=True)
    branch.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    branch.set_defaults(run=_fork)

    res = groups.add_parser("resume", help="resume a failed or interrupted thread")
    res.add_argument("--thread", required=True)
    res.add_argument("--answer", help="optional JSON resume payload for an interrupted gate")
    res.set_defaults(run=_resume)

    _program_parser(groups)

    ui = groups.add_parser("ui", help="launch the dedicated Architect Studio web UI")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=3000)
    ui.add_argument("--langgraph-url", default="http://127.0.0.1:2024")
    ui.add_argument("--open", action="store_true", help="open browser automatically")
    ui.set_defaults(run=_ui)
    return parser


async def _ui(args: argparse.Namespace, settings: Settings) -> int:
    import webbrowser

    import uvicorn

    from csa.ui.server import create_app

    app = create_app(settings, langgraph_url=args.langgraph_url)
    url = f"http://{args.host}:{args.port}/"
    print(f"CTSR Architect Studio running at {url} (LangGraph: {args.langgraph_url})", flush=True)
    if args.open:
        webbrowser.open(url)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()
    return 0


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    if settings is None:
        _load_dotenv()
    args = _parser().parse_args(argv)
    run: CliHandler = args.run
    return asyncio.run(run(args, settings or load_settings()))


if __name__ == "__main__":
    sys.exit(main())
