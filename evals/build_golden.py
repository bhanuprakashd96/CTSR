"""Builds the golden set from the Google Cloud Architecture Center (spec section 15).

An eval-builder agent (role `eval_builder`, docs MCP and official-page tools) picks reference
architectures, reverse-derives the business requirement each one solves and keeps the published
design as the reference answer. Run live with `CSA_LIVE=1`:

    uv run python -m evals.build_golden --count 15
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlsplit

from langgraph.graph import END, START, StateGraph

from csa.cloud.profiles import tools_for
from csa.config import load_settings
from csa.context import RunContext
from csa.graph.build import production_context
from csa.memory.store import make_store
from csa.runtime.runner import MalformedModelOutput
from csa.schemas.base import Frozen
from csa.schemas.brief import ComplexityClass

ROLE = "eval_builder"
ARCHITECTURE_HOST = "cloud.google.com"
ARCHITECTURE_PATH = "/architecture/"
DEFAULT_COUNT = 15
DEFAULT_OUT = Path(__file__).parent / "golden.json"
CANDIDATE_OVERSAMPLE = 2
MIX_REQUIRED: tuple[ComplexityClass, ...] = ("simple", "complex")


class GoldenCase(Frozen):
    requirement: str
    complexity: ComplexityClass
    reference_url: str
    reference_services: list[str]
    reference_failure_modes: list[str]


class Candidates(Frozen):
    urls: list[str]


class GoldenSetIncomplete(Exception):
    """The agent could not produce the requested number of cases or the required complexity mix."""


def architecture_url(url: str) -> str | None:
    """The page URL without query or fragment when it is an Architecture Center page, else None."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") + "/"
    on_site = parts.scheme == "https" and parts.hostname == ARCHITECTURE_HOST
    if not on_site or not path.startswith(ARCHITECTURE_PATH) or path == ARCHITECTURE_PATH:
        return None
    return f"https://{ARCHITECTURE_HOST}{path.rstrip('/')}"


def _candidate_urls(found: Candidates) -> list[str]:
    urls = (architecture_url(u) for u in found.urls)
    return list(dict.fromkeys(u for u in urls if u))


def check_mix(cases: Sequence[GoldenCase], count: int) -> None:
    """Raise unless there are `count` cases including a simple one and a complex one."""
    have = {c.complexity for c in cases}
    missing = [c for c in MIX_REQUIRED if c not in have]
    if len(cases) < count or missing:
        raise GoldenSetIncomplete(
            f"built {len(cases)} of {count} cases; missing complexity classes: {missing or 'none'}"
        )


async def build_golden(ctx: RunContext, count: int = DEFAULT_COUNT) -> list[GoldenCase]:
    """Pick candidate pages, then derive one case from each until `count` are built. A page the
    agent cannot turn into a valid case is skipped, and the next candidate takes its place."""
    system = ctx.prompts.get(ROLE).text
    tools = tools_for(ctx, "gcp").as_langchain_tools(ROLE)
    wanted = count * CANDIDATE_OVERSAMPLE
    found = await ctx.runner.run(
        ROLE,
        system=system,
        user=f"List {wanted} distinct reference architecture pages, small to large.",
        schema=Candidates,
        tools=tools,
    )
    cases: list[GoldenCase] = []
    for url in _candidate_urls(found):
        if len(cases) == count:
            break
        try:
            case = await ctx.runner.run(
                ROLE,
                system=system,
                user=f"Derive the case for this reference architecture page: {url}",
                schema=GoldenCase,
                tools=tools,
            )
        except MalformedModelOutput:
            continue
        cases.append(case.model_copy(update={"reference_url": url}))
    check_mix(cases, count)
    return cases


class _State(TypedDict, total=False):
    cases: list[dict[str, Any]]


async def run_in_graph(
    ctx: RunContext, work: Callable[[], Awaitable[list[GoldenCase]]]
) -> list[GoldenCase]:
    """Run `work` as the only node of a one-node graph, so the hooks of the agent runner find the
    run identity and the store they read from the runnable config."""

    async def node(state: _State) -> _State:
        return {"cases": [c.model_dump(mode="json") for c in await work()]}

    builder = StateGraph(_State)
    builder.add_node("golden", node)
    builder.add_edge(START, "golden")
    builder.add_edge("golden", END)
    graph = builder.compile(store=make_store(ctx.settings))
    identity = {
        "thread_id": f"golden-{uuid.uuid4().hex[:8]}",
        "org_id": ctx.settings.org_id,
        "project_id": "eval-golden",
        "run_seq": 0,
    }
    result = await graph.ainvoke({}, {"configurable": identity})
    return [GoldenCase.model_validate(c) for c in result["cases"]]


def load_golden(path: Path) -> list[GoldenCase]:
    return [GoldenCase.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def write_golden(cases: Sequence[GoldenCase], path: Path) -> None:
    payload = [c.model_dump(mode="json") for c in cases]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


async def _main(count: int, out: Path) -> int:
    if os.environ.get("CSA_LIVE") != "1":
        print("SKIPPED: building the golden set calls live models; set CSA_LIVE=1 with model keys")
        return 0
    ctx = await production_context(load_settings())
    cases = await run_in_graph(ctx, lambda: build_golden(ctx, count))
    write_golden(cases, out)
    print(f"wrote {len(cases)} cases to {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the golden evaluation set")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    return asyncio.run(_main(args.count, args.out))


if __name__ == "__main__":
    sys.exit(main())
