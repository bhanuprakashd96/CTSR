"""Builds the golden set from each cloud's architecture center (spec section 15).

An eval-builder agent (role `eval_builder`, docs MCP and official-page tools) picks reference
architectures, reverse-derives the business requirement each one solves and keeps the published
design as the reference answer. Run live with `CSA_LIVE=1`:

    uv run python -m evals.build_golden --count 15 [--cloud gcp|aws|azure]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict, TypeVar
from urllib.parse import urlsplit

from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from pydantic import field_validator

from csa.cloud.profiles import PROFILES, cloud_section, tools_for
from csa.config import load_settings
from csa.context import RunContext
from csa.graph.build import production_context
from csa.memory.store import make_store
from csa.runtime.runner import MalformedModelOutput
from csa.schemas.base import Frozen
from csa.schemas.brief import ComplexityClass
from csa.schemas.cloud import Cloud

ROLE = "eval_builder"
ARCHITECTURE_HOSTS: Mapping[Cloud, str] = {
    "gcp": "cloud.google.com",
    "aws": "aws.amazon.com",
    "azure": "learn.microsoft.com",
}
ARCHITECTURE_PATHS: Mapping[Cloud, str] = {
    "gcp": "/architecture/",
    "aws": "/architecture/",
    "azure": "/azure/architecture/",
}
DEFAULT_COUNT = 15
MIN_REQUIREMENT_WORDS = 12
T = TypeVar("T")
DEFAULT_OUT = Path(__file__).parent / "golden.json"
CANDIDATE_OVERSAMPLE = 2
MIX_REQUIRED: tuple[ComplexityClass, ...] = ("simple", "complex")
log = logging.getLogger(__name__)


class GoldenCase(Frozen):
    """One scored case: a business requirement and the published design that answers it."""

    cloud: Cloud
    requirement: str
    complexity: ComplexityClass
    reference_url: str
    reference_services: list[str]
    reference_failure_modes: list[str]

    @field_validator("requirement")
    @classmethod
    def _is_a_requirement(cls, text: str) -> str:
        if len(text.split()) < MIN_REQUIREMENT_WORDS:
            raise ValueError(
                f"requirement has fewer than {MIN_REQUIREMENT_WORDS} words; "
                "state the business need the reference design answers"
            )
        return text


class Candidates(Frozen):
    urls: list[str]


class GoldenSetIncomplete(Exception):
    """The agent could not produce the requested number of cases or the required complexity mix."""


def architecture_url(url: str, cloud: Cloud) -> str | None:
    """The page URL without query or fragment when it is a page of the cloud's architecture
    center, else None."""
    host, prefix = ARCHITECTURE_HOSTS[cloud], ARCHITECTURE_PATHS[cloud]
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") + "/"
    on_site = parts.scheme == "https" and parts.hostname == host
    if not on_site or not path.startswith(prefix) or path == prefix:
        return None
    return f"https://{host}{path.rstrip('/')}"


def _candidate_urls(found: Candidates, cloud: Cloud) -> list[str]:
    urls = (architecture_url(u, cloud) for u in found.urls)
    return list(dict.fromkeys(u for u in urls if u))


def _missing(cases: Sequence[GoldenCase]) -> list[ComplexityClass]:
    have = {c.complexity for c in cases}
    return [c for c in MIX_REQUIRED if c not in have]


def check_mix(cases: Sequence[GoldenCase], count: int, seen: Sequence[str] = ()) -> None:
    """Raise unless there are `count` cases including a simple one and a complex one. `seen`
    lists every derived case as "<complexity> <url>", for the error."""
    missing = _missing(cases)
    if len(cases) < count or missing:
        raise GoldenSetIncomplete(
            f"built {len(cases)} of {count} cases; missing complexity classes: "
            f"{missing or 'none'}; derived: {', '.join(seen) or 'none'}"
        )


async def build_golden(
    ctx: RunContext, cloud: Cloud, count: int = DEFAULT_COUNT
) -> list[GoldenCase]:
    """Pick candidate pages of the cloud's architecture center, then derive one case from each
    until `count` are built. A page the agent cannot turn into a valid case is skipped, and the
    next candidate takes its place; so is a case that would leave no room for the required mix."""
    if count < len(MIX_REQUIRED):
        raise GoldenSetIncomplete(
            f"count {count} cannot hold the mix; use at least {len(MIX_REQUIRED)}"
        )
    system = f"{ctx.prompts.get(ROLE).text}\n\n{cloud_section(cloud)}"
    tools = tools_for(ctx, cloud).as_langchain_tools(ROLE)
    wanted = count * CANDIDATE_OVERSAMPLE
    found = await ctx.runner.run(
        ROLE,
        system=system,
        user=(
            f"List {wanted} distinct reference architecture pages under "
            f"https://{ARCHITECTURE_HOSTS[cloud]}{ARCHITECTURE_PATHS[cloud]}, small to large."
        ),
        schema=Candidates,
        tools=tools,
    )
    cases: list[GoldenCase] = []
    seen: list[str] = []
    for url in _candidate_urls(found, cloud):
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
        seen.append(f"{case.complexity} {url}")
        if len(cases) + 1 + len(_missing([*cases, case])) > count:
            log.info("golden case skipped to keep room for the mix: %s %s", case.complexity, url)
            continue
        cases.append(case.model_copy(update={"reference_url": url, "cloud": cloud}))
    check_mix(cases, count, seen)
    return cases


class _State(TypedDict, total=False):
    done: bool


async def run_in_graph(
    ctx: RunContext,
    work: Callable[[], Awaitable[T]],
    *,
    store: BaseStore | None = None,
    identity: Mapping[str, Any] | None = None,
) -> T:
    """Run `work` as the only node of a one-node graph, so the hooks of the agent runner find the
    run identity and the store they read from the runnable config. `identity` overrides the
    default golden-set run identity; `store` defaults to a fresh one from the settings."""
    results: list[T] = []

    async def node(state: _State) -> _State:
        results.append(await work())
        return {"done": True}

    builder = StateGraph(_State)
    builder.add_node("work", node)
    builder.add_edge(START, "work")
    builder.add_edge("work", END)
    graph = builder.compile(store=store if store is not None else make_store(ctx.settings))
    configurable = {
        "thread_id": f"golden-{uuid.uuid4().hex[:8]}",
        "org_id": ctx.settings.org_id,
        "project_id": "eval-golden",
        "run_seq": 0,
        **(identity or {}),
    }
    await graph.ainvoke({}, {"configurable": configurable})
    return results[0]


def load_golden(path: Path) -> list[GoldenCase]:
    return [GoldenCase.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def write_golden(cases: Sequence[GoldenCase], path: Path) -> None:
    payload = [c.model_dump(mode="json") for c in cases]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


async def _main(count: int, out: Path, clouds: Sequence[Cloud]) -> int:
    if os.environ.get("CSA_LIVE") != "1":
        print("SKIPPED: building the golden set calls live models; set CSA_LIVE=1 with model keys")
        return 0
    ctx = await production_context(load_settings())

    async def build_all() -> list[GoldenCase]:
        return [c for cloud in clouds for c in await build_golden(ctx, cloud, count)]

    cases = await run_in_graph(ctx, build_all)
    write_golden(cases, out)
    print(f"wrote {len(cases)} cases to {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the golden evaluation set")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cloud", choices=sorted(PROFILES), help="default: every cloud")
    args = parser.parse_args(argv)
    clouds = [args.cloud] if args.cloud else list(PROFILES)
    return asyncio.run(_main(args.count, args.out, clouds))


if __name__ == "__main__":
    sys.exit(main())
