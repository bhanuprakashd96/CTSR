"""The evidence pack of the synthesis pipeline: official pages fetched in code rather than by
model tool calls, recorded in the evidence ledger like a tool fetch and kept in the store, so
every stage of a run cites the same pages."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import Any, NamedTuple

from langgraph.config import get_store

from csa.cloud.lessons import Read, dead_pages, record_reads
from csa.cloud.profiles import source_map_for
from csa.context import RunContext
from csa.graph.state import DesignState, design_cloud
from csa.grounding.source_map import SourceEntry, SourceMap
from csa.hooks.evidence import canonical_url, record_evidence
from csa.hooks.policy import host_allowed
from csa.hooks.stack import official_hosts
from csa.memory.store import NS
from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud
from csa.schemas.outline import ArchitectureOutline

log = logging.getLogger(__name__)

FETCH_TOOL = "fetch_official_page"
FETCHABLE = ("docs_mcp", "fetch")
BASE, DESIGN = "base", "design"
CONCURRENCY = 8
SHARED_CHARS = 1500  # pages every area shares are cut shorter: every prompt carries them
QUERY_CHARS = 200
FALLBACK_QUERY = "service capabilities, limits, regions and launch stage"


def synthesis(ctx: RunContext) -> bool:
    """True when the run uses the synthesis pipeline (`design.pipeline`)."""
    return ctx.settings.design.pipeline == "synthesis"


class PackPage(Frozen):
    url: str
    kind: str
    area: str = ""  # "" for a page every area shares
    text: str


class Target(NamedTuple):
    url: str
    query: str
    kind: str
    area: str
    product: str = ""


def _target(entry: SourceEntry, area: str, query: str, product: str = "") -> Target | None:
    if entry.tool not in FETCHABLE or "{" in entry.url_pattern:
        return None
    own = next((q for q in entry.queries if "{" not in q), "")
    asked = (query or own or FALLBACK_QUERY)[:QUERY_CHARS]
    return Target(entry.url_pattern, asked, entry.evidence_kind, area, product)


def base_targets(source_map: SourceMap, query: str) -> list[Target]:
    """The pages that need no product: the cloud's launch stages, locations, SLAs and
    architecture guidance, shared by every area."""
    found = (_target(e, "", query) for entries in source_map.areas.values() for e in entries)
    return list({t.url: t for t in found if t is not None}.values())


def outline_targets(source_map: SourceMap, outline: ArchitectureOutline) -> list[Target]:
    """Each outline component's product pages, read for the component's own question."""
    found = (
        _target(e, c.area.value, c.query, c.product)
        for c in outline.components
        if c.product
        for e in source_map.entries_for(c.area, c.product)
    )
    return list({t.url: t for t in found if t is not None}.values())


async def _fetch(tool: Any, target: Target, gate: asyncio.Semaphore) -> dict[str, Any] | None:
    async with gate:
        try:
            raw = await tool.ainvoke({"url": target.url, "query": target.query})
        except Exception as err:  # an unreadable page is left out; its facts stay unverified
            log.warning("evidence pack: %s not read: %s", target.url, err)
            return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("status") == "UNVERIFIED":
        return None
    passages = "\n".join(str(p.get("text", "")) for p in data.get("passages") or [])
    text = passages or str(data.get("text") or "")
    return {**data, "text": text} if text.strip() else None


def _ledger_entry(url: str, data: dict[str, Any], tier: str, now: str) -> dict[str, str]:
    digest = data.get("sha256") or hashlib.sha256(data["text"].encode()).hexdigest()
    return {
        "url": url,
        "sha256": str(digest),
        "retrieved_at": str(data.get("retrieved_at") or now),
        "tier": tier,
    }


async def read_targets(
    ctx: RunContext, cloud: Cloud, targets: Sequence[Target]
) -> list[tuple[Target, PackPage | None]]:
    """Read the targets concurrently through the cloud's page tool and record each page read in
    the evidence ledger; no model call is made. Each target comes back with its page, or None
    when it could not be read; nothing comes back when the cloud has no page tool."""
    box = ctx.tools.get(cloud) if ctx.tools else None
    if box is None or FETCH_TOOL not in box:
        return []
    gate = asyncio.Semaphore(CONCURRENCY)
    read = await asyncio.gather(*(_fetch(box[FETCH_TOOL], t, gate) for t in targets))
    strip = ctx.settings.grounding.strip_query_params
    official = official_hosts(ctx.source_maps)
    now = datetime.now(UTC).isoformat()
    out: list[tuple[Target, PackPage | None]] = []
    entries: list[dict[str, str]] = []
    for target, data in zip(targets, read, strict=True):
        if data is None:
            out.append((target, None))
            continue
        url = canonical_url(str(data.get("url") or target.url), strip)
        tier = "official" if host_allowed(url, official) else "vendor"
        page = PackPage(url=url, kind=target.kind, area=target.area, text=data["text"])
        out.append((target, page))
        entries.append(_ledger_entry(url, data, tier, now))
    if entries:
        await record_evidence(entries)
    return out


async def _pages(
    ctx: RunContext, state: DesignState, cloud: Cloud, targets: Sequence[Target]
) -> list[PackPage]:
    """Read the targets, skipping pages earlier runs could not read, and learn from the reads."""
    store, org = get_store(), state["org_id"]
    dead = await dead_pages(store, org, cloud)
    chosen = [t for t in targets if t.url not in dead][: ctx.settings.design.pack_max_pages]
    read = await read_targets(ctx, cloud, chosen)
    reads = [Read(t.url, t.area, t.product, page is not None) for t, page in read]
    await record_reads(store, org, cloud, reads)
    return [page for _, page in read if page is not None]


def _ns(state: DesignState) -> tuple[str, ...]:
    return NS.evidence_pack(state["org_id"], state["project_id"], state.get("run_seq", 0))


async def _stored(state: DesignState, key: str) -> list[PackPage] | None:
    item = await get_store().aget(_ns(state), key)
    return None if item is None else [PackPage(**p) for p in item.value["pages"]]


async def _keep(state: DesignState, key: str, pages: list[PackPage]) -> None:
    if not pages:  # nothing read: the next stage tries again rather than citing nothing all run
        return
    value = {"pages": [p.model_dump() for p in pages]}
    await get_store().aput(_ns(state), key, value, index=False)


async def stage_pack(ctx: RunContext, state: DesignState) -> list[PackPage]:
    """The run's pack: the shared pages (read on first use) and the design's product pages once
    the design stage has read them."""
    base = await _stored(state, BASE)
    if base is None:
        cloud = design_cloud(state)
        targets = base_targets(source_map_for(ctx, cloud), str(state.get("requirement") or ""))
        base = await _pages(ctx, state, cloud, targets)
        await _keep(state, BASE, base)
    return [*base, *(await _stored(state, DESIGN) or [])]


async def design_pack(
    ctx: RunContext, state: DesignState, outline: ArchitectureOutline | None
) -> list[PackPage]:
    """The run's pack with the outline's product pages added. They are read once per run, so a
    revision cites the pages the first design read."""
    if outline is not None and await _stored(state, DESIGN) is None:
        cloud = design_cloud(state)
        targets = outline_targets(source_map_for(ctx, cloud), outline)
        await _keep(state, DESIGN, await _pages(ctx, state, cloud, targets))
    return await stage_pack(ctx, state)


def pack_section(
    pages: Sequence[PackPage], areas: Collection[str] | None = None, *, page_chars: int
) -> str:
    """The pages for a prompt: the shared pages and, with `areas`, only those areas' pages."""
    shown = [p for p in pages if not p.area or areas is None or p.area in areas]
    if not shown:
        return (
            "## Evidence pack\nNo official page could be read. Cite `UNVERIFIED` as the "
            "source of every fact and say what must be confirmed."
        )
    blocks = [
        f"### {p.url} ({p.kind}{', ' + p.area if p.area else ''})\n"
        f"{p.text[: page_chars if p.area else SHARED_CHARS]}"
        for p in shown
    ]
    return "\n\n".join(
        [
            "## Evidence pack: official pages already read for you. Cite only these URLs, each "
            "with a quote copied exactly from its text; a fact no page here states has source "
            "`UNVERIFIED`. You have no tools.",
            *blocks,
        ]
    )
