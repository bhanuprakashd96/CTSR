"""Loading the standards library for a run, and the tool agents use to look standards up."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.store.base import BaseStore

from csa.config import ConfigError, Settings
from csa.grounding.fetch import FetchedPage, page_json
from csa.hooks.policy import host_allowed
from csa.memory.store import NS
from csa.schemas.profile import OrgProfile
from csa.standards.model import StandardsPack, load_pack

log = logging.getLogger(__name__)

SOURCES_FILE = "sources.yaml"
SEARCH_LIMIT = 6
INDEX_FIELDS = ["text"]
PAGE = 200


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _read_dir(directory: Path, scope: str) -> list[StandardsPack]:
    packs = [load_pack(p) for p in sorted(directory.glob("*.yaml")) if p.name != SOURCES_FILE]
    wrong = [p.id for p in packs if p.scope != scope]
    if wrong:
        raise ConfigError(f"packs in {directory} must have scope {scope!r}: {wrong}")
    return packs


async def _enterprise_from_store(store: BaseStore, org_id: str) -> list[StandardsPack]:
    items = await store.asearch(NS.enterprise_packs(org_id), limit=PAGE)
    packs = [StandardsPack.model_validate(i.value) for i in items]
    wrong = [p.id for p in packs if p.scope != "enterprise"]
    if wrong:
        raise ConfigError(f"stored enterprise packs must have scope 'enterprise': {wrong}")
    return packs


def _select_global(
    packs: list[StandardsPack], settings: Settings, profile: OrgProfile, directory: str
) -> list[StandardsPack]:
    by_id = {p.id: p for p in packs if p.regime is None}
    regime_ids = {p.id for p in packs if p.regime}
    misplaced = [i for i in settings.standards.enabled if i in regime_ids]
    if misplaced:
        raise ConfigError(
            f"compliance packs {misplaced} cannot be enabled in standards.enabled; "
            "list their regime in the org profile's profile.compliance instead"
        )
    missing = [i for i in settings.standards.enabled if i not in by_id]
    if missing:
        raise ConfigError(f"enabled standards packs not found in {directory}: {missing}")
    chosen = [by_id[i] for i in settings.standards.enabled]
    regimes = [p for p in packs if p.regime and _slug(p.regime)]
    selected: list[StandardsPack] = []
    for entry in profile.compliance:
        # Prefix match so "SOC 2 Type II" or "PCI DSS v4" selects the SOC2 / PCI-DSS pack.
        hits = [p for p in regimes if _slug(entry).startswith(_slug(p.regime or ""))]
        if not hits:
            log.warning(
                "profile.compliance entry %r matches no standards pack; not enforced", entry
            )
        selected += [p for p in hits if p not in selected]
    return chosen + [p for p in regimes if p in selected]


def _apply_overrides(
    global_packs: list[StandardsPack], enterprise: list[StandardsPack]
) -> list[StandardsPack]:
    """Drop every global control an enterprise pack supersedes, by explicit `overrides` or by
    reusing its id, logging each conflict."""
    superseded: dict[str, str] = {}
    for ent in enterprise:
        for control_id in [*ent.overrides, *(c.id for c in ent.controls)]:
            superseded.setdefault(control_id, ent.id)
    result = []
    for pack in global_packs:
        hit = [c for c in pack.controls if c.id in superseded]
        for c in hit:
            log.warning(
                "standards conflict: enterprise pack %s overrides %s control %s",
                superseded[c.id], pack.id, c.id,
            )  # fmt: skip
        keep = [c for c in pack.controls if c.id not in superseded]
        result.append(pack.model_copy(update={"controls": keep}) if hit else pack)
    return result


async def load_library(
    settings: Settings, profile: OrgProfile, store: BaseStore, org_id: str
) -> list[StandardsPack]:
    """The packs a run designs against: enabled global packs, the compliance packs the profile
    lists, then the organisation's enterprise packs (directory, then store: a stored pack
    replaces a directory pack with the same id). Where an enterprise pack and a global pack
    conflict the enterprise pack wins and the conflict is logged."""
    cfg = settings.standards
    global_packs = _select_global(
        _read_dir(Path(cfg.packs_dir), "global"), settings, profile, cfg.packs_dir
    )
    enterprise_dir = Path(cfg.enterprise_packs_dir)
    from_dir = _read_dir(enterprise_dir, "enterprise") if enterprise_dir.is_dir() else []
    merged = {p.id: p for p in [*from_dir, *await _enterprise_from_store(store, org_id)]}
    enterprise = list(merged.values())
    return [*_apply_overrides(global_packs, enterprise), *enterprise]


def pack_versions(library: Iterable[StandardsPack]) -> dict[str, str]:
    """`{pack id: "<version>+<build>"}`, what a run manifest and conformance matrix record."""
    return {p.id: f"{p.version}+{p.pack_build}" for p in library}


async def record_standards_changes(
    store: BaseStore,
    org_id: str,
    pack_id: str,
    control_ids: Sequence[str],
    *,
    at: datetime | None = None,
) -> None:
    """Append a refresh's changed control ids to the pack's change log."""
    ns = NS.standards_changes(org_id)
    existing = await store.aget(ns, pack_id)
    changes = list(existing.value["changes"]) if existing else []
    changes.append({"at": (at or datetime.now(UTC)).isoformat(), "control_ids": list(control_ids)})
    await store.aput(ns, pack_id, {"changes": changes}, index=False)


def _standards_hosts(library: Sequence[StandardsPack]) -> frozenset[str]:
    urls = [
        u
        for p in library
        if p.scope == "global"
        for u in [*(s.url for s in p.sources), *(c.source_url for c in p.controls)]
    ]
    return frozenset(h for u in urls if (h := urlsplit(u).hostname))


async def _index_controls(store: BaseStore, org_id: str, library: Sequence[StandardsPack]) -> None:
    ns = NS.standards_index(org_id)
    for pack in library:
        for c in pack.controls:
            text = f"{c.title}. {c.summary}"
            value = {"pack_id": pack.id, "control_id": c.id, "text": text}
            have = await store.aget(ns, f"{pack.id}:{c.id}")
            if have is None or have.value != value:
                await store.aput(ns, f"{pack.id}:{c.id}", value, index=INDEX_FIELDS)


def standards_search_tool(
    library: Sequence[StandardsPack],
    store: BaseStore,
    fetch: Callable[[str], Awaitable[FetchedPage]],
    *,
    org_id: str = "default",
    max_page_chars: int = 20000,
) -> BaseTool:
    """`search_standards(query, url=None)`. With a query: semantic search over the library's
    controls and the organisation's imported documents. With a `url`: a deep lookup of that
    official standards page, refused off the packs' own source hosts and cached for the life
    of this tool (one run)."""
    controls = {(p.id, c.id): (p, c) for p in library for c in p.controls}
    hosts = _standards_hosts(library)
    pages: dict[str, str] = {}
    indexed = asyncio.Lock()
    ready = False

    async def deep_lookup(url: str) -> str:
        if not url.startswith("https://") or not host_allowed(url, hosts):
            return json.dumps({"status": "REJECTED", "reason": f"{url!r} is not a standards host"})
        if url not in pages:
            try:
                pages[url] = page_json(await fetch(url), max_page_chars)
            except Exception as e:
                log.warning("standards deep lookup failed for %s", url, exc_info=True)
                return json.dumps({"status": "UNVERIFIED", "reason": type(e).__name__})
        return pages[url]

    async def search(query: str) -> str:
        nonlocal ready
        async with indexed:
            if not ready:
                await _index_controls(store, org_id, library)
                ready = True
        hits = await store.asearch(NS.standards_index(org_id), query=query, limit=SEARCH_LIMIT * 4)
        found: list[dict[str, Any]] = []
        for hit in hits:
            entry = controls.get((hit.value["pack_id"], hit.value["control_id"]))
            if entry:
                pack, c = entry
                found.append(
                    {"kind": "control", "pack": pack.id, "version": pack.version,
                     "control_id": c.id, "title": c.title, "summary": c.summary,
                     "severity": c.severity, "source_url": c.source_url}
                )  # fmt: skip
        sops = await store.asearch(NS.org_docs(org_id), query=query, limit=SEARCH_LIMIT)
        found = found[:SEARCH_LIMIT] + [
            {"kind": "sop", "source": s.value.get("source"), "text": str(s.value.get("text", ""))}
            for s in sops
        ]
        return json.dumps(found)

    async def search_standards(query: str = "", url: str | None = None) -> str:
        """Search the applicable standards, controls and the organisation's imported SOPs. Pass
        `url` (an official standards page cited by a control) for a deeper lookup of that page."""
        return await (deep_lookup(url) if url else search(query))

    return StructuredTool.from_function(
        coroutine=search_standards, name="search_standards", description=search_standards.__doc__
    )
