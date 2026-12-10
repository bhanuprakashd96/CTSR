"""Lessons kept across runs, per organisation, cloud and area: which official pages could be read
and for which product. A page that keeps failing is skipped for a while, and the products whose
pages were read are offered to the next outline, which is also the run's research plan."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import NamedTuple

from langgraph.store.base import BaseStore

from csa.memory.store import NS
from csa.schemas.cloud import Cloud

SHARED = "shared"  # the area of pages every area shares
DEAD_AFTER = 2  # failures in a row before a page is skipped
DEAD_FOR = timedelta(days=7)  # then it is tried again: pages come back
SEARCH_LIMIT = 2000
HINTS_PER_AREA = 6


class Read(NamedTuple):
    url: str
    area: str
    product: str
    ok: bool


async def _record(store: BaseStore, org: str, cloud: Cloud, read: Read) -> None:
    ns = (*NS.lessons(org, cloud), read.area or SHARED)
    held = await store.aget(ns, read.url)
    fails = 0 if read.ok else int((held.value if held else {}).get("fails", 0)) + 1
    await store.aput(ns, read.url, {"fails": fails, "product": read.product}, index=False)


async def record_reads(store: BaseStore, org: str, cloud: Cloud, reads: Sequence[Read]) -> None:
    """Note each page read: a success clears its failures, a failure adds one."""
    await asyncio.gather(*(_record(store, org, cloud, r) for r in reads))


async def dead_pages(store: BaseStore, org: str, cloud: Cloud) -> set[str]:
    """Pages that failed `DEAD_AFTER` times in a row within the last `DEAD_FOR`."""
    since = datetime.now(UTC) - DEAD_FOR
    items = await store.asearch(NS.lessons(org, cloud), limit=SEARCH_LIMIT)
    return {i.key for i in items if i.value.get("fails", 0) >= DEAD_AFTER and i.updated_at >= since}


async def product_hints(store: BaseStore, org: str, cloud: Cloud) -> str:
    """A prompt section naming, per area, the products whose official pages were read."""
    items = await store.asearch(NS.lessons(org, cloud), limit=SEARCH_LIMIT)
    by_area: dict[str, set[str]] = {}
    for i in items:
        area, product = i.namespace[-1], str(i.value.get("product") or "")
        if area != SHARED and product and i.value.get("fails", 0) == 0:
            by_area.setdefault(area, set()).add(product)
    if not by_area:
        return ""
    lines = [
        f"- {area}: {', '.join(sorted(products)[:HINTS_PER_AREA])}"
        for area, products in sorted(by_area.items())
    ]
    return (
        "## Lessons from earlier runs\nProducts whose official pages were read before, by "
        "area. Prefer these `product` slugs where the product fits:\n" + "\n".join(lines)
    )
