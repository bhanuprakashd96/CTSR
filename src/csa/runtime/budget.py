"""Run-scoped call and spend budget, persisted as append-only store records."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from langgraph.store.base import BaseStore

from csa.config import Settings
from csa.memory.store import NS

PAGE_SIZE = 500
TOKEN_KINDS = ("input", "cache_read", "cache_write", "output")


class BudgetExceeded(Exception):
    """The run's model-call ceiling or spend limit was passed."""


@dataclass(frozen=True)
class _Totals:
    calls: int = 0
    usd: float = 0.0


class CallBudget:
    """Totals per (thread_id, run_seq). Every charge is its own store record, so totals survive
    resume and a new instance; a lock-guarded in-process cache avoids re-reading the store on
    each charge and serialises concurrent charges."""

    def __init__(self, settings: Settings) -> None:
        self._ceiling = settings.resilience.run_model_call_ceiling
        self._limit_usd = settings.resilience.run_spend_limit_usd
        self._lock = asyncio.Lock()
        self._totals: dict[tuple[str, ...], _Totals] = {}

    async def _read(self, store: BaseStore, ns: tuple[str, ...]) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        while True:
            page = await store.asearch(ns, limit=PAGE_SIZE, offset=len(values))
            values += [item.value for item in page]
            if len(page) < PAGE_SIZE:
                return values

    async def charge(
        self,
        store: BaseStore,
        org_id: str,
        thread_id: str,
        run_seq: int | str,
        role: str,
        usd: float,
        calls: int = 1,
        tokens: Mapping[str, int] | None = None,
    ) -> None:
        """Record a charge (with the model's token counts, when given); raise BudgetExceeded
        once a total is past its limit."""
        ns = NS.budget(org_id, thread_id, run_seq)
        async with self._lock:
            if ns not in self._totals:
                records = await self._read(store, ns)
                self._totals[ns] = _Totals(
                    sum(r["calls"] for r in records), sum(r["usd"] for r in records)
                )
            record: dict[str, Any] = {"role": role, "usd": usd, "calls": calls}
            if tokens:
                record["tokens"] = dict(tokens)
            await store.aput(ns, uuid.uuid4().hex, record, index=False)
            total = self._totals[ns] = _Totals(
                self._totals[ns].calls + calls, self._totals[ns].usd + usd
            )
        if total.calls > self._ceiling:
            raise BudgetExceeded(f"model call ceiling {self._ceiling} exceeded ({total.calls})")
        if self._limit_usd is not None and total.usd > self._limit_usd:
            raise BudgetExceeded(f"spend limit ${self._limit_usd} exceeded (${total.usd:.4f})")

    async def summary(
        self, store: BaseStore, org_id: str, thread_id: str, run_seq: int | str
    ) -> dict[str, Any]:
        """Totals, token counts and per-role breakdown, summed from the stored records."""
        by_role: dict[str, dict[str, Any]] = {}
        for r in await self._read(store, NS.budget(org_id, thread_id, run_seq)):
            row = by_role.setdefault(
                r["role"], {"calls": 0, "usd": 0.0, "tokens": dict.fromkeys(TOKEN_KINDS, 0)}
            )
            row["calls"] += r["calls"]
            row["usd"] += r["usd"]
            for kind, n in r.get("tokens", {}).items():
                row["tokens"][kind] = row["tokens"].get(kind, 0) + n
        return {
            "calls": int(sum(v["calls"] for v in by_role.values())),
            "usd": sum(v["usd"] for v in by_role.values()),
            "tokens": {
                k: sum(v["tokens"].get(k, 0) for v in by_role.values()) for k in TOKEN_KINDS
            },
            "by_role": by_role,
        }
