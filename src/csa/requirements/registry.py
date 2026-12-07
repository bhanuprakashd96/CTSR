"""Per-org requirement registry: stable ids, idempotent registration, append-only history.

The registry holds no store; every method takes the store first. Mutations run under a per-org
lock so ids stay sequential: an in-process `asyncio.Lock`, plus a Postgres advisory lock when the
store is a `PostgresStore` (serialises separate processes).
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from weakref import WeakKeyDictionary

import psycopg
from langgraph.store.base import BaseStore
from langgraph.store.postgres import PostgresStore

from csa.memory.store import NS
from csa.requirements.model import (
    Requirement,
    RequirementKind,
    RequirementPriority,
    RequirementRevision,
    RequirementStatus,
    VerificationMethod,
)

_ID_PREFIX = "REQ-"
_PAGE = 200
_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = WeakKeyDictionary()

Requirements = list[Requirement]


def normalise_text(text: str) -> str:
    """Case-, whitespace- and trailing-punctuation-insensitive form used to spot duplicates."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".!?;:").strip().casefold()


def _advisory_key(org_id: str) -> int:
    """Stable signed 64-bit key (Python's `hash` is salted per process)."""
    return int.from_bytes(hashlib.sha256(org_id.encode()).digest()[:8], "big", signed=True)


def _loop_lock(org_id: str) -> asyncio.Lock:
    by_org = _LOCKS.setdefault(asyncio.get_running_loop(), {})
    return by_org.setdefault(org_id, asyncio.Lock())


def _pg_advisory(store: PostgresStore, conn: psycopg.Connection[Any], sql: str, key: int) -> None:
    # The store holds this lock while it pipelines on the shared connection; a statement issued
    # outside it would be queued into that pipeline and return before the server has run it.
    with store.lock:
        conn.execute(sql, (key,))


def _seq(req_id: str) -> int:
    return int(req_id.removeprefix(_ID_PREFIX))


def _now() -> datetime:
    return datetime.now(UTC)


class RequirementRegistry:
    def __init__(self, org_id: str) -> None:
        self.org_id = org_id

    @asynccontextmanager
    async def _locked(self, store: BaseStore) -> AsyncIterator[None]:
        async with _loop_lock(self.org_id):
            # A session-level lock needs one stable session, so a connection pool is not locked.
            if not (
                isinstance(store, PostgresStore) and isinstance(store.conn, psycopg.Connection)
            ):
                yield
                return
            conn = store.conn
            key = _advisory_key(self.org_id)
            await asyncio.to_thread(_pg_advisory, store, conn, "SELECT pg_advisory_lock(%s)", key)
            try:
                yield
            finally:
                await asyncio.to_thread(
                    _pg_advisory, store, conn, "SELECT pg_advisory_unlock(%s)", key
                )

    async def _all(self, store: BaseStore, filt: dict[str, Any] | None = None) -> Requirements:
        found: Requirements = []
        while True:
            page = await store.asearch(
                NS.requirements(self.org_id), filter=filt, limit=_PAGE, offset=len(found)
            )
            found.extend(Requirement.model_validate(item.value) for item in page)
            if len(page) < _PAGE:
                return sorted(found, key=lambda r: _seq(r.id))

    async def _put(self, store: BaseStore, req: Requirement) -> None:
        await store.aput(
            NS.requirements(self.org_id), req.id, req.model_dump(mode="json"), index=["text"]
        )

    async def register(
        self,
        store: BaseStore,
        text: str,
        kind: RequirementKind,
        project_id: str,
        source: str,
        *,
        idem_key: str,
        program_id: str | None = None,
        priority: RequirementPriority = "must",
        acceptance_criteria: str = "",
        verification_method: VerificationMethod = "integration",
    ) -> Requirement:
        """Register a requirement. A repeated `idem_key` returns the original requirement whatever
        the wording; an identical live requirement in the same project is reused."""
        idem_ns = NS.req_idem(self.org_id)
        async with self._locked(store):
            seen = await store.aget(idem_ns, idem_key)
            if seen is not None:
                return await self._get(store, seen.value["id"])
            existing = await self._all(store)
            wanted = normalise_text(text)
            reused = next(
                (
                    r
                    for r in existing
                    if r.is_live and r.project_id == project_id and normalise_text(r.text) == wanted
                ),
                None,
            )
            if reused is not None:
                await store.aput(idem_ns, idem_key, {"id": reused.id}, index=False)
                return reused
            req = Requirement(
                id=f"{_ID_PREFIX}{max((_seq(r.id) for r in existing), default=0) + 1:03d}",
                text=text,
                kind=kind,
                status="active",
                project_id=project_id,
                program_id=program_id,
                priority=priority,
                acceptance_criteria=acceptance_criteria,
                verification_method=verification_method,
                history=[
                    RequirementRevision(
                        version=1, text=text, reason="registered", source=source, at=_now()
                    )
                ],
            )
            await self._put(store, req)
            await store.aput(idem_ns, idem_key, {"id": req.id}, index=False)
            return req

    async def _get(self, store: BaseStore, req_id: str) -> Requirement:
        item = await store.aget(NS.requirements(self.org_id), req_id)
        if item is None:
            raise KeyError(req_id)
        return Requirement.model_validate(item.value)

    async def get(self, store: BaseStore, req_id: str) -> Requirement:
        return await self._get(store, req_id)

    async def revise(
        self, store: BaseStore, req_id: str, text: str, *, reason: str, source: str
    ) -> Requirement:
        """Change the wording: appends a revision and marks the requirement `changed`."""
        async with self._locked(store):
            current = await self._get(store, req_id)
            if not current.is_live:
                raise ValueError(f"{req_id} is withdrawn and cannot be revised")
            revision = RequirementRevision(
                version=len(current.history) + 1, text=text, reason=reason, source=source, at=_now()
            )
            updated = current.model_copy(
                update={"text": text, "status": "changed", "history": [*current.history, revision]}
            )
            await self._put(store, updated)
            return updated

    async def withdraw(
        self, store: BaseStore, req_id: str, *, reason: str, source: str
    ) -> Requirement:
        """Mark withdrawn; the text is kept and the withdrawal is recorded in the history."""
        async with self._locked(store):
            current = await self._get(store, req_id)
            if not current.is_live:
                return current
            revision = RequirementRevision(
                version=len(current.history) + 1,
                text=current.text,
                reason=reason,
                source=source,
                at=_now(),
            )
            updated = current.model_copy(
                update={"status": "withdrawn", "history": [*current.history, revision]}
            )
            await self._put(store, updated)
            return updated

    async def list(
        self,
        store: BaseStore,
        project_id: str | None = None,
        program_id: str | None = None,
        status: RequirementStatus | None = None,
    ) -> Requirements:
        filt = {
            k: v
            for k, v in (
                ("project_id", project_id),
                ("program_id", program_id),
                ("status", status),
            )
            if v is not None
        }
        return await self._all(store, filt or None)

    async def search(self, store: BaseStore, text: str, limit: int) -> Requirements:
        """Semantic search over requirement text, best match first."""
        hits = await store.asearch(NS.requirements(self.org_id), query=text, limit=limit)
        return [Requirement.model_validate(h.value) for h in hits]
