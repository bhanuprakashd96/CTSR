"""Retention and purge of imported documents: chunks and their index entries are deleted together
(deleting a store item removes its vectors)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from langgraph.store.base import BaseStore

PAGE = 100
ANY_ORG_DOCS = ("*", "docs")


async def _doc_namespaces(store: BaseStore) -> list[tuple[str, ...]]:
    found: list[tuple[str, ...]] = []
    while page := await store.alist_namespaces(prefix=ANY_ORG_DOCS, limit=PAGE, offset=len(found)):
        found += page
    return found


async def _delete_matching(store: BaseStore, filter: dict[str, Any]) -> int:
    """Deletes every document chunk matching `filter`; returns how many."""
    removed = 0
    for ns in await _doc_namespaces(store):
        while page := await store.asearch(ns, filter=filter, limit=PAGE):
            for item in page:
                await store.adelete(ns, item.key)
            removed += len(page)
    return removed


async def purge_expired(store: BaseStore, now: datetime) -> int:
    """Deletes the chunks whose retention period has ended; returns how many."""
    return await _delete_matching(store, {"retain_until": {"$lt": now.timestamp()}})


async def purge_document(store: BaseStore, doc_id: str) -> int:
    """Deletes every chunk of one document; returns how many."""
    return await _delete_matching(store, {"doc_id": doc_id})
