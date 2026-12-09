"""In-process memo for async lookups shared by every agent and run in one process."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Hashable
from functools import partial
from typing import Generic, TypeVar

T = TypeVar("T")
DEFAULT_MAX_ENTRIES = 2048


class AsyncMemo(Generic[T]):
    """Results of `make()` by key. Concurrent callers of one key share a single in-flight call,
    and a caller that stops waiting does not cancel it for the others; the shared call itself is
    cut off after `timeout_s`, so a hung call cannot block later callers. Successes are kept for
    `ttl_s` seconds (0 keeps nothing), least recently used dropped past `max_entries`; failures
    are never kept. `make()` runs in the first caller's context."""

    def __init__(
        self,
        ttl_s: float,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_s
        self._timeout = timeout_s
        self._max = max_entries
        self._clock = clock
        self._done: OrderedDict[Hashable, tuple[float, T]] = OrderedDict()
        self._inflight: dict[Hashable, asyncio.Future[T]] = {}

    def __len__(self) -> int:
        return len(self._done)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._done

    async def get(self, key: Hashable, make: Callable[[], Awaitable[T]]) -> T:
        hit = self._done.get(key)
        if hit is not None:
            if self._clock() - hit[0] <= self._ttl:
                self._done.move_to_end(key)
                return hit[1]
            del self._done[key]
        task = self._inflight.get(key)
        if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
            task = asyncio.ensure_future(asyncio.wait_for(make(), self._timeout))
            self._inflight[key] = task
            task.add_done_callback(partial(self._settle, key))
        return await asyncio.shield(task)

    def _settle(self, key: Hashable, task: asyncio.Future[T]) -> None:
        if self._inflight.get(key) is task:
            del self._inflight[key]
        if task.cancelled() or task.exception() is not None or self._ttl <= 0:
            return
        self._done[key] = (self._clock(), task.result())
        self._done.move_to_end(key)
        while len(self._done) > self._max:
            self._done.popitem(last=False)
