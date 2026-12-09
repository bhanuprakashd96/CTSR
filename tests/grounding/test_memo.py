import asyncio

import pytest

from csa.grounding.memo import AsyncMemo


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_concurrent_callers_share_one_call_and_later_callers_hit_the_cache() -> None:
    calls = 0

    async def fetch() -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return "page"

    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60)
    got = await asyncio.gather(*(memo.get("u", fetch) for _ in range(5)))
    assert got == ["page"] * 5 and calls == 1
    assert await memo.get("u", fetch) == "page" and calls == 1


async def test_entries_expire_after_their_ttl() -> None:
    clock, calls = Clock(), []

    async def fetch() -> int:
        calls.append(1)
        return len(calls)

    memo: AsyncMemo[int] = AsyncMemo(ttl_s=10, clock=clock)
    assert await memo.get("k", fetch) == 1
    clock.now = 10
    assert await memo.get("k", fetch) == 1
    clock.now = 10.5
    assert await memo.get("k", fetch) == 2


async def test_failures_are_not_cached() -> None:
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("down")
        return "ok"

    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60)
    with pytest.raises(ConnectionError):
        await memo.get("k", flaky)
    assert await memo.get("k", flaky) == "ok"


async def test_a_caller_that_times_out_does_not_cancel_the_shared_call() -> None:
    release = asyncio.Event()

    async def slow() -> str:
        await release.wait()
        return "page"

    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(memo.get("k", slow), 0.01)
    waiting = asyncio.ensure_future(memo.get("k", slow))
    release.set()
    assert await waiting == "page"


async def test_zero_ttl_disables_caching() -> None:
    calls = 0

    async def fetch() -> int:
        nonlocal calls
        calls += 1
        return calls

    memo: AsyncMemo[int] = AsyncMemo(ttl_s=0)
    assert [await memo.get("k", fetch), await memo.get("k", fetch)] == [1, 2]


async def test_least_recently_used_entries_are_dropped_past_max_entries() -> None:
    async def value(v: str) -> str:
        return v

    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60, max_entries=2)
    await memo.get("a", lambda: value("a"))
    await memo.get("b", lambda: value("b"))
    await memo.get("a", lambda: value("a"))
    await memo.get("c", lambda: value("c"))
    assert len(memo) == 2 and "b" not in memo and "a" in memo


async def test_a_hung_shared_call_is_cut_off_so_the_next_caller_starts_afresh() -> None:
    calls = 0

    async def first_hangs() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.Event().wait()
        return "page"

    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60, timeout_s=0.02)
    with pytest.raises(TimeoutError):
        await memo.get("k", first_hangs)
    assert await memo.get("k", first_hangs) == "page" and calls == 2


def test_a_call_left_pending_in_another_event_loop_is_not_reused() -> None:
    memo: AsyncMemo[str] = AsyncMemo(ttl_s=60)

    async def hang() -> str:
        await asyncio.Event().wait()
        return "never"

    async def page() -> str:
        return "page"

    async def leave_pending() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(memo.get("k", hang), 0.01)

    asyncio.run(leave_pending())
    assert asyncio.run(memo.get("k", page)) == "page"
