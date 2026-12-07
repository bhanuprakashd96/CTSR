from __future__ import annotations

import httpx
import pytest
import respx

from csa.grounding.fetch import DisallowedSourceError, fetch_official_page
from csa.grounding.resilient import is_transient_failure, with_fallback

URL = "https://cloud.google.com/x"
ALT = "https://cloud.google.com/y"
ALLOWED = frozenset({"cloud.google.com"})


async def fetch(client: httpx.AsyncClient, url: str = URL) -> str:
    return (await fetch_official_page(url, client=client, allowed=ALLOWED)).text


async def test_primary_success_makes_one_call(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    route = router.get(URL).respond(text="fine")
    result = await with_fallback(lambda: fetch(client), None, "c", "docs")
    assert (result.value, result.source, result.attempts) == ("fine", "primary", 1)
    assert result.verified and route.call_count == 1


@pytest.mark.parametrize("status", [408, 429, 500, 503])
async def test_transient_failure_goes_to_the_fallback_once(
    router: respx.MockRouter, client: httpx.AsyncClient, status: int
) -> None:
    primary = router.get(URL).respond(status)
    fallback = router.get(ALT).respond(text="from fallback")
    result = await with_fallback(lambda: fetch(client), lambda: fetch(client, ALT), "c", "docs")
    assert (result.value, result.source, result.attempts) == ("from fallback", "fallback", 2)
    assert (primary.call_count, fallback.call_count) == (1, 1)


async def test_404_goes_straight_to_the_fallback(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get(URL).respond(404)
    fallback = router.get(ALT).respond(text="alt")
    result = await with_fallback(lambda: fetch(client), lambda: fetch(client, ALT), "c", "docs")
    assert result.source == "fallback" and fallback.call_count == 1


async def test_transient_failure_without_fallback_retries_the_primary_once(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    route = router.get(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, text="back")]
    )
    result = await with_fallback(lambda: fetch(client), None, "c", "docs")
    assert (result.value, result.source, result.attempts) == ("back", "primary", 2)
    assert route.call_count == 2


async def test_timeout_is_transient_and_gives_up_after_two_calls(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    route = router.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    result = await with_fallback(lambda: fetch(client), None, "claim", "price", backoff_s=0.01)
    assert route.call_count == 2
    assert result.source == "unverified" and not result.verified and result.attempts == 2
    assert result.evidence is not None and result.evidence.source_url == "UNVERIFIED"
    assert (result.evidence.claim, result.evidence.kind) == ("claim", "price")
    assert result.error is not None and "ReadTimeout" in result.error


async def test_permanent_failure_without_fallback_is_one_attempt(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    route = router.get(URL).respond(404)
    result = await with_fallback(lambda: fetch(client), None, "c", "docs")
    assert (result.source, result.attempts, route.call_count) == ("unverified", 1, 1)


async def test_both_attempts_failing_is_unverified_with_two_calls(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    a = router.get(URL).respond(500)
    b = router.get(ALT).respond(500)
    result = await with_fallback(lambda: fetch(client), lambda: fetch(client, ALT), "c", "docs")
    assert result.source == "unverified" and result.value is None
    assert a.call_count + b.call_count == 2


async def test_non_http_error_never_raises() -> None:
    async def boom() -> str:
        raise DisallowedSourceError("nope")

    result = await with_fallback(boom, None, "c", "docs")
    assert result.source == "unverified" and result.attempts == 1


def test_transient_classification() -> None:
    request = httpx.Request("GET", URL)

    def status(code: int) -> httpx.HTTPStatusError:
        return httpx.HTTPStatusError("x", request=request, response=httpx.Response(code))

    assert is_transient_failure(TimeoutError())
    assert is_transient_failure(httpx.ConnectError("x"))
    assert is_transient_failure(status(429))
    assert not is_transient_failure(status(404))
    assert not is_transient_failure(ValueError())


async def test_with_fallback_respects_retry_attempts_and_timeout(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    import asyncio

    route = router.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    zero = await with_fallback(lambda: fetch(client), None, "claim", "docs", retry_attempts=0)
    assert zero.source == "unverified" and zero.attempts == 1 and route.call_count == 1

    many = await with_fallback(lambda: fetch(client), None, "claim", "docs", retry_attempts=2)
    assert many.source == "unverified" and many.attempts == 3 and route.call_count == 4

    async def slow() -> str:
        await asyncio.sleep(0.05)
        return "late"

    timed_out = await with_fallback(slow, None, "claim", "docs", retry_attempts=1, timeout_s=0.01)
    assert timed_out.source == "unverified" and timed_out.attempts == 2
    assert timed_out.error is not None and "TimeoutError" in timed_out.error
