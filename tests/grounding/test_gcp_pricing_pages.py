import httpx

from csa.grounding.gcp_pricing import GcpPricingClient


async def test_a_repeated_page_token_ends_paging() -> None:
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200, json={"services": [{"name": f"services/{calls}"}], "nextPageToken": "same"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        services = await GcpPricingClient("k", client).list_services()
    assert calls == 2 and len(services) == 2


async def test_a_cycle_of_page_tokens_ends_paging() -> None:
    tokens = iter(["a", "b", "a", "b", "a", "b"])
    calls = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = {"services": [{"name": f"services/{calls}"}], "nextPageToken": next(tokens)}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        await GcpPricingClient("k", client).list_services()
    assert calls == 3
