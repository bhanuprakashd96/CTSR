from __future__ import annotations

import hashlib

import httpx
import pytest
import respx

from csa.grounding.fetch import (
    DisallowedSourceError,
    cached_embedder,
    check_links,
    extract_provenance,
    fetch_community_page,
    fetch_official_page,
    html_to_text,
    page_json,
    select_passages,
)
from csa.grounding.gcp_models import GcpModelCatalog
from csa.grounding.gcp_pricing import GcpPricingClient
from csa.grounding.oss import OssClient

ALLOWED = frozenset({"cloud.google.com"})
HTML = (
    "<html><head><meta name='author' content='Ada L'>"
    '<meta property="article:published_time" content="2026-03-01T10:00:00Z">'
    "<style>x{}</style></head><body><script>var a=1</script><h1>Title</h1><p>Body text</p>"
    "</body></html>"
)


async def test_fetch_official_page_returns_text_hash_and_time(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://cloud.google.com/run/docs").respond(text=HTML)
    page = await fetch_official_page(
        "https://cloud.google.com/run/docs", client=client, allowed=ALLOWED
    )
    assert page.text == "Title\nBody text"
    assert page.sha256 == hashlib.sha256(HTML.encode()).hexdigest()
    assert page.retrieved_at.tzinfo is not None and page.author is None


async def test_redirects_are_followed_only_within_allowed_hosts(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://cloud.google.com/a").respond(302, headers={"location": "/b"})
    router.get("https://cloud.google.com/b").respond(text="ok")
    router.get("https://cloud.google.com/evil").respond(
        302, headers={"location": "https://evil.example.com/x"}
    )
    evil = router.get("https://evil.example.com/x").respond(text="pwned")
    page = await fetch_official_page("https://cloud.google.com/a", client=client, allowed=ALLOWED)
    assert page.text == "ok" and page.url == "https://cloud.google.com/b"
    with pytest.raises(DisallowedSourceError):
        await fetch_official_page("https://cloud.google.com/evil", client=client, allowed=ALLOWED)
    assert not evil.called


@pytest.mark.parametrize("url", ["https://medium.com/p", "http://cloud.google.com/run/docs"])
async def test_disallowed_host_or_scheme_makes_no_request(
    router: respx.MockRouter, client: httpx.AsyncClient, url: str
) -> None:
    with pytest.raises(DisallowedSourceError):
        await fetch_official_page(url, client=client, allowed=ALLOWED)
    assert router.calls.call_count == 0


async def test_redirect_loop_is_cut_off(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://cloud.google.com/loop").respond(302, headers={"location": "/loop"})
    with pytest.raises(DisallowedSourceError, match="too many redirects"):
        await fetch_official_page("https://cloud.google.com/loop", client=client, allowed=ALLOWED)


async def test_error_status_raises(router: respx.MockRouter, client: httpx.AsyncClient) -> None:
    router.get("https://cloud.google.com/x").respond(503)
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_official_page("https://cloud.google.com/x", client=client, allowed=ALLOWED)


async def test_community_page_extracts_author_and_date(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://medium.com/p").respond(text=HTML)
    page = await fetch_community_page("https://medium.com/p", client=client)
    assert (page.author, str(page.published_at)) == ("Ada L", "2026-03-01")
    with pytest.raises(DisallowedSourceError):
        await fetch_community_page("http://medium.com/p", client=client)


def test_provenance_from_json_ld_and_absence() -> None:
    ld = (
        '<script type="application/ld+json">'
        '{"author": {"@type":"Person","name":"Bo"}, "datePublished": "2026-01-02"}</script>'
    )
    author, published = extract_provenance(ld)
    assert (author, str(published)) == ("Bo", "2026-01-02")
    assert extract_provenance("<p>nothing</p>") == (None, None)
    assert extract_provenance("<meta name='date' content='not a date'>") == (None, None)
    assert html_to_text("plain text") == "plain text"


async def test_page_json_truncates(router: respx.MockRouter, client: httpx.AsyncClient) -> None:
    router.get("https://cloud.google.com/x").respond(text="a" * 50)
    page = await fetch_official_page("https://cloud.google.com/x", client=client, allowed=ALLOWED)
    import json

    out = json.loads(page_json(page, 10))
    assert out["text"] == "a" * 10 and out["truncated"] is True


QUOTA_PAGE = "\n".join(
    [*(f"Overview paragraph {i} about Cloud Run concepts." for i in range(60)),
     "Quotas and limits",
     "Maximum request timeout is 60 minutes for Cloud Run services.",
     *(f"Pricing paragraph {i} about billing tiers." for i in range(60))]
)  # fmt: skip


async def test_select_passages_returns_matching_blocks_in_page_order() -> None:
    passages = await select_passages(QUOTA_PAGE, "Cloud Run request timeout limit", 400)
    assert passages and sum(len(p["text"]) for p in passages) <= 400
    assert any("60 minutes" in p["text"] for p in passages)
    assert [p["offset"] for p in passages] == sorted(p["offset"] for p in passages)
    assert QUOTA_PAGE[passages[0]["offset"] :].startswith(passages[0]["text"])
    assert await select_passages(QUOTA_PAGE, "zzz qqq", 400) == []


async def test_select_passages_matches_word_endings() -> None:
    passages = await select_passages(QUOTA_PAGE, "timeouts", 400)
    assert any("60 minutes" in p["text"] for p in passages)


PARAPHRASE = "how long may calls last"


async def _fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] if ("timeout" in t or "long" in t) else [0.0, 1.0] for t in texts]


async def test_select_passages_finds_a_paraphrase_with_embeddings() -> None:
    assert await select_passages(QUOTA_PAGE, PARAPHRASE, 400) == []
    passages = await select_passages(QUOTA_PAGE, PARAPHRASE, 400, _fake_embed)
    assert any("60 minutes" in p["text"] for p in passages)


async def test_select_passages_falls_back_to_words_when_embedding_fails() -> None:
    async def broken(texts: list[str]) -> list[list[float]]:
        raise ConnectionError("embedding service down")

    passages = await select_passages(QUOTA_PAGE, "request timeout", 400, broken)
    assert any("60 minutes" in p["text"] for p in passages)


async def test_cached_embedder_embeds_each_text_once() -> None:
    seen: list[str] = []

    async def counting(texts: list[str]) -> list[list[float]]:
        seen.extend(texts)
        return await _fake_embed(texts)

    embed = cached_embedder(counting, timeout_s=5)
    first = await embed(["a timeout", "b"])
    assert await embed(["b", "a timeout", "c"]) == [first[1], first[0], [0.0, 1.0]]
    assert seen == ["a timeout", "b", "c"]


async def test_page_json_query_pages_and_keeps_full_page_hash(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    import json

    router.get("https://cloud.google.com/run").respond(text=QUOTA_PAGE)
    page = await fetch_official_page("https://cloud.google.com/run", client=client, allowed=ALLOWED)
    passages = await select_passages(page.text, "request timeout", 400)
    hit = json.loads(page_json(page, 400, query="request timeout", passages=passages))
    assert "text" not in hit and any("60 minutes" in p["text"] for p in hit["passages"])
    assert hit["sha256"] == page.sha256 and hit["total_chars"] == len(page.text)

    miss = json.loads(page_json(page, 400, query="zzz"))
    assert miss["query_matched"] is False and miss["text"] == page.text[:400]
    assert "next_offset" in miss["hint"] and "same query" in miss["hint"]

    second = json.loads(page_json(page, 400, offset=400))
    assert second["text"] == page.text[400:800] and second["next_offset"] == 800
    last = json.loads(page_json(page, 400, offset=len(page.text) - 10))
    assert last["next_offset"] is None and last["truncated"] is False


async def test_check_links_reports_each_outcome(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://a.example.com/ok").respond(200)
    router.get("https://a.example.com/auth").respond(403)
    router.get("https://a.example.com/gone").respond(404)
    router.get("https://a.example.com/down").mock(side_effect=httpx.ConnectError("x"))
    result = await check_links(
        [f"https://a.example.com/{p}" for p in ("ok", "auth", "gone", "down")], client
    )
    assert result == {
        "https://a.example.com/ok": "ok",
        "https://a.example.com/auth": "ok",
        "https://a.example.com/gone": "404",
        "https://a.example.com/down": "ConnectError",
    }


BILLING = "https://cloudbilling.googleapis.com/v1"


async def test_pricing_paginates_and_uses_header_key(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    route = router.get(f"{BILLING}/services").mock(
        side_effect=[
            httpx.Response(
                200, json={"services": [{"name": "services/A", "displayName": "Cloud Run"}],
                           "nextPageToken": "t2"},
            ),
            httpx.Response(
                200, json={"services": [{"name": "services/B", "displayName": "Cloud Storage"}]}
            ),
        ]
    )  # fmt: skip
    pricing = GcpPricingClient("secret-key", client)
    services = await pricing.list_services()
    assert [s["name"] for s in services] == ["services/A", "services/B"]
    assert services[0]["source_url"] == f"{BILLING}/services/A"
    assert route.calls[1].request.url.params["pageToken"] == "t2"
    assert all("secret-key" not in str(c.request.url) for c in route.calls)
    assert route.calls[0].request.headers["x-goog-api-key"] == "secret-key"


async def test_find_service_ignores_case_and_missing(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get(f"{BILLING}/services").respond(
        json={"services": [{"name": "services/A", "displayName": "Cloud Run"}]}
    )
    pricing = GcpPricingClient("k", client)
    found = await pricing.find_service("cloud run")
    assert found is not None and found["name"] == "services/A"
    assert await pricing.find_service("Nope") is None


async def test_list_skus_filters_by_region_and_stamps_source(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    skus = [
        {"skuId": "1", "serviceRegions": ["us-central1"]},
        {"skuId": "2", "serviceRegions": ["europe-west1"]},
        {"skuId": "3", "serviceRegions": ["global"]},
    ]
    route = router.get(f"{BILLING}/services/A/skus").respond(json={"skus": skus})
    pricing = GcpPricingClient("k", client)
    got = await pricing.list_skus("services/A", region="us-central1")
    assert [s["skuId"] for s in got] == ["1", "3"]
    assert all(s["source_url"] == f"{BILLING}/services/A/skus" for s in got)
    assert route.calls[0].request.url.params["currencyCode"] == "USD"
    assert len(await pricing.list_skus("A")) == 3


async def test_catalog_parses_lifecycle_and_paginates(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    base = "https://aiplatform.googleapis.com/v1beta1/publishers/google/models"
    route = router.get(base).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "publisherModels": [
                        {"name": "publishers/google/models/gemini-2.5-pro", "versionId": "001",
                         "launchStage": "GA", "versionState": "VERSION_STATE_STABLE"},
                    ],
                    "nextPageToken": "n",
                },
            ),
            httpx.Response(
                200,
                json={"publisherModels": [{"name": "publishers/google/models/old-1",
                                           "launchStage": "DEPRECATED"}]},
            ),
        ]
    )  # fmt: skip

    async def token() -> str:
        return "tok"

    models = await GcpModelCatalog(client, token).list_publisher_models("google")
    assert [(m.model_id, m.launch_stage, m.version_state) for m in models] == [
        ("gemini-2.5-pro", "GA", "VERSION_STATE_STABLE"),
        ("old-1", "DEPRECATED", None),
    ]
    assert [m.is_retired_or_deprecated for m in models] == [False, True]
    assert models[0].source_url == f"{base}/gemini-2.5-pro"
    assert route.calls[0].request.headers["authorization"] == "Bearer tok"
    assert route.calls[1].request.url.params["pageToken"] == "n"


async def test_oss_pypi(router: respx.MockRouter, client: httpx.AsyncClient) -> None:
    router.get("https://pypi.org/pypi/langgraph/json").respond(
        json={
            "info": {"name": "langgraph", "version": "1.2.25", "license": "MIT"},
            "releases": {"1.2.25": [{"upload_time_iso_8601": "2026-11-20T10:00:00Z"}]},
        }
    )
    got = await OssClient(client).pypi("langgraph")
    assert got == {
        "name": "langgraph", "latest_version": "1.2.25", "released_at": "2026-11-20T10:00:00Z",
        "license": "MIT", "source_url": "https://pypi.org/project/langgraph/",
    }  # fmt: skip
    with pytest.raises(ValueError):
        await OssClient(client).pypi("../etc")


async def test_oss_github(router: respx.MockRouter, client: httpx.AsyncClient) -> None:
    router.get("https://api.github.com/repos/langchain-ai/langgraph").respond(
        json={"full_name": "langchain-ai/langgraph", "stargazers_count": 10, "open_issues_count": 3,
              "license": {"spdx_id": "MIT"}}
    )  # fmt: skip
    router.get("https://api.github.com/repos/langchain-ai/langgraph/commits").respond(
        json=[{"commit": {"committer": {"date": "2026-12-01T00:00:00Z"}}}]
    )
    got = await OssClient(client).github("langchain-ai/langgraph")
    assert got["last_commit_at"] == "2026-12-01T00:00:00Z"
    assert (got["stars"], got["open_issues"], got["license"]) == (10, 3, "MIT")
    assert got["source_url"] == "https://github.com/langchain-ai/langgraph"
    with pytest.raises(ValueError):
        await OssClient(client).github("no-slash")


async def test_oss_github_empty_repo_has_no_last_commit(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    router.get("https://api.github.com/repos/a/b").respond(
        json={"full_name": "a/b", "stargazers_count": 0, "open_issues_count": 0, "license": None}
    )
    router.get("https://api.github.com/repos/a/b/commits").respond(json=[])
    got = await OssClient(client).github("a/b")
    assert got["last_commit_at"] is None and got["license"] is None
