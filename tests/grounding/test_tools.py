from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import ValidationError

from csa.config import Settings, load_settings
from csa.grounding.tools import GroundingTools, judge_claim
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import MODEL_PAGE, RUN_PAGE, VENDORS

MakeTools = Callable[..., GroundingTools]
CLAIM = "Gemini 2.5 Pro has a 1048576 token context window"
SEARCH_HIT = f"result: {MODEL_PAGE} and https://medium.com/x"
COMMUNITY = "https://medium.com/gemini-context"
COMMUNITY_HTML = (
    "<meta name='author' content='Ada'><meta name='date' content='2026-11-01'><p>blog</p>"
)


async def call(tools: GroundingTools, role: str, name: str, **args: Any) -> str:
    [tool] = [t for t in tools.as_langchain_tools(role) if t.name == name]
    return str(await tool.ainvoke(args))


def test_judge_claim_verdicts() -> None:
    page = "Gemini 2.5 Pro: context window of 1,048,576 tokens."
    assert judge_claim(CLAIM, page, 0.6) == "confirms"
    assert judge_claim(CLAIM, "Gemini 2.5 Pro context window of 32000 tokens", 0.6) == "conflicts"
    assert judge_claim(CLAIM, "Cloud Run pricing per vCPU-second", 0.6) == "silent"
    assert (
        judge_claim("Cloud Run supports gen2 execution", "Cloud Run gen2 execution", 0.6)
        == "confirms"
    )
    assert judge_claim("Cloud Run supports gen2 execution", "Cloud Run only", 0.6) == "silent"
    assert judge_claim("a 5 b", "anything", 0.6) == "silent"


async def test_verify_claim_confirmed_conflicting_and_unconfirmed(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(COMMUNITY).respond(text=COMMUNITY_HTML)

    router.get(MODEL_PAGE).respond(text="Gemini 2.5 Pro context window: 1,048,576 tokens")
    confirmed = await make_tools(SEARCH_HIT).verify(CLAIM, "model", COMMUNITY)
    assert (confirmed.tier, confirmed.verification) == ("official", "verified")
    assert str(confirmed.source_url) == MODEL_PAGE and confirmed.corroborated_by == [COMMUNITY]

    router.get(MODEL_PAGE).respond(text="Gemini 2.5 Pro context window: 32000 tokens")
    conflict = await make_tools(SEARCH_HIT).verify(CLAIM, "model", COMMUNITY)
    assert (conflict.tier, conflict.verification) == ("official", "conflicts_official")
    assert str(conflict.source_url) == MODEL_PAGE

    router.get(MODEL_PAGE).respond(text="Cloud Run pricing page")
    unconfirmed = await make_tools(SEARCH_HIT).verify(CLAIM, "model", COMMUNITY)
    assert (unconfirmed.tier, unconfirmed.verification) == ("community", "community_unverified")
    assert (unconfirmed.author, str(unconfirmed.published_at)) == ("Ada", "2026-11-01")
    assert str(unconfirmed.source_url) == COMMUNITY


async def test_verify_claim_without_provenance_or_docs_is_unverified(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(COMMUNITY).respond(text="<p>no author or date</p>")
    no_provenance = await make_tools("nothing here").verify(CLAIM, "model", COMMUNITY)
    assert no_provenance.source_url == "UNVERIFIED"
    no_docs = await make_tools().verify(CLAIM, "model", None)
    assert no_docs.source_url == "UNVERIFIED" and no_docs.kind == "model"


async def test_verify_claim_tool_returns_evidence_json(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(MODEL_PAGE).respond(text="Gemini 2.5 Pro 1048576 token context window")
    out = json.loads(
        await call(
            make_tools(SEARCH_HIT),
            "gcp_lead",
            "verify_claim",
            claim=CLAIM,
            kind="model",
            community_url=COMMUNITY,
        )  # fmt: skip
    )
    assert out["source_url"] == MODEL_PAGE and out["corroborated_by"] == [COMMUNITY]


async def test_verify_skips_unreadable_official_pages(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(MODEL_PAGE).respond(404)
    ev = await make_tools(SEARCH_HIT).verify(CLAIM, "model", None)
    assert ev.source_url == "UNVERIFIED"


async def test_verify_reads_official_pages_in_search_ranking_order(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    base = "https://cloud.google.com/vertex-ai/generative-ai/docs/models"
    ranked = [f"{base}/z-first", f"{base}/c", f"{base}/b", f"{base}/a-last"]
    hits = " ".join([ranked[0], ranked[1], ranked[0], ranked[2], ranked[3]])
    router.get(ranked[0]).respond(text="Gemini 2.5 Pro context window: 1,048,576 tokens")
    for url in ranked[1:]:
        router.get(url).respond(text="Cloud Run pricing page")
    ev = await make_tools(hits).verify(CLAIM, "model", None)
    assert str(ev.source_url) == ranked[0]
    assert [str(c.request.url) for c in router.calls] == [ranked[0]]


def test_tools_follow_the_role_policy(make_tools: MakeTools) -> None:
    tools = make_tools()
    names = {t.name for t in tools.as_langchain_tools("gcp_lead")}
    assert {"search_gcp_docs", "fetch_official_page", "gcp_price_lookup", "gcp_model_catalog",
            "oss_project_info", "source_map_lookup", "web_search", "fetch_community_page",
            "verify_claim", "search_documents", "search_standards",
            "browse_docs"} == names  # fmt: skip
    assert {t.name for t in tools.as_langchain_tools("ciso")} == {
        "search_documents", "search_standards", "source_map_lookup", "search_gcp_docs",
        "fetch_official_page", "browse_docs",
    }  # fmt: skip
    assert tools.as_langchain_tools("no_such_role") == []


async def test_stub_tools_return_empty_lists(make_tools: MakeTools) -> None:
    tools = make_tools()
    assert await call(tools, "gcp_lead", "search_documents", query="x") == "[]"
    assert await call(tools, "gcp_lead", "search_standards", query="x") == "[]"


async def test_search_gcp_docs_tool(make_tools: MakeTools) -> None:
    assert await call(make_tools("hit"), "ciso", "search_gcp_docs", query="q") == "hit"
    assert "UNVERIFIED" in await call(make_tools(), "ciso", "search_gcp_docs", query="q")


async def test_fetch_official_page_tool(router: respx.MockRouter, make_tools: MakeTools) -> None:
    router.get(RUN_PAGE).respond(text="<p>Cloud Run docs</p>")
    page = await call(make_tools(), "ciso", "fetch_official_page", url=RUN_PAGE, query="run docs")
    out = json.loads(page)
    assert out["passages"][0]["text"] == "Cloud Run docs" and out["url"] == RUN_PAGE
    off = await call(
        make_tools(), "ciso", "fetch_official_page", url="https://medium.com/p", query="run docs"
    )
    assert json.loads(off)["status"] == "UNVERIFIED"


async def test_fetch_official_page_tool_requires_a_query_and_pages_by_offset(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(RUN_PAGE).respond(text="<p>Cloud Run docs</p>")
    with pytest.raises(ValidationError):
        await call(make_tools(), "ciso", "fetch_official_page", url=RUN_PAGE)
    with pytest.raises(ValidationError):
        await call(make_tools(), "ciso", "fetch_official_page", url=RUN_PAGE, query="")
    read = await call(
        make_tools(), "ciso", "fetch_official_page", url=RUN_PAGE, query="x y z", offset=6
    )
    assert json.loads(read)["text"] == "Run docs"


async def test_fetch_official_page_tool_returns_passages_for_a_query(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    filler = "".join(f"<p>Intro paragraph {i} on concepts.</p>" for i in range(400))
    router.get(RUN_PAGE).respond(text=f"{filler}<p>Maximum request timeout is 60 minutes.</p>")
    out = json.loads(
        await call(
            make_tools(), "ciso", "fetch_official_page", url=RUN_PAGE, query="request timeout"
        )
    )
    assert any("60 minutes" in p["text"] for p in out["passages"])
    assert len(json.dumps(out)) < 4000


async def test_fetch_official_page_tool_reads_vendor_hosts(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get("https://docs.grafana.com/intro").respond(text="grafana")
    out = json.loads(
        await call(
            make_tools(),
            "ciso",
            "fetch_official_page",
            url="https://docs.grafana.com/intro",
            query="grafana",
        )
    )
    assert out["passages"][0]["text"] == "grafana"


async def test_price_lookup_filters_and_reports_unknown_service(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    base = "https://cloudbilling.googleapis.com/v1"
    router.get(f"{base}/services").respond(
        json={"services": [{"name": "services/A", "displayName": "Cloud Run"}]}
    )
    router.get(f"{base}/services/A/skus").respond(
        json={
            "skus": [
                {
                    "skuId": "1",
                    "description": "CPU Allocation Time",
                    "serviceRegions": ["us-central1"],
                },
                {"skuId": "2", "description": "Memory", "serviceRegions": ["us-central1"]},
                {"skuId": "3", "description": "CPU", "serviceRegions": ["asia-east1"]},
            ]
        }
    )
    tools = make_tools()
    out = json.loads(
        await call(
            tools,
            "gcp_lead",
            "gcp_price_lookup",
            service="Cloud Run",
            region="us-central1",
            query="cpu",
        )
    )
    assert [s["skuId"] for s in out["skus"]] == ["1"] and out["total_matches"] == 1
    assert out["source_url"] == f"{base}/services/A"
    missing = json.loads(await call(tools, "gcp_lead", "gcp_price_lookup", service="Nope"))
    assert missing["status"] == "NOT_FOUND"


async def test_model_catalog_tool_and_fallback_page(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    catalog = "https://aiplatform.googleapis.com/v1beta1/publishers/google/models"
    router.get(catalog).mock(
        side_effect=[
            httpx.Response(200, json={"publisherModels": [
                {"name": "publishers/google/models/gemini-2.5-pro", "launchStage": "GA"},
                {"name": "publishers/google/models/imagen-4", "launchStage": "GA"},
            ]}),
            httpx.Response(503),
        ]
    )  # fmt: skip
    versions = router.get(
        "https://cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions"
    ).respond(text="versions page")
    tools = make_tools()
    listed = json.loads(await call(tools, "gcp_lead", "gcp_model_catalog", model="gemini"))
    assert [m["model_id"] for m in listed] == ["gemini-2.5-pro"]
    fell_back = json.loads(await call(tools, "gcp_lead", "gcp_model_catalog"))
    assert fell_back["text"] == "versions page" and versions.call_count == 1


async def test_oss_tool_routes_by_shape(router: respx.MockRouter, make_tools: MakeTools) -> None:
    router.get("https://pypi.org/pypi/httpx/json").respond(
        json={"info": {"name": "httpx", "version": "1", "license": "BSD"}, "urls": []}
    )
    tools = make_tools()
    assert (
        json.loads(await call(tools, "ideation", "oss_project_info", project="httpx"))["name"]
        == "httpx"
    )
    bad = json.loads(await call(tools, "ideation", "oss_project_info", project="a/b/c"))
    assert bad["status"] == "UNVERIFIED"


async def test_source_map_lookup_tool(make_tools: MakeTools) -> None:
    tools = make_tools()
    out = json.loads(
        await call(tools, "ciso", "source_map_lookup", area="quotas_limits", product="run")
    )
    assert "https://cloud.google.com/run/quotas" in {e["url_pattern"] for e in out}
    assert json.loads(await call(tools, "ciso", "source_map_lookup", area="bogus"))["status"] == (
        "UNKNOWN_AREA"
    )


def with_search(tmp_path: Path, provider: str, blocked: str = "[]") -> Settings:
    env = {
        "GOOGLE_API_KEY": "k", "GOOGLE_CLOUD_PROJECT": "p",
        "CSA__MODELS__REASONING": "a:b", "CSA__MODELS__FAST": "a:c",
        "CSA__MODELS__EMBEDDING_MODEL": "a:e", "CSA__MODELS__EMBEDDING_DIMS": "8",
        "CSA__GROUNDING__WEB_SEARCH__PROVIDER": provider, "CSA_WEB_SEARCH_API_KEY": "search-key",
        "CSA__GROUNDING__COMMUNITY__BLOCK_HOSTS": blocked,
    }  # fmt: skip
    return load_settings(REPO_ROOT / "config" / "csa.yaml", env)


async def test_web_search_labels_tiers_and_blocks_hosts(
    router: respx.MockRouter, make_tools: MakeTools, tmp_path: Path
) -> None:
    route = router.post("https://api.tavily.com/search").respond(
        json={"results": [
            {"title": "t1", "url": "https://cloud.google.com/run/docs", "content": "c"},
            {"title": "t2", "url": "https://grafana.com/docs", "content": "c"},
            {"title": "t3", "url": "https://medium.com/p", "content": "c",
             "published_date": "2026-01-01"},
            {"title": "t4", "url": "https://spam.example.com/p", "content": "c"},
        ]}
    )  # fmt: skip
    tools = make_tools(settings=with_search(tmp_path, "tavily", '["spam.example.com"]'))
    out = json.loads(await call(tools, "gcp_lead", "web_search", query="cloud run"))
    assert [(r["url"], r["tier"]) for r in out] == [
        ("https://cloud.google.com/run/docs", "official"),
        ("https://grafana.com/docs", "vendor"),
        ("https://medium.com/p", "community"),
    ]
    assert route.calls[0].request.headers["authorization"] == "Bearer search-key"


async def test_web_search_exa_and_unconfigured(
    router: respx.MockRouter, make_tools: MakeTools, tmp_path: Path
) -> None:
    router.post("https://api.exa.ai/search").respond(
        json={"results": [{"title": "t", "url": "https://dev.to/p", "publishedDate": "2026-01-01"}]}
    )
    exa = make_tools(settings=with_search(tmp_path, "exa"))
    out = json.loads(await call(exa, "gcp_lead", "web_search", query="q"))
    assert out[0]["tier"] == "community" and out[0]["published"] == "2026-01-01"
    off = json.loads(await call(make_tools(), "gcp_lead", "web_search", query="q"))
    assert off["status"] == "UNVERIFIED"


def test_unknown_search_provider_fails_at_construction(
    make_tools: MakeTools, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="unknown web search provider"):
        make_tools(settings=with_search(tmp_path, "bing"))


async def test_fetch_community_page_tool(
    router: respx.MockRouter, make_tools: MakeTools, tmp_path: Path
) -> None:
    router.get(COMMUNITY).respond(text=COMMUNITY_HTML)
    tools = make_tools(settings=with_search(tmp_path, "tavily", '["spam.example.com"]'))
    out = json.loads(
        await call(tools, "gcp_lead", "fetch_community_page", url=COMMUNITY, query="blog")
    )
    assert (out["author"], out["published_at"]) == ("Ada", "2026-11-01")
    blocked = json.loads(
        await call(
            tools, "gcp_lead", "fetch_community_page", url="https://spam.example.com/x", query="x y"
        )
    )
    assert blocked["status"] == "BLOCKED"


async def test_refetch_reads_official_and_community_pages(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get(RUN_PAGE).respond(text="run")
    router.get(COMMUNITY).respond(404)
    tools = make_tools()
    page = await tools.refetch(RUN_PAGE)
    assert page is not None and page.text == "run"
    assert await tools.refetch(COMMUNITY) is None


async def test_catalog_models_none_when_unreadable(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    router.get("https://aiplatform.googleapis.com/v1beta1/publishers/google/models").respond(500)
    assert await make_tools().catalog_models() is None


async def test_service_names_lowercased_or_none_when_unreadable(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    route = router.get("https://cloudbilling.googleapis.com/v1/services")
    route.respond(json={"services": [{"name": "services/A", "displayName": "Cloud Run"}]})
    assert await make_tools().service_names() == {"cloud run"}
    route.respond(500)
    assert await make_tools().service_names() is None


async def test_create_builds_client_and_survives_missing_mcp(
    s: Settings, source_maps: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from csa.grounding import tools as tools_module

    async def unreachable(api_key: str) -> list[Any]:
        raise ConnectionError("mcp down")

    async def unreachable_aws() -> list[Any]:
        raise ConnectionError("mcp down")

    monkeypatch.setattr(tools_module, "load_gcp_docs_tools", unreachable)
    monkeypatch.setattr(tools_module, "load_azure_docs_tools", unreachable_aws)
    monkeypatch.setattr(tools_module, "load_aws_docs_tools", unreachable_aws)
    boxes = await GroundingTools.create_all(s, source_maps=source_maps, vendors={})
    tools = boxes["gcp"]
    assert set(boxes) == {"gcp", "aws", "azure"}
    assert "UNVERIFIED" in await call(tools, "ciso", "search_gcp_docs", query="q")
    assert "UNVERIFIED" in str(await boxes["aws"]["search_aws_docs"].ainvoke({"query": "q"}))
    assert "UNVERIFIED" in str(await boxes["azure"]["search_azure_docs"].ainvoke({"query": "q"}))
    await tools.aclose()


def test_tools_are_looked_up_by_name(make_tools: Any) -> None:
    tools = make_tools()
    assert "search_documents" in tools and "nope" not in tools
    assert tools["search_standards"].name == "search_standards"


async def test_search_documents_reads_the_stored_documents(
    make_tools: MakeTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgraph.store.memory import InMemoryStore

    from csa.memory.store import NS
    from tests.fakes import FakeEmbeddings

    store = InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})
    value = {"doc_id": "d1", "source": "sop.md", "text": "rotate secrets every 90 days"}
    await store.aput(NS.org_docs("default"), "d1:00000", value, index=["text"])
    monkeypatch.setattr("csa.grounding.tools.get_store", lambda: store)

    hits = json.loads(await call(make_tools(), "ciso", "search_documents", query="rotate secrets"))

    assert hits == [value]


async def test_search_documents_reports_a_store_failure(
    make_tools: MakeTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        async def asearch(self, *_: Any, **__: Any) -> None:
            raise ConnectionError("down")

    monkeypatch.setattr("csa.grounding.tools.get_store", lambda: Broken())

    out = await call(make_tools(), "ciso", "search_documents", query="x")

    assert json.loads(out)["status"] == "UNVERIFIED"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"AWS_REGION": "eu-west-1"}, "eu-west-1"),
        ({"AWS_REGION": "eu-west-1", "AWS_DEFAULT_REGION": "ap-south-1"}, "eu-west-1"),
        ({"AWS_DEFAULT_REGION": "ap-south-1"}, "ap-south-1"),
        ({}, "us-east-1"),
    ],
)
def test_bedrock_region_honours_aws_region(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: str
) -> None:
    from csa.grounding.tools import bedrock_region

    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "AWS_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert bedrock_region() == expected


async def test_search_standards_reads_library_and_imported_sops(
    make_tools: MakeTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgraph.store.memory import InMemoryStore

    from csa.memory.store import NS
    from tests.fakes import FakeEmbeddings

    store = InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings()})
    await store.aput(
        NS.org_docs("default"),
        "sop-1",
        {"text": "rotate customer encryption keys every 90 days", "source": "sop.md"},
        index=["text"],
    )
    monkeypatch.setattr("csa.grounding.tools.get_store", lambda: store)

    raw = await call(make_tools(), "gcp_lead", "search_standards", query="encryption")
    hits = json.loads(raw)
    assert isinstance(hits, list) and hits
    assert any(h.get("kind") == "sop" and h.get("source") == "sop.md" for h in hits)


async def test_gcp_backend_public_pricing_fallback_without_api_key(
    router: respx.MockRouter, client: httpx.AsyncClient
) -> None:
    from csa.grounding.gcp_backend import GcpBackend

    url = "https://cloud.google.com/run/pricing"
    router.get(url).respond(
        200,
        text=(
            "<html><body><h1>Cloud Run pricing</h1>"
            "<p>CPU (Tier 1)</p><p>$0.00002400</p><p>per vCPU-second</p>"
            "<p>Memory</p><p>$0.00000250</p><p>per GiB-second</p>"
            "</body></html>"
        ),
    )
    backend = GcpBackend("", client)
    out = json.loads(await backend.price_lookup("Cloud Run", "us-central1", "vCPU", 5))
    assert out["mode"] == "public_pricing_page"
    assert out["source_url"] == url
    assert out["query_matched"] is True and out["total_matches"] == 1
    assert "$0.00002400" in out["excerpts"][0]
    assert await backend.service_names() is None


async def test_grounding_tools_honors_config_retry_attempts(
    router: respx.MockRouter,
    default_yaml: Path,
    full_env: dict[str, str],
    source_maps: Any,
) -> None:
    from csa.grounding.azure_backend import AzureBackend

    cfg = load_settings(default_yaml, {**full_env, "CSA__GROUNDING__RETRY_ATTEMPTS": "0"})
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    router.get(RUN_PAGE).mock(side_effect=handler)
    async with httpx.AsyncClient() as c:
        tools = GroundingTools(
            cfg,
            cloud="gcp",
            backend=AzureBackend(c),
            source_maps=source_maps,
            vendors=VENDORS,
            client=c,
        )
        out = json.loads(
            await call(tools, "gcp_lead", "fetch_official_page", url=RUN_PAGE, query="run")
        )
    assert out["status"] == "UNVERIFIED" and calls == 1


async def test_a_page_is_fetched_once_per_process_however_many_callers_read_it(
    router: respx.MockRouter, make_tools: MakeTools
) -> None:
    import asyncio

    route = router.get(MODEL_PAGE).respond(text="Gemini 2.5 Pro context window: 1,048,576 tokens")
    tools = make_tools()
    pages = await asyncio.gather(*(tools.refetch(MODEL_PAGE) for _ in range(4)))
    await tools.refetch(MODEL_PAGE)
    assert route.call_count == 1 and all(p is not None for p in pages)
