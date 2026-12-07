from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import respx
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.grounding.evidence import load_vendors
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.source_map import SourceMap, load_source_maps
from csa.grounding.tools import GroundingTools
from csa.memory.store import NS
from csa.schemas.decision import Alternative, DecisionRecord, Evidence
from tests.conftest import REPO_ROOT

STRIP = ["_gl", "gclid", "gbraid", "wbraid", "fbclid", "msclkid", "utm_*"]
VENDORS = load_vendors(REPO_ROOT / "config" / "vendors.yaml")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
RUN_PAGE = "https://cloud.google.com/run/docs"
MODEL_PAGE = "https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro"


@pytest.fixture
def gcp_map() -> SourceMap:
    return SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")


@pytest.fixture
def source_maps() -> dict[str, SourceMap]:
    return load_source_maps(REPO_ROOT / "config" / "sources")


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def client() -> Any:
    async with httpx.AsyncClient() as c:
        yield c


def docs_tool(text: str) -> BaseTool:
    async def search_documents(query: str) -> str:
        """Docs search."""
        return text

    return StructuredTool.from_function(coroutine=search_documents, name="search_documents")


async def no_token() -> str:
    return "token"


@pytest.fixture
def make_tools(s: Settings, source_maps: dict[str, SourceMap], client: httpx.AsyncClient) -> Any:
    def build(docs_text: str | None = None, settings: Settings | None = None) -> GroundingTools:
        backend = GcpBackend(
            "test-key",
            client,
            docs_tools=[docs_tool(docs_text)] if docs_text is not None else [],
            token_provider=no_token,
        )
        return GroundingTools(
            settings or s,
            cloud="gcp",
            backend=backend,
            source_maps=source_maps,
            vendors=VENDORS,
            client=client,
            clock=lambda: NOW,
        )

    return build


def evidence(url: str = RUN_PAGE, kind: str = "docs", **fields: Any) -> Evidence:
    return Evidence.model_validate(
        {"claim": "c", "source_url": url, "retrieved_at": NOW, "kind": kind, **fields}
    )


def record(**fields: Any) -> DecisionRecord:
    base: dict[str, Any] = {
        "id": "r1",
        "stage": "design",
        "layer": "compute_model",
        "question": "q",
        "chosen": "Cloud Run",
        "provider": "gcp",
        "launch_stage": "ga",
        "why": "w",
        "alternatives": [
            Alternative(name="GKE Autopilot", why_rejected="x"),
            Alternative(name="Compute Engine", why_rejected="y"),
        ],
        "flips_when": "f",
        "how": "h",
        "who": "w",
        "evidence": [evidence()],
        "requirement_ids": ["REQ-1"],
    }
    return DecisionRecord.model_validate({**base, **fields})


async def ledger(
    store: InMemoryStore, *urls: str, org: str = "default", project: str = "p1"
) -> None:
    for url in urls:
        await store.aput(
            NS.evidence(org, project),
            hashlib.sha256(url.encode()).hexdigest(),
            {"url": url, "sha256": "x", "retrieved_at": NOW.isoformat(), "tier": "official"},
        )
