from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
import respx
import yaml
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.memory.store import NS
from csa.standards.conformance import impacted_by_standards
from csa.standards.model import load_pack
from tests.fakes import FakeAgentRunner

REPO = Path(__file__).resolve().parents[2]
URL = "https://www.owasp-test.org/top10"
ORG = "default"


def _load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_packs", REPO / "standards/build_packs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_packs"] = module
    spec.loader.exec_module(module)
    return module


bp = _load_builder()


def page(body: str) -> str:
    return f"<html><body><h1>Top 10</h1><p>{body}</p></body></html>"


def extracted(*ids: str, source_url: str = URL) -> Any:
    return bp.ExtractedControls(
        controls=[
            bp.ExtractedControl(
                id=i, title=f"Title {i}", summary=f"Summary {i}", applies_to=["secrets"],
                source_url=source_url, severity="must" if i == "A01" else "should",
            )
            for i in ids
        ]
    )  # fmt: skip


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    out = tmp_path / "standards"
    out.mkdir()
    catalog = {
        "version": 1,
        "defaults": {"extract_chunk_chars": 40000},
        "packs": [
            {
                "id": "owasp-test", "name": "OWASP test", "version": "2021",
                "owner_role": "ciso", "stages": ["cloud_design"], "access": "summary_only",
                "hosts": ["www.owasp-test.org"],
                "sources": [{"url": URL, "media_type": "text/html"}],
            }
        ],
    }  # fmt: skip
    (out / "sources.yaml").write_text(yaml.safe_dump(catalog))
    return out


async def go(
    command: str, out_dir: Path, runner: FakeAgentRunner, store: InMemoryStore, s: Settings
) -> Any:
    async with httpx.AsyncClient() as client:
        return await bp.run(
            command, [], settings=s, runner=runner, client=client, store=store,
            out_dir=out_dir, raw_dir=out_dir / "raw",
            now=datetime(2026, 12, 4, tzinfo=UTC),
        )  # fmt: skip


@respx.mock
async def test_build_downloads_hashes_extracts_and_writes_the_pack(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    respx.get(URL).respond(200, text=page("v1"))
    runner = FakeAgentRunner({"document_extractor": [extracted("A01", "owasp-test:A02")]})
    summary = await go("build", out_dir, runner, store, s)
    assert summary.built == ["owasp-test"] and summary.failed == {}
    assert summary.summary_only == ["owasp-test"]
    pack = load_pack(out_dir / "owasp-test.yaml")
    assert [c.id for c in pack.controls] == ["owasp-test:A01", "owasp-test:A02"]
    assert pack.controls[0].severity == "must" and pack.regime is None
    [doc] = pack.sources
    assert doc.url == URL and len(doc.sha256) == 64 and doc.retrieved_at.year == 2026
    assert (out_dir / "raw" / "owasp-test").glob("*.html")
    assert "Top 10" in runner.calls[0][2] and "summary only" in runner.calls[0][2]


@respx.mock
async def test_a_control_citing_an_off_host_url_fails_the_pack(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    respx.get(URL).respond(200, text=page("v1"))
    runner = FakeAgentRunner(
        {"document_extractor": [extracted("A01", source_url="https://medium.com/x")]}
    )
    summary = await go("build", out_dir, runner, store, s)
    assert "owasp-test" in summary.failed and "medium.com" in summary.failed["owasp-test"]
    assert not (out_dir / "owasp-test.yaml").exists()


@respx.mock
async def test_a_redirect_off_the_standards_host_fails_the_pack(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    respx.get(URL).respond(302, headers={"location": "https://login.example.com/sso"})
    summary = await go("build", out_dir, FakeAgentRunner({}), store, s)
    assert "owasp-test" in summary.failed


@respx.mock
async def test_refresh_with_unchanged_sources_rebuilds_nothing(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    respx.get(URL).respond(200, text=page("v1"))
    await go(
        "build", out_dir, FakeAgentRunner({"document_extractor": [extracted("A01")]}), store, s
    )
    again = await go("refresh", out_dir, FakeAgentRunner({}), store, s)
    assert again.unchanged == ["owasp-test"] and again.built == []
    assert await store.asearch(NS.standards_changes(ORG)) == []


@respx.mock
async def test_refresh_detects_a_changed_hash_and_flags_the_design_that_cites_it(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    route = respx.get(URL).respond(200, text=page("v1"))
    first = FakeAgentRunner({"document_extractor": [extracted("A01", "A02", "A03")]})
    await go("build", out_dir, first, store, s)
    old = load_pack(out_dir / "owasp-test.yaml")
    created = datetime(2020, 1, 1, tzinfo=UTC)
    await store.aput(
        NS.versions(ORG, "proj-1"),
        "v1",
        {
            "version": 1,
            "created_at": created.isoformat(),
            "conformance": [
                {"pack_id": "owasp-test", "control_id": cid, "status": "met", "linked_ids": ["D-1"]}
                for cid in ("owasp-test:A01", "owasp-test:A03")
            ],
        },
    )
    route.respond(200, text=page("v2"))
    edited = extracted("A01", "A02", "A04")
    edited = bp.ExtractedControls(
        controls=[
            c.model_copy(update={"summary": "Changed summary"}) if c.id == "A02" else c
            for c in edited.controls
        ]
    )
    second = FakeAgentRunner({"document_extractor": [edited]})
    summary = await go("refresh", out_dir, second, store, s)
    assert summary.changed == {"owasp-test": ["owasp-test:A02", "owasp-test:A03", "owasp-test:A04"]}
    new = load_pack(out_dir / "owasp-test.yaml")
    assert new.pack_build != old.pack_build
    logged = await store.aget(NS.standards_changes(ORG), "owasp-test")
    assert logged and logged.value["changes"][0]["control_ids"] == summary.changed["owasp-test"]
    assert await impacted_by_standards(store, ORG) == [("proj-1", ["owasp-test:A03"])]


@respx.mock
async def test_refresh_leaves_the_pack_untouched_when_its_changes_cannot_be_recorded(
    out_dir: Path, store: InMemoryStore, s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = respx.get(URL).respond(200, text=page("v1"))
    first = FakeAgentRunner({"document_extractor": [extracted("A01")]})
    await go("build", out_dir, first, store, s)
    before = (out_dir / "owasp-test.yaml").read_text()

    async def store_down(*_args: Any) -> None:
        raise ConnectionError("store down")

    monkeypatch.setattr(bp, "record_standards_changes", store_down)
    route.respond(200, text=page("v2"))
    second = FakeAgentRunner({"document_extractor": [extracted("A01", "A02")]})
    summary = await go("refresh", out_dir, second, store, s)
    assert "store down" in summary.failed["owasp-test"]
    assert (out_dir / "owasp-test.yaml").read_text() == before


def test_refresh_refuses_without_a_persistent_store(
    s: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert s.secrets.postgres_uri is None
    monkeypatch.setenv("CSA_LIVE", "1")
    monkeypatch.setattr(bp, "load_settings", lambda: s)

    async def must_not_run(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("refresh ran without a persistent store")

    monkeypatch.setattr(bp, "run", must_not_run)
    assert bp.main(["refresh"]) == 2
    assert "CSA_POSTGRES_URI" in capsys.readouterr().out


def test_live_gate_refuses_without_csa_live(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CSA_LIVE", raising=False)
    assert bp.main(["build"]) == 2
    assert "CSA_LIVE=1" in capsys.readouterr().out


@respx.mock
async def test_an_empty_or_challenge_response_fails_the_pack(
    out_dir: Path, store: InMemoryStore, s: Settings
) -> None:
    respx.get(URL).respond(202, content=b"")
    summary = await go("build", out_dir, FakeAgentRunner({}), store, s)
    assert "HTTP 202" in summary.failed["owasp-test"]
