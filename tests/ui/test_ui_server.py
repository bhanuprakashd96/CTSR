from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from csa.cli import _parser
from csa.config import Settings, load_settings
from csa.ui.server import create_app


@pytest.fixture
def ui_settings(default_yaml: Path, full_env: dict[str, str], tmp_path: Path) -> Settings:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    env = {
        **full_env,
        "CSA__PATHS__DOCS_MAP": str(tmp_path / "docs_map.sqlite"),
        "CSA__OUTPUT_DIR": str(out_dir),
    }
    return load_settings(default_yaml, env)


class _SseStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _mock_transport(
    store_items: dict[str, dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    store = store_items if store_items is not None else {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/ok"):
            return httpx.Response(200, json={"ok": True})
        if url.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "nomic-embed-text:latest"}]})
        if "/store/items" in url and request.method == "GET":
            val = store.get("default.profile:current")
            return httpx.Response(200, json={"value": val} if val is not None else None)
        if "/store/items" in url and request.method == "PUT":
            body = json.loads(request.content)
            key = f"{'.'.join(body['namespace'])}:{body['key']}"
            store[key] = body["value"]
            return httpx.Response(204)
        if request.url.path == "/threads" and request.method == "POST":
            return httpx.Response(200, json={"thread_id": "thread-123"})
        if request.url.path == "/threads/thread-123/runs/stream":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_SseStream(
                    [
                        b'event: metadata\ndata: {"run_id": "run-1"}\n\n',
                        (
                            b'event: custom\n'
                            b'data: {"stage": "intake", "status": "done", "detail": "ok"}\n\n'
                        ),
                    ]
                ),
            )
        return httpx.Response(404, json={"detail": "not mocked"})

    return httpx.MockTransport(handler)


def test_static_pages_and_health(ui_settings: Settings) -> None:
    app = create_app(ui_settings, transport=_mock_transport())
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "CTSR Architect Studio" in home.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/favicon.svg").status_code == 200

        health = client.get("/api/health").json()
        assert health["ok"] is True
        assert health["langgraph"]["ok"] is True
        assert health["ollama"]["ok"] is True
        assert health["models"]["reasoning"] == "google_genai:reasoning-x"


def test_profile_roundtrip_and_validation(ui_settings: Settings) -> None:
    store: dict[str, dict[str, Any]] = {}
    app = create_app(ui_settings, transport=_mock_transport(store))
    with TestClient(app) as client:
        initial = client.get("/api/profile").json()
        assert initial["org_id"] == "default"
        assert initial["profile"]["approved_regions"] == []

        bad = client.put("/api/profile", json={"budget_monthly_usd": "not-a-number"})
        assert bad.status_code == 422

        updated = client.put(
            "/api/profile",
            json={
                "approved_regions": ["us-central1", "europe-west1"],
                "compliance": ["soc2"],
                "budget_monthly_usd": 2500.0,
            },
        )
        assert updated.status_code == 200
        assert updated.json()["profile"]["approved_regions"] == ["us-central1", "europe-west1"]

        fetched = client.get("/api/profile").json()
        assert fetched["profile"]["compliance"] == ["soc2"]
        assert fetched["profile"]["budget_monthly_usd"] == 2500.0


def test_artifacts_listing_download_and_traversal_protection(
    ui_settings: Settings, tmp_path: Path
) -> None:
    pkg = Path(ui_settings.output_dir) / "proj-1" / "v1"
    diagrams = pkg / "diagrams"
    diagrams.mkdir(parents=True)
    (pkg / "design.md").write_text("# Design", encoding="utf-8")
    (diagrams / "overview.svg").write_text("<svg/>", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    app = create_app(ui_settings, transport=_mock_transport())
    with TestClient(app) as client:
        listed = client.get("/api/artifacts/list", params={"package_path": str(pkg)})
        assert listed.status_code == 200
        names = [f["name"] for f in listed.json()["files"]]
        assert names == ["design.md", "diagrams/overview.svg"]

        md = client.get(
            "/api/artifacts/file",
            params={"package_path": str(pkg), "name": "design.md", "download": "1"},
        )
        assert md.status_code == 200 and md.text == "# Design"
        assert 'filename="design.md"' in md.headers["content-disposition"]

        svg = client.get(
            "/api/artifacts/file",
            params={"package_path": str(pkg), "name": "diagrams/overview.svg"},
        )
        assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg+xml")

        escaped = client.get("/api/artifacts/list", params={"package_path": str(tmp_path)})
        assert escaped.status_code == 403
        assert (
            client.get(
                "/api/artifacts/file",
                params={"package_path": str(pkg), "name": "../../secret.txt"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/artifacts/file",
                params={"package_path": str(pkg), "name": str(outside)},
            ).status_code
            == 403
        )


def test_langgraph_proxy_and_sse_streaming(ui_settings: Settings) -> None:
    app = create_app(ui_settings, transport=_mock_transport())
    with TestClient(app) as client:
        created = client.post("/api/lg/threads", json={})
        assert created.status_code == 200 and created.json()["thread_id"] == "thread-123"

        streamed = client.post("/api/lg/threads/thread-123/runs/stream", json={"input": {}})
        assert streamed.status_code == 200
        assert streamed.headers["cache-control"] == "no-cache"
        assert '"stage": "intake"' in streamed.text

    def down_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    down_app = create_app(ui_settings, transport=httpx.MockTransport(down_handler))
    with TestClient(down_app) as client:
        resp = client.post("/api/lg/threads", json={})
        assert resp.status_code == 502


def test_cli_ui_subcommand_parses() -> None:
    args = _parser().parse_args(
        ["ui", "--host", "0.0.0.0", "--port", "3100", "--langgraph-url", "http://127.0.0.1:2024"]
    )
    assert args.group == "ui"
    assert args.host == "0.0.0.0"
    assert args.port == 3100
    assert args.langgraph_url == "http://127.0.0.1:2024"


def _js_function(name: str) -> str:
    import re

    source = (Path(__file__).parents[2] / "src/csa/ui/static/app.js").read_text()
    found = re.search(rf"  function {name}\(.*?\n  }}\n", source, re.S)
    assert found, name
    return found.group(0)


def test_table_rows_split_only_on_unescaped_pipes() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    rows = ["| Field | Media types |", r"| accept | application/json \| application/xml |"]
    call = f"console.log(JSON.stringify({json.dumps(rows)}.map(splitTableRow)));"
    script = _js_function("splitTableRow") + call
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [
        ["Field", "Media types"],
        ["accept", "application/json | application/xml"],
    ]
