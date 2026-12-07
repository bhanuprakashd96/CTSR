"""Starlette web server for the dedicated CTSR chatbot UI.

Serves the static frontend, proxies streaming SSE runs/threads to the LangGraph Agent Server,
reads/updates the OrgProfile in the LangGraph Store, and safely serves generated design packages.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import shutil
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from csa.config import Settings
from csa.memory.store import NS
from csa.schemas.profile import OrgProfile
from csa.stages.intake import PROFILE_KEY

DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 3000
DEFAULT_LANGGRAPH_URL = "http://127.0.0.1:2024"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
STATIC_DIR = Path(__file__).resolve().parent / "static"

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "host",
    }
)
_ARTIFACT_PRIORITY = {
    "design.md": 0,
    "design.html": 1,
    "design.docx": 2,
    "minutes.md": 3,
    "program.md": 4,
    "decisions.json": 5,
    "manifest.json": 6,
}


class ArtifactAccessError(Exception):
    """Raised when an artifact lookup escapes `output_dir` or is invalid."""


def resolve_package_dir(output_dir: Path, raw_package_path: str) -> Path:
    """Resolve `raw_package_path`, confining access strictly to `output_dir`."""
    if not raw_package_path.strip():
        raise ArtifactAccessError("package_path is required")
    root = output_dir.resolve()
    raw = Path(raw_package_path)
    candidate = (raw if raw.is_absolute() else (Path.cwd() / raw)).resolve()
    if not candidate.is_relative_to(root):
        raise ArtifactAccessError("package_path must stay inside the configured output directory")
    return candidate


def resolve_artifact_file(package_dir: Path, rel_name: str) -> Path:
    """Resolve one file inside `package_dir`, blocking `..` and absolute paths."""
    if not rel_name.strip():
        raise ArtifactAccessError("artifact name is required")
    rel = Path(rel_name)
    if rel.is_absolute():
        raise ArtifactAccessError("artifact name must be relative")
    base = package_dir.resolve()
    target = (base / rel).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ArtifactAccessError("artifact path escapes the package directory")
    return target


def _media_type(path: Path) -> str:
    if path.suffix == ".md":
        return "text/markdown; charset=utf-8"
    if path.suffix == ".mmd":
        return "text/plain; charset=utf-8"
    if path.suffix == ".drawio":
        return "application/xml; charset=utf-8"
    if path.suffix == ".svg":
        return "image/svg+xml"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _artifact_kind(rel: str) -> str:
    if rel.startswith("diagrams/") and rel.endswith((".svg", ".png")):
        return "diagram"
    if rel.startswith("diagrams/") and rel.endswith((".mmd", ".drawio")):
        return "diagram_source"
    if rel.endswith((".md", ".html")):
        return "document"
    if rel.endswith(".docx"):
        return "export"
    if rel.endswith(".json"):
        return "data"
    return "other"


def _forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


async def _check_postgres(uri: str | None) -> bool:
    if not uri:
        return False
    try:
        import psycopg

        def _ping() -> bool:
            with psycopg.connect(uri, connect_timeout=2):
                return True

        return await asyncio.to_thread(_ping)
    except Exception:
        return False


def create_app(
    settings: Settings,
    *,
    langgraph_url: str = DEFAULT_LANGGRAPH_URL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    static_dir: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    """Build the CTSR web UI ASGI application."""
    base_lg = langgraph_url.rstrip("/")
    base_ollama = ollama_url.rstrip("/")
    ui_dir = (static_dir or STATIC_DIR).resolve()
    output_dir = Path(settings.output_dir)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with httpx.AsyncClient(timeout=None, transport=transport) as client:
            app.state.client = client
            yield

    async def index(_: Request) -> Response:
        page = ui_dir / "index.html"
        if not page.is_file():
            return JSONResponse({"error": "UI assets missing"}, status_code=404)
        return FileResponse(page)

    async def health(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.client
        lg_ok = False
        try:
            resp = await client.get(f"{base_lg}/ok", timeout=3.0)
            lg_ok = resp.status_code == 200
        except httpx.HTTPError:
            lg_ok = False

        ollama_ok = False
        try:
            resp = await client.get(f"{base_ollama}/api/tags", timeout=3.0)
            ollama_ok = resp.status_code == 200
        except httpx.HTTPError:
            ollama_ok = False

        pg_uri = (
            settings.secrets.postgres_uri.get_secret_value()
            if settings.secrets.postgres_uri
            else None
        )
        pg_ok = await _check_postgres(pg_uri)
        dot_path = shutil.which("dot") or shutil.which("dot", path=str(Path(sys.executable).parent))
        return JSONResponse(
            {
                "ok": lg_ok,
                "langgraph": {"ok": lg_ok, "url": base_lg},
                "postgres": {"configured": bool(pg_uri), "ok": pg_ok},
                "ollama": {"ok": ollama_ok, "model": settings.models.embedding_model},
                "graphviz": {"ok": bool(dot_path), "path": dot_path},
                "models": {
                    "reasoning": settings.models.reasoning,
                    "fast": settings.models.fast,
                    "embedding_model": settings.models.embedding_model,
                },
                "org_id": settings.org_id,
                "output_dir": str(output_dir),
            }
        )

    async def get_profile(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.client
        ns = ".".join(NS.profile(settings.org_id))
        try:
            resp = await client.get(
                f"{base_lg}/store/items",
                params={"namespace": ns, "key": PROFILE_KEY},
                timeout=5.0,
            )
            resp.raise_for_status()
            item = resp.json() if resp.content else None
            raw = item.get("value") if isinstance(item, dict) else None
            profile = OrgProfile.model_validate(raw) if isinstance(raw, dict) else OrgProfile()
        except httpx.HTTPError as err:
            return JSONResponse({"error": f"langgraph store error: {err}"}, status_code=502)
        return JSONResponse({"org_id": settings.org_id, "profile": profile.model_dump(mode="json")})

    async def put_profile(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.client
        try:
            payload = await request.json()
            profile_data = payload.get("profile", payload) if isinstance(payload, dict) else payload
            profile = OrgProfile.model_validate(profile_data)
        except (ValueError, ValidationError) as err:
            return JSONResponse({"error": str(err)}, status_code=422)
        try:
            resp = await client.put(
                f"{base_lg}/store/items",
                json={
                    "namespace": list(NS.profile(settings.org_id)),
                    "key": PROFILE_KEY,
                    "value": profile.model_dump(mode="json"),
                    "index": False,
                },
                timeout=5.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as err:
            return JSONResponse({"error": f"langgraph store error: {err}"}, status_code=502)
        return JSONResponse({"org_id": settings.org_id, "profile": profile.model_dump(mode="json")})

    async def list_programs(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.client
        try:
            resp = await client.post(
                f"{base_lg}/store/items/search",
                json={"namespace_prefix": list(NS.programs(settings.org_id)), "limit": 50},
                timeout=5.0,
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
        except httpx.HTTPError as err:
            return JSONResponse({"error": f"langgraph store error: {err}"}, status_code=502)
        programs = [i.get("value") for i in items if isinstance(i, dict) and i.get("value")]
        return JSONResponse({"programs": programs})

    async def list_artifacts(request: Request) -> JSONResponse:
        raw_path = request.query_params.get("package_path", "")
        try:
            pkg = resolve_package_dir(output_dir, raw_path)
        except ArtifactAccessError as err:
            return JSONResponse({"error": str(err)}, status_code=403)
        if not pkg.is_dir():
            return JSONResponse({"error": "package directory not found"}, status_code=404)
        files = []
        for entry in pkg.rglob("*"):
            if not entry.is_file():
                continue
            rel = entry.relative_to(pkg).as_posix()
            files.append(
                {
                    "name": rel,
                    "size_bytes": entry.stat().st_size,
                    "kind": _artifact_kind(rel),
                    "content_type": _media_type(entry),
                }
            )
        files.sort(key=lambda f: (_ARTIFACT_PRIORITY.get(str(f["name"]), 99), str(f["name"])))
        return JSONResponse({"package_path": str(pkg), "files": files})

    async def get_artifact_file(request: Request) -> Response:
        raw_path = request.query_params.get("package_path", "")
        rel_name = request.query_params.get("name", "")
        download = request.query_params.get("download") in ("1", "true", "yes")
        try:
            pkg = resolve_package_dir(output_dir, raw_path)
            target = resolve_artifact_file(pkg, rel_name)
        except ArtifactAccessError as err:
            return JSONResponse({"error": str(err)}, status_code=403)
        if not target.is_file():
            return JSONResponse({"error": "artifact not found"}, status_code=404)
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{target.name}"'
        return FileResponse(target, media_type=_media_type(target), headers=headers)

    async def proxy_langgraph(request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.client
        subpath = request.path_params.get("path", "")
        target_url = f"{base_lg}/{subpath}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"
        body = await request.body()
        req = client.build_request(
            method=request.method,
            url=target_url,
            headers=_forward_headers(request.headers),
            content=body,
        )
        try:
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError as err:
            return JSONResponse(
                {"error": f"LangGraph server unreachable at {base_lg}: {err}"},
                status_code=502,
            )

        out_headers = _forward_headers(upstream.headers)
        content_type = upstream.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            out_headers["Cache-Control"] = "no-cache"
            out_headers["X-Accel-Buffering"] = "no"

        async def _stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    if chunk:
                        yield chunk
            except (httpx.HTTPError, json.JSONDecodeError):
                return

        return StreamingResponse(
            _stream(),
            status_code=upstream.status_code,
            headers=out_headers,
            media_type=content_type or None,
            background=BackgroundTask(upstream.aclose),
        )

    routes: list[Any] = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/profile", get_profile, methods=["GET"]),
        Route("/api/profile", put_profile, methods=["PUT"]),
        Route("/api/programs", list_programs, methods=["GET"]),
        Route("/api/artifacts/list", list_artifacts, methods=["GET"]),
        Route("/api/artifacts/file", get_artifact_file, methods=["GET"]),
        Route(
            "/api/lg/{path:path}",
            proxy_langgraph,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        ),
    ]
    if ui_dir.is_dir():
        routes.append(Mount("/static", StaticFiles(directory=str(ui_dir)), name="static"))
    return Starlette(routes=routes, lifespan=lifespan)
