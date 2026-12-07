"""Stage-level intermediate persistence, crash-resume checkpoints, and fingerprint cache."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.store.base import BaseStore
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from csa.config import Settings, model_for
from csa.context import RunContext
from csa.runtime.attempts import run_identity
from csa.runtime.runner import LangChainAgentRunner

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

CHECKPOINT_NS_PREFIX = "stage_checkpoints"
STAGE_CACHE_NS_PREFIX = "stage_cache"


def compact_json(data: Any) -> str:
    """Compact deterministic JSON representation (minimises whitespace tokens in prompts)."""
    return json.dumps(data, separators=(",", ":"), sort_keys=True, default=str)


def payload_hash(parts: Any) -> str:
    """Stable SHA-256 digest for stage inputs, prompts, or designs."""
    return hashlib.sha256(compact_json(parts).encode("utf-8")).hexdigest()


def supports_stage_cache(ctx: RunContext) -> bool:
    """Stage fingerprint caching applies automatically on real runners (`LangChainAgentRunner`)
    when `cache.stage_ttl_s > 0`, leaving scripted unit test doubles deterministic."""
    return ctx.settings.cache.stage_ttl_s > 0 and isinstance(ctx.runner, LangChainAgentRunner)


def intermediate_dir(settings: Settings, project_id: str, run_seq: int | str) -> Path:
    return Path(settings.output_dir) / project_id / ".intermediate" / f"run-{run_seq}"


def write_intermediate(
    settings: Settings, project_id: str, run_seq: int | str, rel_path: str, payload: Any
) -> Path | None:
    """Save a human-inspectable intermediate result under `out/<project>/.intermediate/`."""
    if not settings.cache.save_intermediate:
        return None
    target = intermediate_dir(settings, project_id, run_seq) / rel_path
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (
            payload.model_dump_json(indent=2)
            if isinstance(payload, BaseModel)
            else (
                payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
            )
        )
        target.write_text(text, encoding="utf-8")
        return target
    except OSError as exc:
        log.warning("failed writing intermediate %s: %s", target, exc)
        return None


def _store_or_none() -> BaseStore | None:
    try:
        return get_store()
    except RuntimeError:
        return None


async def save_checkpoint(
    unit_key: str,
    input_hash: str,
    payload: BaseModel | dict[str, Any],
    *,
    ctx: RunContext,
    project_id: str,
    org_id: str | None = None,
    thread_id: str | None = None,
    run_seq: int | str | None = None,
    store: BaseStore | None = None,
) -> None:
    """Persist an intra-run checkpoint to store and optional intermediate disk file."""
    ident = run_identity()
    org = org_id or ident.org_id
    thread = thread_id or ident.thread_id
    seq = ident.run_seq if run_seq is None else run_seq
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else dict(payload)
    record = {
        "input_hash": input_hash,
        "stored_at": datetime.now(UTC).isoformat(),
        "payload": data,
    }
    target_store = store or _store_or_none()
    if target_store is not None:
        await target_store.aput(
            (CHECKPOINT_NS_PREFIX, org, thread, str(seq)),
            unit_key,
            record,
            index=False,
        )
    safe_key = unit_key.replace(":", "_").replace("/", "_")
    write_intermediate(ctx.settings, project_id, seq, f"{safe_key}.json", data)


async def load_checkpoint(
    unit_key: str,
    input_hash: str,
    schema: type[T],
    *,
    org_id: str | None = None,
    thread_id: str | None = None,
    run_seq: int | str | None = None,
    store: BaseStore | None = None,
) -> T | None:
    """Load an intra-run checkpoint matching `input_hash`, or None on miss/mismatch."""
    target_store = store or _store_or_none()
    if target_store is None:
        return None
    ident = run_identity()
    ns = (
        CHECKPOINT_NS_PREFIX,
        org_id or ident.org_id,
        thread_id or ident.thread_id,
        str(ident.run_seq if run_seq is None else run_seq),
    )
    item = await target_store.aget(ns, unit_key)
    if item is None or item.value.get("input_hash") != input_hash:
        return None
    try:
        return schema.model_validate(item.value["payload"])
    except ValidationError:
        return None


async def cached_run(
    ctx: RunContext,
    role: str,
    *,
    unit_key: str,
    project_id: str,
    org_id: str,
    system: str,
    user: str,
    schema: type[T],
    tier: str = "reasoning",
    extra_fingerprint: Any = None,
    run_fn: Callable[[], Awaitable[T]],
    enable_cross_run_cache: bool | None = None,
) -> T:
    """Check intra-run checkpoint first (so crash/resume never re-pays for completed work),
    then optional cross-run SHA-256 cache (when `stage_ttl_s > 0` on real runners), otherwise
    execute `run_fn()`, checkpoint the result, and store in stage cache."""
    model_id = model_for(ctx.settings, role, tier)
    digest = payload_hash(
        {
            "role": role,
            "model": model_id,
            "system": system,
            "user": user,
            "schema": schema.__name__,
            "extra": extra_fingerprint,
        }
    )
    use_cache = (
        supports_stage_cache(ctx) if enable_cross_run_cache is None else enable_cross_run_cache
    )
    store = _store_or_none()
    if use_cache:
        hit = await load_checkpoint(unit_key, digest, schema, org_id=org_id, store=store)
        if hit is not None:
            return hit

        if store is not None:
            ttl = ctx.settings.cache.stage_ttl_s
            cached = await store.aget((STAGE_CACHE_NS_PREFIX, role), digest)
            if cached is not None:
                stored_at = datetime.fromisoformat(cached.value["stored_at"])
                if (datetime.now(UTC) - stored_at).total_seconds() <= ttl:
                    try:
                        loaded = schema.model_validate(cached.value["payload"])
                        await save_checkpoint(
                            unit_key,
                            digest,
                            loaded,
                            ctx=ctx,
                            project_id=project_id,
                            org_id=org_id,
                            store=store,
                        )
                        return loaded
                    except ValidationError:
                        pass

    result = await run_fn()
    if use_cache or ctx.settings.cache.save_intermediate:
        await save_checkpoint(
            unit_key, digest, result, ctx=ctx, project_id=project_id, org_id=org_id, store=store
        )
    if use_cache and store is not None and ctx.settings.cache.stage_ttl_s > 0:
        await store.aput(
            (STAGE_CACHE_NS_PREFIX, role),
            digest,
            {"stored_at": datetime.now(UTC).isoformat(), "payload": result.model_dump(mode="json")},
            index=False,
        )
    return result


DESIGN_FILES_NS = "design_files_ckpt"
_DESIGN_PREFIXES = (
    "/decisions/",
    "/contracts/",
    "/operations/",
    "/quality/",
    "/diagrams/",
    "/fmea.json",
    "/threats.json",
    "/data_classes.json",
    "/edge_cases.json",
    "/resilience_tests.json",
)


def _is_design_file(path: str) -> bool:
    return any(path.startswith(p) for p in _DESIGN_PREFIXES)


async def load_design_files_checkpoint(
    store: BaseStore | None,
    *,
    org_id: str,
    thread_id: str,
    run_seq: int | str,
) -> dict[str, str]:
    """Recover incrementally written `/decisions/*.json` and artefact files for a resumed run."""
    if store is None:
        return {}
    ns = (DESIGN_FILES_NS, org_id, thread_id, str(run_seq))
    out: dict[str, str] = {}
    offset = 0
    while True:
        items = await store.asearch(ns, limit=200, offset=offset)
        for item in items:
            content = item.value.get("content")
            if isinstance(content, str):
                out[item.key] = content
        if len(items) < 200:
            return out
        offset += len(items)


class IntermediateFilesMiddleware(AgentMiddleware):
    """Persists DeepAgent `write_file` / `edit_file` outputs under `/decisions/` and `/contracts/`
    immediately to store + intermediate disk so crashed runs can recover finished specialists."""

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        result = await handler(request)
        name = request.tool_call["name"]
        if name not in {"write_file", "edit_file"}:
            return result
        if isinstance(result, ToolMessage) and result.status == "error":
            return result
        args = request.tool_call.get("args") or {}
        path = str(args.get("file_path") or args.get("path") or "")
        if not _is_design_file(path):
            return result
        content = args.get("content") if name == "write_file" else None
        if isinstance(content, str):
            store = _store_or_none()
            ident = run_identity()
            if store is not None:
                await store.aput(
                    (DESIGN_FILES_NS, ident.org_id, ident.thread_id, str(ident.run_seq)),
                    path,
                    {"content": content, "stored_at": datetime.now(UTC).isoformat()},
                    index=False,
                )
            rel = path.lstrip("/")
            write_intermediate(
                self._settings, ident.project_id, ident.run_seq, f"design_files/{rel}", content
            )
        return result
