"""Tool-result cache for read-only grounding tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from datetime import datetime
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.types import Command

from csa.cloud.profiles import PROFILES
from csa.hooks.evidence import EVIDENCE_KEY, Clock, record_evidence, utcnow

TOOL_KINDS = {
    "fetch_official_page": "docs",
    "oss_project_info": "docs",
    "verify_claim": "docs",
    "search_documents": "docs",
    "search_standards": "docs",
    "web_search": "community",
    "fetch_community_page": "community",
    "search_shapes": "diagrams",
    "get_drawio_reference": "diagrams",
    "list_pages": "diagrams",
    "get_page": "diagrams",
    **{p.docs_tool: "docs" for p in PROFILES.values()},
    **{p.price_tool: "price" for p in PROFILES.values()},
    **{p.model_tool: "model" for p in PROFILES.values()},
}

_TRUNCATABLE = frozenset(
    {
        "fetch_official_page",
        "fetch_community_page",
        "browse_docs",
        "web_search",
        "search_documents",
        "search_standards",
        "search_gcp_docs",
        "search_aws_docs",
        "search_azure_docs",
    }
)


TRUNCATED_MARK = " ... [truncated to conserve tokens]"
MIN_STRING_CHARS = 200
MAX_TRIM_PASSES = 64


def _trim_prose(content: str, max_chars: int) -> str:
    cut = content.rfind("\n", 0, max_chars)
    limit = cut if cut > max_chars // 2 else max_chars
    dropped = len(content) - limit
    return f"{content[:limit]}\n... [truncated {dropped} chars to conserve tokens]"


def _slots(node: Any, parent: Any = None, key: Any = None) -> Iterator[tuple[Any, Any, Any]]:
    """Every (container, key, value) in a parsed JSON tree, the root as (None, None, root)."""
    yield parent, key, node
    children = (
        node.items()
        if isinstance(node, dict)
        else enumerate(node)
        if isinstance(node, list)
        else ()
    )
    for k, child in children:
        yield from _slots(child, node, k)


def _shorten_longest_string(root: Any, excess: int) -> bool:
    parent, key, value = max(
        ((p, k, v) for p, k, v in _slots(root) if isinstance(v, str) and p is not None),
        key=lambda slot: len(slot[2]),
        default=(None, None, ""),
    )
    if parent is None or len(value) <= MIN_STRING_CHARS:
        return False
    keep = max(len(value) - excess - len(TRUNCATED_MARK), MIN_STRING_CHARS)
    parent[key] = value[:keep] + TRUNCATED_MARK
    return True


def _halve_longest_list(root: Any) -> Any:
    """Drop the back half of the longest list, noting the count on its parent object (or as a
    trailing item). Returns the new root, or None when no list can shrink."""
    parent, key, items = max(
        ((p, k, v) for p, k, v in _slots(root) if isinstance(v, list) and len(v) > 1),
        key=lambda slot: len(slot[2]),
        default=(None, None, []),
    )
    if len(items) <= 1:
        return None
    kept, dropped = items[: len(items) // 2], len(items) - len(items) // 2
    if isinstance(parent, dict):
        parent[key] = kept
        parent["truncated_items"] = parent.get("truncated_items", 0) + dropped
        return root
    shrunk = [*kept, f"... {dropped} more items truncated to conserve tokens"]
    if parent is None:
        return shrunk
    parent[key] = shrunk
    return root


def _trim_json(content: str, max_chars: int) -> str:
    """Shrink a JSON payload below `max_chars` and keep it valid: long strings are clipped
    first, then the longest lists halved."""
    try:
        data = json.loads(content)
    except ValueError:
        return _trim_prose(content, max_chars)
    text = content
    for _ in range(MAX_TRIM_PASSES):
        text = json.dumps(data)
        excess = len(text) - max_chars
        if excess <= 0:
            break
        if _shorten_longest_string(data, excess):
            continue
        halved = _halve_longest_list(data)
        if halved is None:
            break
        data = halved
    return text


def truncate_tool_content(name: str, content: Any, max_chars: int) -> Any:
    """Trim an oversized research tool payload: prose at a line boundary, JSON structurally
    so it still parses. Small payloads and other tools' output are returned untouched."""
    if max_chars <= 0 or not isinstance(content, str) or len(content) <= max_chars:
        return content
    if name not in _TRUNCATABLE:
        return content
    if content.lstrip().startswith(("[", "{")):
        return _trim_json(content, max_chars)
    return _trim_prose(content, max_chars)


class ToolCacheMiddleware(AgentMiddleware):
    """Caches results of the read-only tools in `TOOL_KINDS` under `("cache", tool)`, keyed by
    the sha256 of the arguments and expiring per kind via `ttl_s`. A hit keeps the original
    evidence stamp (including `retrieved_at`) and is re-recorded in the project's ledger."""

    def __init__(
        self,
        ttl_s: Mapping[str, int],
        clock: Clock = utcnow,
        *,
        max_output_chars: int = 0,
    ) -> None:
        super().__init__()
        self._ttl_s = dict(ttl_s)
        self._clock = clock
        self._max_output_chars = max_output_chars

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        ttl = self._ttl_s.get(TOOL_KINDS.get(name, ""))
        if ttl is None:
            result = await handler(request)
            if isinstance(result, ToolMessage) and result.status != "error":
                trimmed = truncate_tool_content(name, result.content, self._max_output_chars)
                if trimmed != result.content:
                    return result.model_copy(update={"content": trimmed})
            return result
        digest = hashlib.sha256(
            json.dumps(request.tool_call["args"], sort_keys=True, default=str).encode()
        ).hexdigest()
        store = get_store()
        item = await store.aget(("cache", name), digest)
        if item is not None:
            age = self._clock() - datetime.fromisoformat(item.value["stored_at"])
            if age.total_seconds() <= ttl:
                stamp = item.value["evidence"]
                await record_evidence(stamp)
                content = truncate_tool_content(name, item.value["content"], self._max_output_chars)
                return ToolMessage(
                    content=content,
                    artifact=item.value.get("artifact"),
                    tool_call_id=request.tool_call["id"],
                    name=name,
                    additional_kwargs={EVIDENCE_KEY: stamp, "cache_hit": True},
                )
        result = await handler(request)
        if isinstance(result, ToolMessage) and result.status != "error":
            content = truncate_tool_content(name, result.content, self._max_output_chars)
            if content != result.content:
                result = result.model_copy(update={"content": content})
            await store.aput(
                ("cache", name),
                digest,
                {
                    "content": content,
                    "artifact": result.artifact,
                    "evidence": result.additional_kwargs.get(EVIDENCE_KEY, []),
                    "stored_at": self._clock().isoformat(),
                },
                index=False,
            )
        return result
