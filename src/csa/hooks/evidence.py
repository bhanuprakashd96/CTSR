"""Evidence stamping and the per-project evidence ledger."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_store
from langgraph.store.base import BaseStore
from langgraph.types import Command

from csa.cloud.profiles import PROFILES
from csa.memory.store import NS
from csa.runtime.attempts import run_identity
from csa.schemas.decision import Evidence

Clock = Callable[[], datetime]
TierOf = Callable[[str], str]

UNVERIFIED = "UNVERIFIED"
EVIDENCE_KEY = "evidence"
URL_FIELDS = ("source_url", "url")
EVIDENCE_TOOLS = frozenset(
    {
        "fetch_official_page",
        "oss_project_info",
        "web_search",
        "fetch_community_page",
        "verify_claim",
        *(t for p in PROFILES.values() for t in (p.docs_tool, p.price_tool, p.model_tool)),
    }
)


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_url(url: str, strip_params: Sequence[str]) -> str:
    """Lowercase host, drop the fragment and every query param matching `strip_params`
    (fnmatch patterns such as `utm_*`)."""
    parts = urlsplit(url)
    kept = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not any(fnmatchcase(k.lower(), p.lower()) for p in strip_params)
    ]
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", urlencode(kept), "")
    )


def _ledger_namespace(org_id: str, project_id: str) -> tuple[str, ...]:
    return NS.evidence(org_id, project_id)


def _ledger_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


async def record_evidence(entries: Iterable[dict[str, str]]) -> None:
    """Upsert ledger entries (`url`, `sha256`, `retrieved_at`, `tier`) for the current project."""
    ident = run_identity()
    store = get_store()
    for entry in entries:
        await store.aput(
            _ledger_namespace(ident.org_id, ident.project_id),
            _ledger_key(entry["url"]),
            entry,
            index=False,
        )


async def cited_ok(evidence: Evidence, store: BaseStore, org_id: str, project_id: str) -> bool:
    """True when the evidence is `UNVERIFIED` or its URL was fetched in this project. The
    evidence URL is expected to be canonical already (`make_evidence` canonicalises)."""
    if evidence.source_url == UNVERIFIED:
        return True
    url = canonical_url(str(evidence.source_url), ())
    return await store.aget(_ledger_namespace(org_id, project_id), _ledger_key(url)) is not None


def _sources(args: dict[str, Any], content: str) -> list[tuple[str, str]]:
    """(url, text to hash) pairs: the URL argument (plus any redirected final `url` in a JSON
    response) for page fetches, else every `source_url` or `url` field in a JSON result."""
    url = args.get("url")
    if isinstance(url, str) and url.startswith("http"):
        urls = [url]
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            final = parsed.get("url")
            if isinstance(final, str) and final.startswith("http") and final not in urls:
                urls.append(final)
        return [(u, content) for u in urls]
    try:
        data = json.loads(content)
    except ValueError:
        return []
    found: dict[str, str] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for field in URL_FIELDS:
                value = node.get(field)
                if isinstance(value, str) and value.startswith("http"):
                    found.setdefault(value, json.dumps(node, sort_keys=True, default=str))
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(data)
    return list(found.items())


class EvidenceStampMiddleware(AgentMiddleware):
    """Stamps each grounding tool result with its canonical source URL, `retrieved_at`,
    content `sha256` and tier, and records the same in the project's evidence ledger."""

    def __init__(self, strip_params: Sequence[str], tier_of: TierOf, clock: Clock = utcnow) -> None:
        super().__init__()
        self._strip = tuple(strip_params)
        self._tier_of = tier_of
        self._clock = clock

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        result = await handler(request)
        if (
            request.tool_call["name"] not in EVIDENCE_TOOLS
            or not isinstance(result, ToolMessage)
            or result.status == "error"
        ):
            return result
        retrieved_at = self._clock().isoformat()
        entries = []
        for url, text in _sources(request.tool_call["args"], str(result.text)):
            canonical = canonical_url(url, self._strip)
            entries.append(
                {
                    "url": canonical,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "retrieved_at": retrieved_at,
                    "tier": self._tier_of(canonical),
                }
            )
        if not entries:
            return result
        await record_evidence(entries)
        return result.model_copy(
            update={"additional_kwargs": {**result.additional_kwargs, EVIDENCE_KEY: entries}}
        )
