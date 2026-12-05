"""Docs-search MCP results as compact hits: title, url and a short snippet."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool

DOCS_RESULT_LIMIT = 5
DOCS_SNIPPET_CHARS = 300
MAX_DOCS_TEXT_CHARS = 2000
QUERY_ARGUMENTS = ("search_phrase", "query")
URL_KEYS = ("url", "contentUrl")
SNIPPET_KEYS = ("context", "snippet", "content")


def find_search_tool(tools: Sequence[BaseTool], marker: str) -> BaseTool | None:
    return next((t for t in tools if marker in t.name), None)


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list) and all(isinstance(b, dict) and "text" in b for b in result):
        return "".join(str(b["text"]) for b in result)
    return json.dumps(result, default=str)


def _find_hits(data: Any) -> list[dict[str, Any]] | None:
    if isinstance(data, list):
        return data if data and all(isinstance(h, dict) for h in data) else None
    if isinstance(data, dict):
        return next((h for v in data.values() if (h := _find_hits(v))), None)
    return None


def _first(hit: dict[str, Any], keys: Sequence[str]) -> Any:
    return next((hit[k] for k in keys if hit.get(k)), None)


def compact_docs_hits(text: str) -> str:
    """Title, url and a short snippet for the first hits; plain text is cut to a fixed size."""
    try:
        hits = _find_hits(json.loads(text))
    except ValueError:
        hits = None
    if hits is None:
        return text[:MAX_DOCS_TEXT_CHARS]
    return json.dumps(
        [
            {
                "title": h.get("title"),
                "url": _first(h, URL_KEYS),
                "snippet": str(_first(h, SNIPPET_KEYS) or "")[:DOCS_SNIPPET_CHARS],
            }
            for h in hits[:DOCS_RESULT_LIMIT]
        ]
    )


async def search_with_tool(tool: BaseTool, query: str) -> str:
    key = next((k for k in QUERY_ARGUMENTS if k in tool.args), QUERY_ARGUMENTS[0])
    arguments: dict[str, Any] = {key: query}
    if "limit" in tool.args:
        arguments["limit"] = DOCS_RESULT_LIMIT
    return compact_docs_hits(_result_text(await tool.ainvoke(arguments)))
