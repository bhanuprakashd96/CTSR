"""The Google Developer Knowledge MCP server (official docs search)."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Sequence

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

log = logging.getLogger(__name__)

SERVER_URL = "https://developerknowledge.googleapis.com/mcp"
SERVER_NAME = "gcp_docs"
API_KEY_HEADER = "X-Goog-Api-Key"
SEARCH_TOOL = "search_documents"


async def load_gcp_docs_tools(api_key: str) -> list[BaseTool]:
    """The server's tools under their own names (`search_documents`, ...). Agents never see
    them directly: `GroundingTools` wraps the search as `search_gcp_docs`."""
    client = MultiServerMCPClient(
        {
            SERVER_NAME: {
                "transport": "streamable_http",
                "url": SERVER_URL,
                "headers": {API_KEY_HEADER: api_key},
            }
        }
    )
    return await client.get_tools()


AWS_SERVER_URL = "https://knowledge-mcp.global.api.aws"
AWS_SERVER_NAME = "aws_docs"


async def load_aws_docs_tools() -> list[BaseTool]:
    """The AWS Knowledge MCP server's tools under their own names; `AwsBackend` picks the one
    whose name contains `search_documentation`."""
    client = MultiServerMCPClient(
        {AWS_SERVER_NAME: {"transport": "streamable_http", "url": AWS_SERVER_URL}}
    )
    return await client.get_tools()


AZURE_SERVER_URL = "https://learn.microsoft.com/api/mcp"
AZURE_SERVER_NAME = "azure_docs"


async def load_azure_docs_tools() -> list[BaseTool]:
    """The Microsoft Learn MCP server's tools (remote, no auth); `AzureBackend` picks the one
    whose name contains `docs_search`."""
    client = MultiServerMCPClient(
        {AZURE_SERVER_NAME: {"transport": "streamable_http", "url": AZURE_SERVER_URL}}
    )
    return await client.get_tools()


DRAWIO_SERVER_NAME = "drawio"
DRAWIO_MCP_ARGS = ("-y", "@drawio/mcp@1.14.0")
_DRAWIO_TOOLS_CACHE: dict[tuple[str, tuple[str, ...]], tuple[BaseTool, ...]] = {}


async def load_drawio_mcp_tools(
    command: str = "npx",
    args: Sequence[str] = DRAWIO_MCP_ARGS,
    *,
    timeout_s: float = 15.0,
) -> list[BaseTool]:
    """Load `@drawio/mcp` tools over stdio, caching per command tuple; returns `[]` on error so
    offline or headless environments fall back cleanly to built-in diagram generation."""
    key = (command, tuple(args))
    if key in _DRAWIO_TOOLS_CACHE:
        return list(_DRAWIO_TOOLS_CACHE[key])
    if shutil.which(command) is None:
        log.warning("drawio MCP command %r not found on PATH; falling back", command)
        return []
    client = MultiServerMCPClient(
        {DRAWIO_SERVER_NAME: {"transport": "stdio", "command": command, "args": list(args)}}
    )
    try:
        async with asyncio.timeout(timeout_s):
            tools = await client.get_tools()
    except Exception as exc:  # any startup failure (often an ExceptionGroup); not cancellation
        log.warning("drawio MCP unavailable (%s); falling back", exc)
        return []
    _DRAWIO_TOOLS_CACHE[key] = tuple(tools)
    return list(tools)
