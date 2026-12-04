"""The Google Developer Knowledge MCP server (official docs search)."""

from __future__ import annotations

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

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
