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
