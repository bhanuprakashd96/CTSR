import asyncio
import sys

import pytest

from csa.grounding import mcp_tools


async def test_a_drawio_server_that_exits_before_the_handshake_yields_no_tools() -> None:
    tools = await mcp_tools.load_drawio_mcp_tools(
        sys.executable, ["-c", "raise SystemExit(3)"], timeout_s=10
    )
    assert tools == []


async def test_cancellation_still_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    class Hanging:
        def __init__(self, *_: object) -> None: ...

        async def get_tools(self) -> list[object]:
            await asyncio.sleep(60)
            return []

    monkeypatch.setattr(mcp_tools, "MultiServerMCPClient", Hanging)
    task = asyncio.create_task(mcp_tools.load_drawio_mcp_tools(sys.executable, ["-c", "0"]))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
