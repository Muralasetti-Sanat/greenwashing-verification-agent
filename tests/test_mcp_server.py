"""Starts the MCP server as a real subprocess and calls it over stdio."""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from greenwashing.demo import demo_registry
from greenwashing.tools import TOOL_SPECS

ROOT = Path(__file__).resolve().parent.parent


async def call_server(name, args):
    params = StdioServerParameters(
        command=sys.executable, args=[str(ROOT / "mcp_server.py")],
        env={**os.environ, "GREENWASHING_DEMO": "1"})
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            tools = await session.list_tools()
            result = await session.call_tool(name, args)
            return [t.name for t in tools.tools], result.content[0].text


def test_server_returns_the_same_result_as_the_library():
    args = {"parent_name": "Corveth Energy AB"}
    names, text = asyncio.run(call_server("get_emissions", args))
    assert names == [t["name"] for t in TOOL_SPECS]
    assert text == json.dumps(demo_registry().call("get_emissions", args),
                              default=str)
