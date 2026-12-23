"""MCP server that exposes the three verification tools over stdio.

Any MCP client can start it with:  python mcp_server.py
Set GREENWASHING_DEMO=1 to use the fictional demo companies.
"""

import asyncio
import json
import os

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from greenwashing.demo import demo_registry
from greenwashing.tools import TOOL_SPECS, Registry

registry = (demo_registry() if os.getenv("GREENWASHING_DEMO")
            else Registry.load())
server = Server("greenwashing-verification")


@server.list_tools()
async def list_tools():
    return [types.Tool(name=t["name"], description=t["description"],
                       inputSchema=t["input_schema"]) for t in TOOL_SPECS]


@server.call_tool()
async def call_tool(name, arguments):
    output = registry.call(name, arguments or {})
    return [types.TextContent(type="text",
                              text=json.dumps(output, default=str))]


async def main():
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer,
                         server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
