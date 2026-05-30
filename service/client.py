"""Simple MCP client example for the Bitext dataset server."""

from __future__ import annotations

import argparse
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def parse_args() -> argparse.Namespace:
    """Parse client example arguments."""

    parser = argparse.ArgumentParser(description="Example client for mcp_server.py")
    parser.add_argument("--data-path", default="data/bitext.csv", help="Dataset path passed to the MCP server")
    return parser.parse_args()


async def run_client(data_path: str) -> None:
    """Start the local MCP server and call a few tools."""

    server = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py", "--data-path", data_path],
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Tools:", [tool.name for tool in tools.tools])
            categories = await session.call_tool("list_categories", {})
            print("list_categories:", categories.content)
            counts = await session.call_tool("count_rows", {"text_query": "refund"})
            print("count_rows:", counts.content)


def main() -> int:
    """Run the client example."""

    args = parse_args()
    asyncio.run(run_client(args.data_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
