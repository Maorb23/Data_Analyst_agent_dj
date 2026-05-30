"""FastMCP server exposing Bitext dataset tools."""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP

from tools.schemas import CountRowsInput, DistributionInput, EmptyInput, ShowExamplesInput
from tools.tools_examples import show_examples as show_examples_impl
from tools.tools_stats import count_rows as count_rows_impl
from tools.tools_stats import intent_distribution as intent_distribution_impl
from tools.tools_stats import list_categories as list_categories_impl
from utils.data_utils import load_dataset


def parse_args() -> argparse.Namespace:
    """Parse server arguments."""

    parser = argparse.ArgumentParser(description="Bitext dataset MCP server")
    parser.add_argument("--data-path", required=True, help="Path to Bitext CSV/JSON/Parquet dataset")
    return parser.parse_args()


def create_server(data_path: str) -> FastMCP:
    """Create a FastMCP server bound to one loaded dataset."""

    df = load_dataset(data_path)
    mcp = FastMCP("bitext-data-analyst")

    @mcp.tool()
    def list_categories() -> dict[str, Any]:
        """List all categories in the Bitext dataset."""

        return list_categories_impl(df, EmptyInput())

    @mcp.tool()
    def count_rows(category: str | None = None, intent: str | None = None, text_query: str | None = None) -> dict[str, Any]:
        """Count rows matching optional category, intent, or text filters."""

        return count_rows_impl(df, CountRowsInput(category=category, intent=intent, text_query=text_query))

    @mcp.tool()
    def show_examples(
        category: str | None = None,
        intent: str | None = None,
        text_query: str | None = None,
        limit: int = 5,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Show examples matching optional filters."""

        return show_examples_impl(
            df,
            ShowExamplesInput(
                category=category,
                intent=intent,
                text_query=text_query,
                limit=limit,
                offset=offset,
            ),
        )

    @mcp.tool()
    def intent_distribution(category: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """Return intent distribution, optionally scoped to a category."""

        return intent_distribution_impl(df, DistributionInput(category=category, limit=limit))

    return mcp


def main() -> None:
    """Run the MCP server on stdio."""

    args = parse_args()
    create_server(args.data_path).run()


if __name__ == "__main__":
    main()
