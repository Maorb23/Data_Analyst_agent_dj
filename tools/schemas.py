"""Pydantic schemas for all dataset tools."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EmptyInput(BaseModel):
    """Input for tools that do not need parameters."""


class ListIntentsInput(BaseModel):
    """Input for listing intents, optionally scoped to one category."""

    category: str | None = Field(default=None, description="Optional category filter.")


class CountRowsInput(BaseModel):
    """Input for counting rows with optional filters."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    text_query: str | None = Field(default=None, description="Optional text search filter.")


class DistributionInput(BaseModel):
    """Input for distribution tools."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    limit: int | None = Field(default=None, ge=1, le=100, description="Maximum rows to return.")


class PercentageInput(BaseModel):
    """Input for percentage calculations over category and intent."""

    category: str = Field(description="Category denominator, e.g. CONTACT.")
    intent: str = Field(description="Intent numerator within the category, e.g. cancel_order.")


class ShowExamplesInput(BaseModel):
    """Input for retrieving examples."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    text_query: str | None = Field(default=None, description="Optional text search filter.")
    limit: int = Field(default=5, ge=1, le=25, description="Number of examples to return.")
    offset: int = Field(default=0, ge=0, description="Offset for follow-up 'more' requests.")


class SemanticSearchInput(BaseModel):
    """Input for deterministic semantic search."""

    query: str = Field(description="Natural-language search query.")
    limit: int = Field(default=5, ge=1, le=25, description="Number of examples to return.")


class SummaryInput(BaseModel):
    """Input for summary tools."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    limit: int = Field(default=8, ge=1, le=50, description="Maximum groups/examples to inspect.")


class PlotDistributionInput(BaseModel):
    """Input for plotting category or intent distributions."""

    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    limit: int = Field(default=20, ge=1, le=50, description="Maximum bars to plot.")


class TokenLengthPlotInput(BaseModel):
    """Input for plotting average token length grouped by a dataset column."""

    text_column: str = Field(default="response", description="Text column: instruction or response.")
    group_by: str = Field(default="category", description="Group column: category or intent.")
    category: str | None = Field(default=None, description="Optional category filter.")
    intent: str | None = Field(default=None, description="Optional intent filter.")
    limit: int = Field(default=20, ge=1, le=50, description="Maximum groups to plot.")


class TokenLengthTTestInput(BaseModel):
    """Input for Welch t-tests comparing token lengths across two groups."""

    text_column: str = Field(default="response", description="Text column: instruction or response.")
    group_column: str = Field(default="category", description="Grouping column: category or intent.")
    group_a: str = Field(description="First category or intent value.")
    group_b: str = Field(description="Second category or intent value.")
