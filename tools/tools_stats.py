"""
A module for tools that provide statistics and metadata about the dataset, such as counts, distributions, and lists of categories or intents.
These tools can be used for exploratory data analysis, monitoring, or as part of more complex workflows that require understanding the composition of the data.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tools.schemas import CountRowsInput, DistributionInput, EmptyInput, ListIntentsInput, PercentageInput
from utils.data_utils import apply_filters, format_distribution, resolve_value, unique_values


def list_categories(df: pd.DataFrame, args: EmptyInput | None = None) -> dict[str, Any]:
    """List all high-level Bitext categories."""

    categories = unique_values(df, "category")
    return {"categories": categories, "count": len(categories)}


def list_intents(df: pd.DataFrame, args: ListIntentsInput) -> dict[str, Any]:
    """List all intents, optionally filtered by category."""

    category = resolve_value(df, "category", args.category)
    filtered = apply_filters(df, category=category)
    intents = unique_values(filtered, "intent")
    return {"category": category, "intents": intents, "count": len(intents)}


def count_rows(df: pd.DataFrame, args: CountRowsInput) -> dict[str, Any]:
    """Count rows matching optional category, intent, or text filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent, text_query=args.text_query)
    return {
        "count": int(len(filtered)),
        "category": category,
        "intent": intent,
        "text_query": args.text_query,
    }


def category_distribution(df: pd.DataFrame, args: DistributionInput) -> dict[str, Any]:
    """Return category counts for rows matching optional filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent)
    counts = filtered["category"].value_counts()
    return {
        "category": category,
        "intent": intent,
        "distribution": format_distribution(counts, args.limit),
        "total": int(len(filtered)),
    }


def intent_distribution(df: pd.DataFrame, args: DistributionInput) -> dict[str, Any]:
    """Return intent counts for rows matching optional filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent)
    counts = filtered["intent"].value_counts()
    return {
        "category": category,
        "intent": intent,
        "distribution": format_distribution(counts, args.limit),
        "total": int(len(filtered)),
    }


def category_intent_percentage(df: pd.DataFrame, args: PercentageInput) -> dict[str, Any]:
    """Return the percentage of rows in a category that match a specific intent."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    denominator_df = apply_filters(df, category=category)
    numerator_df = apply_filters(df, category=category, intent=intent)
    denominator = int(len(denominator_df))
    numerator = int(len(numerator_df))
    percentage = (numerator / denominator * 100) if denominator else 0.0
    return {
        "category": category,
        "intent": intent,
        "numerator": numerator,
        "denominator": denominator,
        "percentage": percentage,
    }
