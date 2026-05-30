"""
A module for example tool implementations and usage demonstrations, such as in Jupyter notebooks or test scripts. 
This is not intended for production use, but rather as a reference for how to implement and use tools within the system.

"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tools.schemas import SemanticSearchInput, ShowExamplesInput
from utils.data_utils import apply_filters, records_to_examples, resolve_value, semantic_rank


def show_examples(df: pd.DataFrame, args: ShowExamplesInput) -> dict[str, Any]:
    """Return examples matching optional category, intent, and text filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent, text_query=args.text_query)
    window = filtered.iloc[args.offset :]
    return {
        "examples": records_to_examples(window, args.limit),
        "count": int(len(filtered)),
        "returned": int(min(args.limit, len(window))),
        "offset": args.offset,
        "category": category,
        "intent": intent,
        "text_query": args.text_query,
    }


def semantic_search_examples(df: pd.DataFrame, args: SemanticSearchInput) -> dict[str, Any]:
    """Return token-overlap semantic examples for an unstructured query."""

    ranked = semantic_rank(df, args.query)
    positive = ranked[ranked["_score"] > 0]
    if positive.empty:
        positive = ranked
    return {
        "query": args.query,
        "examples": records_to_examples(positive.drop(columns=["_score"], errors="ignore"), args.limit),
        "returned": int(min(args.limit, len(positive))),
    }
