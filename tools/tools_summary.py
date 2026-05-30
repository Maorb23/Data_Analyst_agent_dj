"""Summary-oriented dataset tools."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from tools.schemas import SummaryInput
from utils.data_utils import apply_filters, compact_list, records_to_examples, resolve_value, tokenize

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "you",
    "your",
    "about",
    "have",
    "this",
    "from",
    "please",
    "would",
    "could",
    "want",
    "need",
    "help",
    "into",
    "will",
    "been",
    "they",
    "them",
}


def summarize_category(df: pd.DataFrame, args: SummaryInput) -> dict[str, Any]:
    """Summarize a category with intent mix and representative examples."""

    category = resolve_value(df, "category", args.category)
    filtered = apply_filters(df, category=category)
    return _summary_payload(filtered, label=f"category {category or 'all categories'}", limit=args.limit)


def summarize_intent(df: pd.DataFrame, args: SummaryInput) -> dict[str, Any]:
    """Summarize an intent with category mix and representative examples."""

    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, intent=intent)
    return _summary_payload(filtered, label=f"intent {intent or 'all intents'}", limit=args.limit)


def summarize_responses(df: pd.DataFrame, args: SummaryInput) -> dict[str, Any]:
    """Summarize response style for optional category or intent filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent)
    return _summary_payload(filtered, label="responses", limit=args.limit)


def _summary_payload(filtered: pd.DataFrame, label: str, limit: int) -> dict[str, Any]:
    """Build a compact deterministic summary payload."""

    if filtered.empty:
        return {"summary": f"No rows found for {label}.", "row_count": 0, "examples": []}

    intent_counts = filtered["intent"].value_counts().head(limit)
    category_counts = filtered["category"].value_counts().head(limit)
    words = Counter()
    for response in filtered["response"].head(200):
        words.update(token for token in tokenize(response) if token not in STOPWORDS and len(token) > 2)
    top_terms = [term for term, _ in words.most_common(8)]
    summary = (
        f"{label.capitalize()} covers {len(filtered)} rows. "
        f"Top categories: {compact_list(category_counts.index.astype(str).tolist(), 5)}. "
        f"Top intents: {compact_list(intent_counts.index.astype(str).tolist(), 5)}. "
        f"Common response terms include: {compact_list(top_terms, 8)}."
    )
    return {
        "summary": summary,
        "row_count": int(len(filtered)),
        "top_categories": [{"value": str(k), "count": int(v)} for k, v in category_counts.items()],
        "top_intents": [{"value": str(k), "count": int(v)} for k, v in intent_counts.items()],
        "examples": records_to_examples(filtered, min(3, limit)),
    }
