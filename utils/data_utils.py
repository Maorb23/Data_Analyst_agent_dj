"""Dataset loading, validation, filtering, and formatting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS = ["flags", "instruction", "category", "intent", "response"]
TEXT_COLUMNS = ["flags", "instruction", "category", "intent", "response"]


@dataclass(frozen=True)
class DatasetInfo:
    """Small metadata object describing a loaded dataset."""

    path: str
    row_count: int
    categories: list[str]
    intents: list[str]


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load a CSV/JSON/Parquet dataset and validate the Bitext columns."""

    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Provide --data-path pointing to a Bitext CSV file."
        )

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".json", ".jsonl"}:
        df = pd.read_json(path, lines=suffix == ".jsonl")
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError("Unsupported dataset format. Use CSV, JSON, JSONL, or Parquet.")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED_COLUMNS)}."
        )

    df = df.copy()
    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna("").astype(str)
    return df[REQUIRED_COLUMNS]


def dataset_info(df: pd.DataFrame, path: str | Path) -> DatasetInfo:
    """Return row count plus sorted category and intent metadata."""

    return DatasetInfo(
        path=str(path),
        row_count=len(df),
        categories=sorted(df["category"].dropna().astype(str).unique().tolist()),
        intents=sorted(df["intent"].dropna().astype(str).unique().tolist()),
    )


def unique_values(df: pd.DataFrame, column: str) -> list[str]:
    """Return sorted unique string values from a dataframe column."""

    return sorted(df[column].dropna().astype(str).unique().tolist())


def apply_filters(
    df: pd.DataFrame,
    category: str | None = None,
    intent: str | None = None,
    text_query: str | None = None,
) -> pd.DataFrame:
    """Filter rows by category, intent, and full-text token query case-insensitively."""

    filtered = df
    if category:
        category_match = filtered["category"].str.casefold() == category.casefold()
        filtered = filtered[category_match]
    if intent:
        intent_match = filtered["intent"].str.casefold() == intent.casefold()
        filtered = filtered[intent_match]
    if text_query:
        needle = text_query.casefold()
        haystack = (
            filtered["instruction"].str.casefold()
            + " "
            + filtered["intent"].str.casefold()
            + " "
            + filtered["category"].str.casefold()
            + " "
            + filtered["response"].str.casefold()
        )
        filtered = filtered[haystack.str.contains(needle, regex=False)]
    return filtered


def resolve_value(df: pd.DataFrame, column: str, user_value: str | None) -> str | None:
    """Resolve a user-provided category/intent to the canonical dataset value."""

    if not user_value:
        return None
    value = user_value.strip()
    if not value:
        return None
    exact = df[df[column].str.casefold() == value.casefold()]
    if not exact.empty:
        return exact.iloc[0][column]
    normalized_value = normalize_label(value)
    normalized_column = df[column].map(normalize_label)
    normalized_exact = df[normalized_column == normalized_value]
    if not normalized_exact.empty:
        return normalized_exact.iloc[0][column]
    contains = df[df[column].str.casefold().str.contains(value.casefold(), regex=False)]
    if not contains.empty:
        return contains.iloc[0][column]
    return value


def normalize_label(value: str) -> str:
    """Normalize labels so 'Cancel Order' and 'cancel_order' can match."""

    return "".join(char for char in str(value).casefold() if char.isalnum())


def matching_values(df: pd.DataFrame, column: str, query: str, limit: int = 5) -> list[str]:
    """Find likely category or intent values for a natural-language query."""

    normalized_query = query.casefold()
    candidates = unique_values(df, column)
    direct = [value for value in candidates if value.casefold() in normalized_query]
    contains = [value for value in candidates if normalized_query in value.casefold()]
    token_matches = []
    query_tokens = tokenize(query)
    for value in candidates:
        if query_tokens.intersection(tokenize(value)):
            token_matches.append(value)
    seen: set[str] = set()
    ordered = []
    for value in direct + contains + token_matches:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered[:limit]


def tokenize(text: str) -> set[str]:
    """Tokenize text into simple lowercase alphanumeric terms."""

    token = []
    tokens: set[str] = set()
    for char in text.casefold():
        if char.isalnum():
            token.append(char)
        elif token:
            tokens.add("".join(token))
            token = []
    if token:
        tokens.add("".join(token))
    return tokens


def semantic_rank(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Rank rows with a deterministic token-overlap score across text fields."""

    query_tokens = tokenize(query)
    if not query_tokens:
        return df.assign(_score=0)

    def score_row(row: pd.Series) -> int:
        text = " ".join(str(row[column]) for column in TEXT_COLUMNS)
        row_tokens = tokenize(text)
        return len(query_tokens.intersection(row_tokens))

    ranked = df.copy()
    ranked["_score"] = ranked.apply(score_row, axis=1)
    return ranked.sort_values(["_score", "category", "intent"], ascending=[False, True, True])


def format_distribution(series: pd.Series, limit: int | None = None) -> list[dict[str, int]]:
    """Format a pandas value-counts series as a JSON-serializable list."""

    rows = series.astype(int)
    if limit:
        rows = rows.head(limit)
    return [{"value": str(index), "count": int(count)} for index, count in rows.items()]


def records_to_examples(rows: pd.DataFrame, limit: int = 5) -> list[dict[str, str]]:
    """Convert dataframe rows to compact example dictionaries."""

    examples = []
    for _, row in rows.head(limit).iterrows():
        examples.append(
            {
                "category": str(row["category"]),
                "intent": str(row["intent"]),
                "instruction": str(row["instruction"]),
                "response": str(row["response"]),
            }
        )
    return examples


def compact_list(values: Iterable[str], max_items: int = 12) -> str:
    """Render a compact comma-separated list with overflow count."""

    items = list(values)
    if len(items) <= max_items:
        return ", ".join(items)
    shown = ", ".join(items[:max_items])
    return f"{shown}, and {len(items) - max_items} more"
