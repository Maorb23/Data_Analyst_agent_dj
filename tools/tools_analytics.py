"""Plotting and statistical analysis tools for the Bitext dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from tools.schemas import PlotDistributionInput, TokenLengthPlotInput, TokenLengthTTestInput
from utils.data_utils import apply_filters, resolve_value

GENERATED_DIR = Path("static") / "analyst_ui" / "generated"
GENERATED_URL_PREFIX = "/static/analyst_ui/generated"


def plot_intent_distribution(df: pd.DataFrame, args: PlotDistributionInput) -> dict[str, Any]:
    """Create a bar chart of intent distribution with optional filters."""

    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent)
    counts = filtered["intent"].value_counts().head(args.limit)
    title = f"Intent distribution{f' in {category}' if category else ''}"
    return _bar_chart(
        counts,
        title=title,
        xlabel="Intent",
        ylabel="Rows",
        filename_seed=f"intent_distribution:{category}:{intent}:{args.limit}:{len(filtered)}",
        payload={
            "chart_type": "bar",
            "metric": "intent_distribution",
            "category": category,
            "intent": intent,
            "total": int(len(filtered)),
        },
    )


def plot_avg_token_length_by_category(df: pd.DataFrame, args: TokenLengthPlotInput) -> dict[str, Any]:
    """Create a bar chart of average token length by category or intent."""

    text_column = _validated_column(args.text_column, {"instruction", "response"}, "text_column")
    group_by = _validated_column(args.group_by, {"category", "intent"}, "group_by")
    category = resolve_value(df, "category", args.category)
    intent = resolve_value(df, "intent", args.intent)
    filtered = apply_filters(df, category=category, intent=intent).copy()
    filtered["_token_length"] = filtered[text_column].map(_token_count)
    means = filtered.groupby(group_by)["_token_length"].mean().sort_values(ascending=False).head(args.limit)
    title = f"Average {text_column} token length by {group_by}"
    return _bar_chart(
        means,
        title=title,
        xlabel=group_by.capitalize(),
        ylabel="Average tokens",
        filename_seed=f"avg_tokens:{text_column}:{group_by}:{category}:{intent}:{args.limit}:{len(filtered)}",
        payload={
            "chart_type": "bar",
            "metric": "average_token_length",
            "text_column": text_column,
            "group_by": group_by,
            "category": category,
            "intent": intent,
            "total": int(len(filtered)),
        },
    )


def compare_token_length_ttest(df: pd.DataFrame, args: TokenLengthTTestInput) -> dict[str, Any]:
    """Run Welch's t-test comparing token lengths for two groups."""

    text_column = _validated_column(args.text_column, {"instruction", "response"}, "text_column")
    group_column = _validated_column(args.group_column, {"category", "intent"}, "group_column")
    group_a = resolve_value(df, group_column, args.group_a) or args.group_a
    group_b = resolve_value(df, group_column, args.group_b) or args.group_b
    sample_a = df[df[group_column].str.casefold() == str(group_a).casefold()][text_column].map(_token_count)
    sample_b = df[df[group_column].str.casefold() == str(group_b).casefold()][text_column].map(_token_count)
    if len(sample_a) < 2 or len(sample_b) < 2:
        return {
            "test": "welch_t_test",
            "text_column": text_column,
            "group_column": group_column,
            "group_a": group_a,
            "group_b": group_b,
            "n_a": int(len(sample_a)),
            "n_b": int(len(sample_b)),
            "error": "Need at least two rows in each group for a t-test.",
        }
    result = stats.ttest_ind(sample_a, sample_b, equal_var=False, nan_policy="omit")
    return {
        "test": "welch_t_test",
        "text_column": text_column,
        "group_column": group_column,
        "group_a": group_a,
        "group_b": group_b,
        "n_a": int(len(sample_a)),
        "n_b": int(len(sample_b)),
        "mean_a": float(sample_a.mean()),
        "mean_b": float(sample_b.mean()),
        "difference_mean_a_minus_b": float(sample_a.mean() - sample_b.mean()),
        "t_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
    }


def _bar_chart(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    filename_seed: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Render a bar chart and return web-friendly metadata."""

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(filename_seed.encode("utf-8")).hexdigest()[:12]
    filename = f"{digest}.png"
    path = GENERATED_DIR / filename
    if not series.empty:
        fig_width = max(8, min(15, 0.55 * len(series)))
        fig, ax = plt.subplots(figsize=(fig_width, 5.8), dpi=150)
        colors = ["#0f766e" if i % 2 == 0 else "#2563eb" for i in range(len(series))]
        series.plot(kind="bar", ax=ax, color=colors)
        ax.set_title(title, fontsize=13, pad=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelrotation=35)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
        ax.text(0.5, 0.5, "No rows match this request", ha="center", va="center", fontsize=13)
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    rows = [{"value": str(index), "metric": float(value)} for index, value in series.items()]
    return {
        **payload,
        "rows": rows,
        "image_path": str(path),
        "image_url": f"{GENERATED_URL_PREFIX}/{filename}",
    }


def _token_count(text: str) -> int:
    """Count whitespace-delimited tokens in text."""

    return len(str(text).split())


def _validated_column(value: str, allowed: set[str], field_name: str) -> str:
    """Validate a column-like option from tool input."""

    normalized = str(value).casefold().strip()
    if normalized not in allowed:
        raise ValueError(f"{field_name} must be one of: {', '.join(sorted(allowed))}.")
    return normalized
