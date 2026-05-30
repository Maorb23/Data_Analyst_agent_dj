"""Stateless Nebius LLM tool-using agent."""

from __future__ import annotations

from typing import Any

import pandas as pd

from service.llm import NebiusLLM
from tools.schemas import (
    CountRowsInput,
    DistributionInput,
    EmptyInput,
    ListIntentsInput,
    SemanticSearchInput,
    ShowExamplesInput,
    SummaryInput,
    PercentageInput,
    PlotDistributionInput,
    TokenLengthPlotInput,
    TokenLengthTTestInput,
)
from tools.tools_analytics import (
    compare_token_length_ttest,
    plot_avg_token_length_by_category,
    plot_intent_distribution,
)
from tools.tools_examples import semantic_search_examples, show_examples
from tools.tools_stats import (
    category_distribution,
    category_intent_percentage,
    count_rows,
    intent_distribution,
    list_categories,
    list_intents,
)
from tools.tools_summary import summarize_category, summarize_intent, summarize_responses
from utils.data_utils import unique_values


def dataset_metadata(df: pd.DataFrame) -> dict[str, Any]:
    """Return compact metadata for LLM planning."""

    return {
        "columns": list(df.columns),
        "row_count": int(len(df)),
        "categories": unique_values(df, "category"),
        "intents": unique_values(df, "intent"),
    }


def run_stateless_llm_agent(df: pd.DataFrame, query: str, llm: NebiusLLM) -> dict[str, Any]:
    """Run one stateless LLM-planned tool call and grounded answer."""

    route, route_trace = llm.classify_route(query)
    steps: list[dict[str, Any]] = [{"node": "router", "route": route, "llm": route_trace}]
    if route == "out_of_scope":
        answer = (
            "I can only answer questions about the loaded Bitext customer-service dataset. "
            "Try asking about categories, intents, counts, distributions, examples, or response summaries."
        )
        return {"route": route, "answer": answer, "steps": steps}

    plan, plan_trace = llm.plan_tool_call(query, dataset_metadata(df), state_snapshot={})
    steps.append({"node": "llm_tool_planner", "llm": plan_trace, "plan": plan.model_dump() if plan else None})
    if plan is None:
        raise RuntimeError("LLM tool planning was unavailable.")

    observation = execute_tool_plan(df, plan.tool_name, plan.args)
    steps.append(
        {
            "tool": plan.tool_name,
            "args": plan.args,
            "observation": _short_observation(plan.tool_name, observation),
            "raw": observation,
        }
    )
    answer = _deterministic_answer(plan.tool_name, observation)
    if answer is None:
        answer = llm.summarize_payload(query, {"tool": plan.tool_name, "observation": observation})
    if not answer:
        answer = f"Tool `{plan.tool_name}` returned: {observation}"
    return {"route": route, "answer": answer, "steps": steps}


def execute_tool_plan(df: pd.DataFrame, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Validate args and execute a planned tool call."""

    if tool_name == "list_categories":
        return list_categories(df, EmptyInput())
    if tool_name == "list_intents":
        return list_intents(df, ListIntentsInput(**args))
    if tool_name == "count_rows":
        return count_rows(df, CountRowsInput(**args))
    if tool_name == "category_distribution":
        return category_distribution(df, DistributionInput(**args))
    if tool_name == "intent_distribution":
        return intent_distribution(df, DistributionInput(**args))
    if tool_name == "category_intent_percentage":
        return category_intent_percentage(df, PercentageInput(**args))
    if tool_name == "plot_intent_distribution":
        return plot_intent_distribution(df, PlotDistributionInput(**args))
    if tool_name == "plot_avg_token_length_by_category":
        return plot_avg_token_length_by_category(df, TokenLengthPlotInput(**args))
    if tool_name == "compare_token_length_ttest":
        return compare_token_length_ttest(df, TokenLengthTTestInput(**args))
    if tool_name == "show_examples":
        return show_examples(df, ShowExamplesInput(**args))
    if tool_name == "semantic_search_examples":
        return semantic_search_examples(df, SemanticSearchInput(**args))
    if tool_name == "summarize_category":
        return summarize_category(df, SummaryInput(**args))
    if tool_name == "summarize_intent":
        return summarize_intent(df, SummaryInput(**args))
    if tool_name == "summarize_responses":
        return summarize_responses(df, SummaryInput(**args))
    raise ValueError(f"Unsupported planned tool: {tool_name}")


def _short_observation(tool_name: str, observation: dict[str, Any]) -> str:
    """Create a concise log line for a tool observation."""

    if "count" in observation:
        return f"{observation['count']} rows/items"
    if "returned" in observation:
        return f"{observation['returned']} examples returned"
    if "distribution" in observation:
        return f"{len(observation['distribution'])} distribution rows"
    if "row_count" in observation:
        return f"{observation['row_count']} rows summarized"
    if "percentage" in observation:
        return f"{observation['percentage']:.2f}%"
    if "image_url" in observation:
        return f"chart created at {observation['image_url']}"
    if observation.get("test") == "welch_t_test":
        return f"Welch t-test p={observation.get('p_value')}"
    return f"{tool_name} completed"


def _deterministic_answer(tool_name: str, observation: dict[str, Any]) -> str | None:
    """Return exact answers for tools whose payloads should not be paraphrased by an LLM."""

    if tool_name == "show_examples":
        examples = observation.get("examples", [])
        if not examples:
            return "No examples found."
        lines = [
            f"Found {observation.get('count', len(examples))} matching rows. "
            f"Here are {len(examples)} examples:"
        ]
        for index, item in enumerate(examples, start=1):
            lines.append(
                f"{index}. [{item['category']} / {item['intent']}] "
                f"Instruction: {item['instruction']} Response: {item['response']}"
            )
        return "\n".join(lines)
    if tool_name == "count_rows":
        return f"There are {observation.get('count', 0)} matching rows."
    if tool_name == "list_categories":
        return "The dataset categories are: " + ", ".join(observation.get("categories", [])) + "."
    if tool_name == "category_intent_percentage":
        return (
            f"{observation.get('percentage', 0.0):.2f}% of category '{observation.get('category')}' "
            f"has intent '{observation.get('intent')}' "
            f"({observation.get('numerator', 0)} of {observation.get('denominator', 0)} rows)."
        )
    if tool_name in {"plot_intent_distribution", "plot_avg_token_length_by_category"}:
        return f"Created chart: {observation.get('image_url')}"
    if tool_name == "compare_token_length_ttest":
        if observation.get("error"):
            return observation["error"]
        return (
            f"Welch t-test on {observation['text_column']} token length by {observation['group_column']}: "
            f"{observation['group_a']} mean={observation['mean_a']:.2f} (n={observation['n_a']}), "
            f"{observation['group_b']} mean={observation['mean_b']:.2f} (n={observation['n_b']}), "
            f"t={observation['t_statistic']:.3f}, p={observation['p_value']:.4g}."
        )
    return None
