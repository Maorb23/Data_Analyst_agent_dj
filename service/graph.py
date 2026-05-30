"""LangGraph workflow for the Bitext analyst agent."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from service.llm import NebiusLLM
from service.llm_stateless import dataset_metadata, execute_tool_plan
from service.profile import ProfileStore
from tools.schemas import (
    CountRowsInput,
    DistributionInput,
    EmptyInput,
    ListIntentsInput,
    PercentageInput,
    PlotDistributionInput,
    SemanticSearchInput,
    ShowExamplesInput,
    SummaryInput,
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
from utils.data_utils import matching_values, unique_values


class AnalystState(TypedDict, total=False):
    """State persisted by LangGraph checkpoints."""

    messages: Annotated[list[dict[str, str]], operator.add]
    user_id: str
    route: str
    answer: str
    steps: list[dict[str, Any]]
    last_category: str | None
    last_intent: str | None
    last_limit: int
    last_offset: int
    last_counts: list[int]
    pending_recommendation: str | None


def build_graph(df: pd.DataFrame, profile_store: ProfileStore, llm: NebiusLLM) -> StateGraph:
    """Build the LangGraph state machine."""

    workflow: StateGraph = StateGraph(AnalystState)

    def router_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        query = _latest_user_message(state)
        route, llm_trace = llm.classify_route(query, state.get("pending_recommendation"))
        user_id = _user_id(state, config)
        profile_store.update_from_query(user_id, query, route)
        return {"route": route, "steps": [{"node": "router", "route": route, "llm": llm_trace}]}

    def execute_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        query = _latest_user_message(state)
        try:
            result = _execute_dataset_query(df, query, state, llm)
        except Exception as exc:
            result = {
                "answer": f"I could not finish that dataset query cleanly: {exc}",
                "steps": [{"node": "fallback", "error": str(exc)}],
            }
        result["steps"] = state.get("steps", []) + result.get("steps", [])
        return {
            **result,
            "messages": [{"role": "assistant", "content": result["answer"]}],
            "pending_recommendation": None,
        }

    def out_of_scope_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        answer = (
            "I can only answer questions about the loaded Bitext customer-service dataset. "
            "Try asking about categories, intents, counts, distributions, examples, or response summaries."
        )
        return {
            "answer": answer,
            "steps": state.get("steps", []) + [{"node": "out_of_scope"}],
            "messages": [{"role": "assistant", "content": answer}],
        }

    def profile_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        user_id = _user_id(state, config)
        answer = profile_store.describe(user_id)
        return {
            "answer": answer,
            "steps": state.get("steps", []) + [{"node": "profile_query"}],
            "messages": [{"role": "assistant", "content": answer}],
        }

    def recommend_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        user_id = _user_id(state, config)
        recommendation = _recommend_query(profile_store, user_id, state, llm)
        answer = f'Based on your recent dataset questions, I suggest: "{recommendation}" Should I run it?'
        return {
            "answer": answer,
            "pending_recommendation": recommendation,
            "steps": state.get("steps", []) + [{"node": "query_recommendation", "suggested_query": recommendation}],
            "messages": [{"role": "assistant", "content": answer}],
        }

    def confirmation_node(state: AnalystState, config: RunnableConfig) -> dict[str, Any]:
        query = _latest_user_message(state).strip()
        pending = state.get("pending_recommendation")
        lowered = query.casefold()
        if pending and lowered in {"yes", "y", "sure", "run it", "do it", "please do", "go ahead", "confirm"}:
            result = _execute_dataset_query(df, pending, state, llm)
            steps = state.get("steps", []) + [{"node": "confirmation_or_refinement", "confirmed_query": pending}]
            steps.extend(result.get("steps", []))
            return {
                **result,
                "steps": steps,
                "messages": [{"role": "assistant", "content": result["answer"]}],
                "pending_recommendation": None,
            }
        if "instead" in lowered or "change" in lowered:
            suggestion = query
            answer = f'Okay, I updated the suggested query to: "{suggestion}" Should I run it?'
            return {
                "answer": answer,
                "pending_recommendation": suggestion,
                "steps": state.get("steps", []) + [{"node": "confirmation_or_refinement", "refined_query": suggestion}],
                "messages": [{"role": "assistant", "content": answer}],
            }
        answer = "No problem. I will wait for another dataset question."
        return {
            "answer": answer,
            "pending_recommendation": None,
            "steps": state.get("steps", []) + [{"node": "confirmation_or_refinement", "cancelled": True}],
            "messages": [{"role": "assistant", "content": answer}],
        }

    workflow.add_node("router", router_node)
    workflow.add_node("execute", execute_node)
    workflow.add_node("out_of_scope", out_of_scope_node)
    workflow.add_node("profile_query", profile_node)
    workflow.add_node("query_recommendation", recommend_node)
    workflow.add_node("confirmation_or_refinement", confirmation_node)
    workflow.set_entry_point("router")
    workflow.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "structured": "execute",
            "unstructured": "execute",
            "out_of_scope": "out_of_scope",
            "query_recommendation": "query_recommendation",
            "profile_query": "profile_query",
            "confirmation_or_refinement": "confirmation_or_refinement",
        },
    )
    for node in ["execute", "out_of_scope", "profile_query", "query_recommendation", "confirmation_or_refinement"]:
        workflow.add_edge(node, END)
    return workflow


def _execute_dataset_query(df: pd.DataFrame, query: str, state: AnalystState, llm: NebiusLLM) -> dict[str, Any]:
    """Plan and execute deterministic tool calls for one dataset query."""

    q = query.casefold()
    steps: list[dict[str, Any]] = [{"node": "agent", "query": query}]
    category = _extract_value(df, "category", query) or (state.get("last_category") if "more" in q else None)
    intent = _extract_value(df, "intent", query) or (state.get("last_intent") if "what about" not in q else None)
    limit = _extract_limit(query, default=5)
    offset = int(state.get("last_offset", 0) or 0)
    if "more" in q:
        offset += int(state.get("last_limit", limit) or limit)
    else:
        offset = 0

    if "last two" in q and "total" in q:
        counts = list(state.get("last_counts", []))[-2:]
        answer = f"The total count of the last two count results is {sum(counts)}." if counts else "I do not have two previous count results in this session yet."
        return {"answer": answer, "steps": steps, "last_counts": state.get("last_counts", [])}

    analytic = _try_deterministic_analytics(df, query, steps)
    if analytic:
        return analytic

    if "percentage" in q or "percent" in q:
        category_for_percentage = _extract_explicit_filter(df, "category", query) or _extract_value(df, "category", query)
        intent_for_percentage = _extract_explicit_filter(df, "intent", query) or _extract_value(df, "intent", query)
        if category_for_percentage and intent_for_percentage:
            args = PercentageInput(category=category_for_percentage, intent=intent_for_percentage)
            obs = category_intent_percentage(df, args)
            steps.append(_tool_step("category_intent_percentage", args.model_dump(), _planned_observation(obs), obs))
            return {
                "answer": _deterministic_answer_for_planned_tool("category_intent_percentage", obs),
                "steps": steps,
                "last_category": obs.get("category"),
                "last_intent": obs.get("intent"),
            }

    llm_planned = _try_llm_tool_plan(df, query, state, llm, steps)
    if llm_planned:
        return llm_planned

    if "categories" in q and ("exist" in q or "what" in q or "list" in q):
        obs = list_categories(df, EmptyInput())
        steps.append(_tool_step("list_categories", {}, f"{obs['count']} categories found", obs))
        answer = "The dataset categories are: " + ", ".join(obs["categories"]) + "."
        return {"answer": answer, "steps": steps, "last_category": None, "last_intent": None}

    if "intent" in q and ("distribution" in q or "breakdown" in q):
        args = DistributionInput(category=category, limit=limit if "top" in q else None)
        obs = intent_distribution(df, args)
        steps.append(_tool_step("intent_distribution", args.model_dump(), f"{len(obs['distribution'])} intent groups", obs))
        answer = llm.summarize_payload(query, obs) or _distribution_answer(
            "intent", obs["distribution"], obs["total"], category=obs.get("category")
        )
        return {"answer": answer, "steps": steps, "last_category": obs.get("category"), "last_intent": None}

    if "category" in q and ("distribution" in q or "breakdown" in q):
        args = DistributionInput(intent=intent, limit=limit if "top" in q else None)
        obs = category_distribution(df, args)
        steps.append(_tool_step("category_distribution", args.model_dump(), f"{len(obs['distribution'])} category groups", obs))
        answer = llm.summarize_payload(query, obs) or _distribution_answer("category", obs["distribution"], obs["total"])
        return {"answer": answer, "steps": steps, "last_category": None, "last_intent": intent}

    if "intent" in q and ("exist" in q or "list" in q):
        args = ListIntentsInput(category=category)
        obs = list_intents(df, args)
        steps.append(_tool_step("list_intents", args.model_dump(), f"{obs['count']} intents found", obs))
        scope = f" in {obs['category']}" if obs.get("category") else ""
        answer = f"The dataset has {obs['count']} intents{scope}: " + ", ".join(obs["intents"]) + "."
        return {"answer": answer, "steps": steps, "last_category": obs.get("category"), "last_intent": None}

    if "how many" in q or "count" in q or "what about" in q:
        if "what about" in q and not category and not intent:
            category = _extract_value(df, "category", query)
            intent = _extract_value(df, "intent", query)
        text_query = _semantic_phrase(query) if not category and not intent else None
        args = CountRowsInput(category=category, intent=intent, text_query=text_query)
        obs = count_rows(df, args)
        steps.append(_tool_step("count_rows", args.model_dump(), f"{obs['count']} rows found", obs))
        label = _filter_label(obs.get("category"), obs.get("intent"), obs.get("text_query"))
        counts = list(state.get("last_counts", [])) + [int(obs["count"])]
        answer = f"There are {obs['count']} rows for {label}."
        return {
            "answer": answer,
            "steps": steps,
            "last_category": obs.get("category"),
            "last_intent": obs.get("intent"),
            "last_counts": counts[-10:],
        }

    if "summarize" in q or "summary" in q:
        args = SummaryInput(category=category, intent=intent)
        if intent or "intent" in q:
            obs = summarize_intent(df, args)
            tool_name = "summarize_intent"
        elif category:
            obs = summarize_category(df, args)
            tool_name = "summarize_category"
        else:
            obs = summarize_responses(df, args)
            tool_name = "summarize_responses"
        steps.append(_tool_step(tool_name, args.model_dump(), f"{obs['row_count']} rows summarized", obs))
        answer = llm.summarize_payload(query, obs) or obs["summary"]
        return {"answer": answer, "steps": steps, "last_category": category, "last_intent": intent}

    if "example" in q or "show me" in q or "more" in q:
        text_query = None if category or intent or "more" in q else _semantic_phrase(query)
        args = ShowExamplesInput(category=category, intent=intent, text_query=text_query, limit=limit, offset=offset)
        obs = show_examples(df, args)
        steps.append(_tool_step("show_examples", args.model_dump(), f"{obs['returned']} examples returned", obs))
        answer = _examples_answer(obs["examples"], obs["count"], obs.get("category"), obs.get("intent"), obs.get("text_query"))
        return {
            "answer": answer,
            "steps": steps,
            "last_category": obs.get("category"),
            "last_intent": obs.get("intent"),
            "last_limit": limit,
            "last_offset": offset,
        }

    args = SemanticSearchInput(query=query, limit=limit)
    obs = semantic_search_examples(df, args)
    steps.append(_tool_step("semantic_search_examples", args.model_dump(), f"{obs['returned']} examples returned", obs))
    answer = _examples_answer(obs["examples"], obs["returned"], None, None, query)
    return {"answer": answer, "steps": steps, "last_limit": limit, "last_offset": 0}


def _latest_user_message(state: AnalystState) -> str:
    """Return the latest user message from accumulated state."""

    for message in reversed(state.get("messages", [])):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _user_id(state: AnalystState, config: dict[str, Any]) -> str:
    """Resolve user id from state or LangGraph config."""

    configurable = config.get("configurable", {}) if config else {}
    return str(state.get("user_id") or configurable.get("user_id") or "local_user")


def _extract_value(df: pd.DataFrame, column: str, query: str) -> str | None:
    """Extract likely category or intent value from a query."""

    explicit = _extract_explicit_filter(df, column, query)
    if explicit:
        return explicit
    matches = matching_values(df, column, query, limit=1)
    if matches:
        return matches[0]
    lowered = query.casefold()
    aliases = {
        "money back": "refund",
        "refunds": "refund",
        "complaints": "complaint",
        "shipping": "shipping",
        "account": "account",
    }
    for phrase, alias in aliases.items():
        if phrase in lowered:
            matches = matching_values(df, column, alias, limit=1)
            if matches:
                return matches[0]
    return None


def _extract_explicit_filter(df: pd.DataFrame, column: str, query: str) -> str | None:
    """Extract explicit phrases like 'category Contact' or 'intent Cancel Order'."""

    labels = unique_values(df, column)
    q = query.casefold()
    triggers = [column]
    if column == "category":
        triggers.extend(["in category", "from category"])
    if column == "intent":
        triggers.extend(["with intent", "has intent", "intent is"])
    for trigger in triggers:
        trigger_index = q.find(trigger)
        if trigger_index == -1:
            continue
        after = query[trigger_index + len(trigger) :]
        after = re.sub(r"^[\s:=#'\"`]+", "", after)
        for label in labels:
            if after.casefold().startswith(label.casefold()):
                return label
            if after.casefold().startswith(label.replace("_", " ").casefold()):
                return label
    return None


def _extract_limit(query: str, default: int = 5) -> int:
    """Extract a requested example/distribution limit."""

    match = re.search(r"\b(\d{1,2})\b", query)
    if not match:
        return default
    return max(1, min(25, int(match.group(1))))


def _semantic_phrase(query: str) -> str | None:
    """Extract a lightweight text query for semantic-ish matching."""

    q = query.strip()
    for prefix in ["show me examples of", "show examples of", "examples of", "people wanting", "wanting"]:
        if prefix in q.casefold():
            index = q.casefold().index(prefix) + len(prefix)
            return q[index:].strip(" .?") or None
    return None


def _tool_step(tool: str, args: dict[str, Any], observation: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Create a standardized tool trace item."""

    return {"tool": tool, "args": args, "observation": observation, "raw": raw}


def _distribution_answer(kind: str, rows: list[dict[str, int]], total: int, category: str | None = None) -> str:
    """Render a distribution answer."""

    scope = f" in the {category} category" if category else ""
    if not rows:
        return f"No {kind} distribution rows were found{scope}."
    lines = [f"{item['value']}: {item['count']}" for item in rows]
    return f"{kind.capitalize()} distribution{scope} across {total} rows:\n" + "\n".join(f"- {line}" for line in lines)


def _examples_answer(
    examples: list[dict[str, str]],
    total: int,
    category: str | None,
    intent: str | None,
    text_query: str | None,
) -> str:
    """Render examples as a readable answer."""

    label = _filter_label(category, intent, text_query)
    if not examples:
        return f"No examples found for {label}."
    lines = [f"Found {total} matching rows for {label}. Here are {len(examples)} examples:"]
    for index, item in enumerate(examples, start=1):
        lines.append(
            f"{index}. [{item['category']} / {item['intent']}] "
            f"Instruction: {item['instruction']} Response: {item['response']}"
        )
    return "\n".join(lines)


def _filter_label(category: str | None, intent: str | None, text_query: str | None) -> str:
    """Describe active filters."""

    parts = []
    if category:
        parts.append(f"category '{category}'")
    if intent:
        parts.append(f"intent '{intent}'")
    if text_query:
        parts.append(f"text query '{text_query}'")
    return " and ".join(parts) if parts else "the full dataset"


def _recommend_query(profile_store: ProfileStore, user_id: str, state: AnalystState, llm: NebiusLLM) -> str:
    """Recommend a next query from profile and conversation state without executing it."""

    profile = profile_store.load(user_id)
    llm_suggestion = llm.recommend_query(
        profile.to_dict(),
        {
            "last_category": state.get("last_category"),
            "last_intent": state.get("last_intent"),
            "last_counts": state.get("last_counts"),
            "pending_recommendation": state.get("pending_recommendation"),
        },
    )
    if llm_suggestion:
        return llm_suggestion
    if profile.analytical_interests:
        topic = profile.analytical_interests[0]
        if "distribution" in topic:
            return "Show the category distribution."
        return f"Show 5 examples about {topic}."
    if state.get("last_category"):
        return f"What is the distribution of intents in the {state['last_category']} category?"
    return "What categories exist in the dataset?"


def _try_llm_tool_plan(
    df: pd.DataFrame,
    query: str,
    state: AnalystState,
    llm: NebiusLLM,
    steps: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Let the LLM choose and execute one dataset tool when available."""

    plan, plan_trace = llm.plan_tool_call(
        query,
        dataset_metadata(df),
        state_snapshot={
            "last_category": state.get("last_category"),
            "last_intent": state.get("last_intent"),
            "last_limit": state.get("last_limit"),
            "last_offset": state.get("last_offset"),
            "last_counts": state.get("last_counts"),
            "pending_recommendation": state.get("pending_recommendation"),
        },
    )
    if plan is None:
        return None

    steps.append({"node": "llm_tool_planner", "llm": plan_trace, "plan": plan.model_dump()})
    obs = execute_tool_plan(df, plan.tool_name, plan.args)
    steps.append(_tool_step(plan.tool_name, plan.args, _planned_observation(obs), obs))
    answer = _deterministic_answer_for_planned_tool(plan.tool_name, obs)
    if answer is None:
        answer = llm.summarize_payload(query, {"tool": plan.tool_name, "observation": obs})
    if not answer:
        answer = f"Tool `{plan.tool_name}` returned: {obs}"

    update: dict[str, Any] = {"answer": answer, "steps": steps}
    if plan.tool_name == "count_rows":
        update["last_category"] = obs.get("category")
        update["last_intent"] = obs.get("intent")
        update["last_counts"] = (list(state.get("last_counts", [])) + [int(obs.get("count", 0))])[-10:]
    elif plan.tool_name == "show_examples":
        update["last_category"] = obs.get("category")
        update["last_intent"] = obs.get("intent")
        update["last_limit"] = int(plan.args.get("limit") or 5)
        update["last_offset"] = int(plan.args.get("offset") or 0)
    elif plan.tool_name in {"intent_distribution", "summarize_category"}:
        update["last_category"] = plan.args.get("category")
    elif plan.tool_name in {"category_distribution", "summarize_intent"}:
        update["last_intent"] = plan.args.get("intent")
    return update


def _planned_observation(observation: dict[str, Any]) -> str:
    """Format a short observation for an LLM-planned tool."""

    if "returned" in observation:
        return f"{observation['returned']} examples returned"
    if "count" in observation:
        return f"{observation['count']} rows/items"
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
    return "tool completed"


def _deterministic_answer_for_planned_tool(tool_name: str, obs: dict[str, Any]) -> str | None:
    """Render exact tool outputs without asking the LLM to reinterpret them."""

    if tool_name == "show_examples":
        return _examples_answer(
            obs.get("examples", []),
            int(obs.get("count", 0)),
            obs.get("category"),
            obs.get("intent"),
            obs.get("text_query"),
        )
    if tool_name == "semantic_search_examples":
        return _examples_answer(
            obs.get("examples", []),
            int(obs.get("returned", 0)),
            None,
            None,
            obs.get("query"),
        )
    if tool_name == "count_rows":
        label = _filter_label(obs.get("category"), obs.get("intent"), obs.get("text_query"))
        return f"There are {obs.get('count', 0)} rows for {label}."
    if tool_name == "list_categories":
        return "The dataset categories are: " + ", ".join(obs.get("categories", [])) + "."
    if tool_name == "list_intents":
        scope = f" in {obs['category']}" if obs.get("category") else ""
        return f"The dataset has {obs.get('count', 0)} intents{scope}: " + ", ".join(obs.get("intents", [])) + "."
    if tool_name == "intent_distribution":
        return _distribution_answer("intent", obs.get("distribution", []), int(obs.get("total", 0)), category=obs.get("category"))
    if tool_name == "category_distribution":
        return _distribution_answer("category", obs.get("distribution", []), int(obs.get("total", 0)))
    if tool_name == "category_intent_percentage":
        return (
            f"{obs.get('percentage', 0.0):.2f}% of category '{obs.get('category')}' "
            f"has intent '{obs.get('intent')}' "
            f"({obs.get('numerator', 0)} of {obs.get('denominator', 0)} rows)."
        )
    if tool_name in {"plot_intent_distribution", "plot_avg_token_length_by_category"}:
        chart_label = "intent distribution" if tool_name == "plot_intent_distribution" else "average token length"
        return f"Created a {chart_label} chart. It is shown below and available at {obs.get('image_url')}."
    if tool_name == "compare_token_length_ttest":
        if obs.get("error"):
            return obs["error"]
        return (
            f"Welch t-test on {obs['text_column']} token length by {obs['group_column']}: "
            f"{obs['group_a']} mean={obs['mean_a']:.2f} (n={obs['n_a']}), "
            f"{obs['group_b']} mean={obs['mean_b']:.2f} (n={obs['n_b']}), "
            f"difference={obs['difference_mean_a_minus_b']:.2f}, "
            f"t={obs['t_statistic']:.3f}, p={obs['p_value']:.4g}."
        )
    return None


def _try_deterministic_analytics(df: pd.DataFrame, query: str, steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Handle obvious chart and statistical requests exactly."""

    q = query.casefold()
    if any(word in q for word in ["plot", "chart", "graph", "visualize"]):
        category = _extract_value(df, "category", query)
        intent = _extract_value(df, "intent", query)
        if "token" in q and ("average" in q or "avg" in q or "mean" in q):
            text_column = "instruction" if "instruction" in q else "response"
            group_by = "intent" if "intent" in q and "category" not in q else "category"
            args = TokenLengthPlotInput(text_column=text_column, group_by=group_by, category=category, intent=intent)
            obs = plot_avg_token_length_by_category(df, args)
            steps.append(_tool_step("plot_avg_token_length_by_category", args.model_dump(), _planned_observation(obs), obs))
            return {"answer": _deterministic_answer_for_planned_tool("plot_avg_token_length_by_category", obs), "steps": steps}
        if "intent" in q and "distribution" in q:
            args = PlotDistributionInput(category=category, intent=intent)
            obs = plot_intent_distribution(df, args)
            steps.append(_tool_step("plot_intent_distribution", args.model_dump(), _planned_observation(obs), obs))
            return {"answer": _deterministic_answer_for_planned_tool("plot_intent_distribution", obs), "steps": steps}

    if "t-test" in q or "t test" in q or "ttest" in q or "significant" in q:
        text_column = "instruction" if "instruction" in q else "response"
        group_column = "intent" if "intent" in q and "category" not in q else "category"
        values = _extract_two_groups(df, group_column, query)
        if values:
            args = TokenLengthTTestInput(text_column=text_column, group_column=group_column, group_a=values[0], group_b=values[1])
            obs = compare_token_length_ttest(df, args)
            steps.append(_tool_step("compare_token_length_ttest", args.model_dump(), _planned_observation(obs), obs))
            return {"answer": _deterministic_answer_for_planned_tool("compare_token_length_ttest", obs), "steps": steps}
    return None


def _extract_two_groups(df: pd.DataFrame, column: str, query: str) -> list[str] | None:
    """Extract two category or intent values mentioned in a query."""

    found = []
    for value in unique_values(df, column):
        value_forms = {value.casefold(), value.replace("_", " ").casefold()}
        if any(form in query.casefold() for form in value_forms):
            found.append(value)
    return found[:2] if len(found) >= 2 else None
