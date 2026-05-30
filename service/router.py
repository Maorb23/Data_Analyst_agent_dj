"""Deterministic router for classifying user queries."""

from __future__ import annotations

from typing import Literal

Route = Literal[
    "structured",
    "unstructured",
    "out_of_scope",
    "query_recommendation",
    "profile_query",
    "confirmation_or_refinement",
]


def route_query(query: str, pending_recommendation: str | None = None) -> Route:
    """Classify a query into the route labels required by the app."""

    q = query.strip().casefold()
    if not q:
        return "out_of_scope"

    yes_words = {"yes", "y", "sure", "run it", "do it", "please do", "go ahead", "confirm"}
    no_words = {"no", "n", "not now", "cancel", "skip"}
    if pending_recommendation and (q in yes_words or q in no_words or "instead" in q or "change" in q):
        return "confirmation_or_refinement"

    if any(phrase in q for phrase in ["what should i query next", "what should i ask", "suggest a query", "recommend a query"]):
        return "query_recommendation"

    if any(phrase in q for phrase in ["what do you remember about me", "remember about me", "my profile"]):
        return "profile_query"

    dataset_terms = {
        "dataset",
        "category",
        "categories",
        "intent",
        "intents",
        "response",
        "responses",
        "instruction",
        "examples",
        "show me",
        "count",
        "how many",
        "distribution",
        "summarize",
        "summary",
        "refund",
        "shipping",
        "complaint",
        "account",
        "money back",
        "more",
        "last two",
        "what about",
    }
    general_world = {
        "president",
        "prime minister",
        "weather",
        "capital of",
        "stock price",
        "sports",
        "news",
        "recipe",
    }
    if any(term in q for term in general_world) and not any(term in q for term in dataset_terms):
        return "out_of_scope"

    structured_terms = [
        "how many",
        "count",
        "distribution",
        "categories",
        "intents",
        "exist",
        "total",
        "what about",
        "last two",
    ]
    if any(term in q for term in structured_terms):
        return "structured"
    if any(term in q for term in dataset_terms):
        return "unstructured"
    return "out_of_scope"
