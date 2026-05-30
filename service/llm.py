"""Nebius LLM configuration and helper calls."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from service.router import Route, route_query

VALID_ROUTES: set[str] = {
    "structured",
    "unstructured",
    "out_of_scope",
    "query_recommendation",
    "profile_query",
    "confirmation_or_refinement",
}


class LLMRouteDecision(BaseModel):
    """Structured routing decision returned by the LLM."""

    route: Route = Field(description="One of the supported route labels.")
    reason: str = Field(description="Brief reason for the routing decision.")


class LLMToolPlan(BaseModel):
    """Single tool call plan returned by the LLM."""

    tool_name: str = Field(
        description=(
            "One of: list_categories, list_intents, count_rows, category_distribution, "
            "intent_distribution, show_examples, semantic_search_examples, summarize_category, "
            "summarize_intent, summarize_responses, category_intent_percentage, "
            "plot_intent_distribution, plot_avg_token_length_by_category, compare_token_length_ttest"
        )
    )
    args: dict[str, Any] = Field(default_factory=dict, description="JSON object of tool arguments.")
    reason: str = Field(description="Brief reason for choosing this tool.")


@dataclass(frozen=True)
class NebiusConfig:
    """Environment-backed Nebius model configuration."""

    api_key: str | None
    base_url: str
    model: str
    temperature: float
    require_llm: bool
    timeout_seconds: float


def load_nebius_config() -> NebiusConfig:
    """Load Nebius settings from .env and process environment."""

    load_dotenv()
    return NebiusConfig(
        api_key=os.getenv("NEBIUS_API_KEY"),
        base_url=os.getenv("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1/"),
        model=os.getenv("NEBIUS_MODEL", "meta-llama/Meta-Llama-3.1-70B-Instruct"),
        temperature=float(os.getenv("NEBIUS_TEMPERATURE", "0")),
        require_llm=os.getenv("NEBIUS_REQUIRE_LLM", "true").casefold() in {"1", "true", "yes", "on"},
        timeout_seconds=float(os.getenv("NEBIUS_TIMEOUT_SECONDS", "30")),
    )


class NebiusLLM:
    """Small wrapper around Nebius' OpenAI-compatible chat API."""

    def __init__(self, config: NebiusConfig | None = None) -> None:
        self.config = config or load_nebius_config()
        if not self.config.api_key:
            if self.config.require_llm:
                raise RuntimeError(
                    "NEBIUS_API_KEY is missing. Create a .env file from .env.example or set "
                    "NEBIUS_REQUIRE_LLM=false to run with deterministic fallback only."
                )
        self.chat: Any | None = None

    @property
    def enabled(self) -> bool:
        """Return whether a live LLM client is configured."""

        return self.config.api_key is not None

    def classify_route(self, query: str, pending_recommendation: str | None = None) -> tuple[Route, dict[str, Any]]:
        """Classify a query with Nebius, falling back to deterministic routing if disabled."""

        fallback = route_query(query, pending_recommendation)
        if not self.enabled:
            _log(f"router fallback without LLM route={fallback}")
            return fallback, {"llm_enabled": False, "fallback_route": fallback}

        prompt = (
            "You are the router for a Bitext customer-service dataset analyst agent.\n"
            "Classify the user's message into exactly one route:\n"
            "- structured: counts, categories, intents, distributions, totals\n"
            "- unstructured: examples, summaries, semantic searches over dataset text\n"
            "- out_of_scope: general-world questions not about the dataset, or personal subject\n"
            "- query_recommendation: user asks what to query next\n"
            "- profile_query: user asks what you remember about them\n"
            "- confirmation_or_refinement: user confirms/refines a pending suggested query\n\n"
            f"Pending recommendation: {pending_recommendation or 'none'}\n"
            f"User message: {query}\n\n"
            "Return JSON only with keys route and reason."
        )
        try:
            start = time.perf_counter()
            _log(f"Nebius router call start model={self.config.model}")
            response = self._chat().invoke(prompt)
            elapsed_ms = (time.perf_counter() - start) * 1000
            _log(f"Nebius router call done elapsed_ms={elapsed_ms:.0f}")
            content = str(response.content).strip()
            parsed = _parse_json_object(content)
            decision = LLMRouteDecision.model_validate(parsed)
        except Exception as exc:
            _log(f"Nebius router call failed error={exc}")
            if self.config.require_llm:
                raise RuntimeError(f"Nebius routing call failed: {exc}") from exc
            return fallback, {
                "llm_enabled": True,
                "model": self.config.model,
                "error": str(exc),
                "fallback_route": fallback,
            }
        route = decision.route
        if route not in VALID_ROUTES:
            route = fallback
        if route == "confirmation_or_refinement" and not pending_recommendation:
            route = fallback
        return route, {
            "llm_enabled": True,
            "model": self.config.model,
            "raw": content,
            "reason": decision.reason,
            "fallback_route": fallback,
        }

    def summarize_payload(self, user_query: str, payload: dict[str, Any]) -> str | None:
        """Ask Nebius to write a concise grounded summary from a tool payload."""

        if not self.enabled:
            return None
        prompt = (
            "You are a data analyst assistant. Answer only from the provided Bitext dataset tool payload. "
            "Do not invent counts, labels, or examples. Be concise and useful.\n\n"
            f"User question: {user_query}\n"
            f"Tool payload JSON: {json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            start = time.perf_counter()
            _log(f"Nebius summary call start model={self.config.model}")
            response = self._chat().invoke(prompt)
            elapsed_ms = (time.perf_counter() - start) * 1000
            _log(f"Nebius summary call done elapsed_ms={elapsed_ms:.0f}")
            return str(response.content).strip()
        except Exception as exc:
            _log(f"Nebius summary call failed error={exc}")
            if self.config.require_llm:
                raise
            return None

    def plan_tool_call(
        self,
        query: str,
        dataset_metadata: dict[str, Any],
        state_snapshot: dict[str, Any] | None = None,
    ) -> tuple[LLMToolPlan | None, dict[str, Any]]:
        """Ask Nebius to choose the next dataset tool and JSON arguments."""

        if not self.enabled:
            return None, {"llm_enabled": False}

        prompt = (
            "You are a ReAct-style data analyst agent for the Bitext customer-service dataset. "
            "Choose exactly one tool to answer the user's dataset question. Return JSON only.\n\n"
            "Available tools and argument schemas:\n"
            "- list_categories: {}\n"
            "- list_intents: {\"category\": string|null}\n"
            "- count_rows: {\"category\": string|null, \"intent\": string|null, \"text_query\": string|null}\n"
            "- category_distribution: {\"category\": string|null, \"intent\": string|null, \"limit\": integer|null}\n"
            "- intent_distribution: {\"category\": string|null, \"intent\": string|null, \"limit\": integer|null}\n"
            "- category_intent_percentage: {\"category\": string, \"intent\": string}\n"
            "- plot_intent_distribution: {\"category\": string|null, \"intent\": string|null, \"limit\": integer}\n"
            "- plot_avg_token_length_by_category: {\"text_column\": \"instruction\"|\"response\", \"group_by\": \"category\"|\"intent\", \"category\": string|null, \"intent\": string|null, \"limit\": integer}\n"
            "- compare_token_length_ttest: {\"text_column\": \"instruction\"|\"response\", \"group_column\": \"category\"|\"intent\", \"group_a\": string, \"group_b\": string}\n"
            "- show_examples: {\"category\": string|null, \"intent\": string|null, \"text_query\": string|null, \"limit\": integer, \"offset\": integer}\n"
            "- semantic_search_examples: {\"query\": string, \"limit\": integer}\n"
            "- summarize_category: {\"category\": string|null, \"intent\": string|null, \"limit\": integer}\n"
            "- summarize_intent: {\"category\": string|null, \"intent\": string|null, \"limit\": integer}\n"
            "- summarize_responses: {\"category\": string|null, \"intent\": string|null, \"limit\": integer}\n\n"
            "Use category/intent values from metadata when possible. For semantic phrases like "
            "'money back', prefer refund-related filters or semantic_search_examples. For follow-ups, "
            "use the state snapshot.\n\n"
            f"Dataset metadata JSON: {json.dumps(dataset_metadata, ensure_ascii=False)}\n"
            f"State snapshot JSON: {json.dumps(state_snapshot or {}, ensure_ascii=False, default=str)}\n"
            f"User question: {query}\n\n"
            "Return JSON with keys tool_name, args, reason."
        )
        try:
            start = time.perf_counter()
            _log(f"Nebius tool-planning call start model={self.config.model}")
            response = self._chat().invoke(prompt)
            elapsed_ms = (time.perf_counter() - start) * 1000
            _log(f"Nebius tool-planning call done elapsed_ms={elapsed_ms:.0f}")
            content = str(response.content).strip()
            plan = LLMToolPlan.model_validate(_parse_json_object(content))
            return plan, {"llm_enabled": True, "model": self.config.model, "raw": content, "reason": plan.reason}
        except Exception as exc:
            _log(f"Nebius tool-planning call failed error={exc}")
            if self.config.require_llm:
                raise RuntimeError(f"Nebius tool planning call failed: {exc}") from exc
            return None, {"llm_enabled": True, "model": self.config.model, "error": str(exc)}

    def recommend_query(self, profile: dict[str, Any], state_snapshot: dict[str, Any]) -> str | None:
        """Ask Nebius for a next query suggestion without executing it."""

        if not self.enabled:
            return None
        prompt = (
            "Suggest exactly one next query for a Bitext customer-service dataset analyst. "
            "Use the profile and state, but do not answer the query. Return only the query text.\n\n"
            f"Profile JSON: {json.dumps(profile, ensure_ascii=False)}\n"
            f"State JSON: {json.dumps(state_snapshot, ensure_ascii=False, default=str)}"
        )
        try:
            start = time.perf_counter()
            _log(f"Nebius recommendation call start model={self.config.model}")
            response = self._chat().invoke(prompt)
            elapsed_ms = (time.perf_counter() - start) * 1000
            _log(f"Nebius recommendation call done elapsed_ms={elapsed_ms:.0f}")
            return str(response.content).strip().strip('"')
        except Exception as exc:
            _log(f"Nebius recommendation call failed error={exc}")
            if self.config.require_llm:
                raise
            return None

    def _chat(self) -> Any:
        """Lazily create the LangChain chat client on first actual LLM use."""

        if self.chat is None:
            _log(f"Initializing ChatOpenAI client base_url={self.config.base_url} timeout={self.config.timeout_seconds}")
            from langchain_openai import ChatOpenAI

            self.chat = ChatOpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                model=self.config.model,
                temperature=self.config.temperature,
                timeout=self.config.timeout_seconds,
            )
        return self.chat


def _parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response that should contain JSON only."""

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start : end + 1])
        raise


def _log(message: str) -> None:
    """Print a flush-safe LLM diagnostic line for CLI and Streamlit terminals."""

    print(f"[llm] {message}", flush=True)
