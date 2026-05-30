"""Interactive CLI for the Bitext data analyst agent."""

from __future__ import annotations

import argparse
import sys

from service.agent import BitextAnalystAgent


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Bitext Customer Service data analyst agent")
    parser.add_argument("--data-path", required=True, help="Path to Bitext CSV/JSON/Parquet dataset")
    parser.add_argument("--session", default="default_session", help="Persistent LangGraph session id")
    parser.add_argument("--user-id", default="local_user", help="Persistent user profile id")
    return parser.parse_args()


def print_steps(route: str, steps: list[dict]) -> None:
    """Print graph nodes, tool calls, and observations."""

    printed_router = False
    for step in steps:
        if step.get("node") == "router":
            print(f"[router] {step.get('route', route)}")
            llm_trace = step.get("llm") or {}
            if llm_trace.get("llm_enabled"):
                print(f"[llm:router] model: {llm_trace.get('model')}")
                if llm_trace.get("error"):
                    print(f"[llm:router] error: {llm_trace.get('error')}")
                    print(f"[llm:router] fallback_route: {llm_trace.get('fallback_route')}")
                else:
                    print(f"[llm:router] reason: {llm_trace.get('reason')}")
            else:
                print("[llm:router] disabled; deterministic fallback used")
            printed_router = True
        elif "node" in step:
            print(f"[{step['node']}]")
        if "tool" in step:
            print(f"[tool:{step['tool']}] args: {step.get('args', {})}")
            print(f"[tool:{step['tool']}] observation: {step.get('observation', '')}")
    if not printed_router:
        print(f"[router] {route}")


def main() -> int:
    """Run the interactive conversation loop."""

    args = parse_args()
    try:
        agent = BitextAnalystAgent(args.data_path)
    except Exception as exc:
        print(f"Failed to start agent: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {agent.info.row_count} rows from {agent.info.path}")
    print("Ask a dataset question. Type 'exit' or 'quit' to stop.")
    try:
        while True:
            try:
                query = input("\nYou: ").strip()
            except EOFError:
                break
            if query.casefold() in {"exit", "quit"}:
                break
            if not query:
                continue
            result = agent.ask(query, session=args.session, user_id=args.user_id)
            print_steps(result.route, result.steps)
            print(f"[final] {result.answer}")
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
