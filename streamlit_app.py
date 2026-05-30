"""Streamlit chat UI for the Bitext data analyst agent."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from service.agent import BitextAnalystAgent


@st.cache_resource(show_spinner=False)
def get_agent(data_path: str) -> BitextAnalystAgent:
    """Create and cache the backend for one dataset path."""

    return BitextAnalystAgent(data_path)


def render_steps(steps: list[dict]) -> None:
    """Render reasoning steps and tool observations."""

    for index, step in enumerate(steps, start=1):
        label = step.get("tool") or step.get("node") or f"step {index}"
        with st.expander(f"{index}. {label}", expanded=False):
            st.json(step)


def log_steps(steps: list[dict[str, Any]]) -> None:
    """Print graph nodes and tool calls to the Streamlit terminal log."""

    for index, step in enumerate(steps, start=1):
        if step.get("node"):
            print(f"[streamlit:step:{index}] node={step['node']}", flush=True)
            if step.get("route"):
                print(f"[streamlit:step:{index}] route={step['route']}", flush=True)
            if step.get("plan"):
                print(f"[streamlit:step:{index}] plan={step['plan']}", flush=True)
            if step.get("llm"):
                llm = step["llm"]
                print(
                    f"[streamlit:step:{index}] llm model={llm.get('model')} "
                    f"reason={llm.get('reason')} error={llm.get('error')}",
                    flush=True,
                )
        if step.get("tool"):
            print(
                f"[streamlit:step:{index}] tool={step['tool']} "
                f"args={step.get('args')} observation={step.get('observation')}",
                flush=True,
            )


def main() -> None:
    """Run the Streamlit app."""

    st.set_page_config(page_title="Bitext Data Analyst Agent", page_icon="DA", layout="wide")
    st.title("Bitext Data Analyst Agent")

    with st.sidebar:
        data_path = st.text_input("Dataset path", value="data/bitext.csv")
        session = st.text_input("Session ID", value="streamlit_session")
        user_id = st.text_input("User ID", value="local_user")
        st.caption("Conversation checkpoints are stored in .state/ and profiles in .state/profiles/.")

    if "chat" not in st.session_state:
        st.session_state.chat = []

    try:
        print(f"[streamlit] loading agent data_path={data_path}", flush=True)
        agent = get_agent(data_path)
        print(f"[streamlit] agent ready rows={agent.info.row_count}", flush=True)
        st.sidebar.success(f"Loaded {agent.info.row_count} rows")
    except Exception as exc:
        st.error(f"Could not load agent: {exc}")
        return

    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("steps"):
                render_steps(message["steps"])

    prompt = st.chat_input("Ask about categories, intents, counts, examples, or summaries")
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing dataset..."):
                start = time.perf_counter()
                try:
                    print(f"[streamlit] prompt submitted session={session} user_id={user_id}", flush=True)
                    result = agent.ask(prompt, session=session, user_id=user_id)
                    log_steps(result.steps)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    print(f"[streamlit] prompt completed elapsed_ms={elapsed_ms:.0f}", flush=True)
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    print(f"[streamlit] prompt failed elapsed_ms={elapsed_ms:.0f} error={exc}", flush=True)
                    st.error(f"Agent failed: {exc}")
                    return
            st.markdown(result.answer)
            render_steps(result.steps)
        st.session_state.chat.append({"role": "assistant", "content": result.answer, "steps": result.steps})


if __name__ == "__main__":
    main()
