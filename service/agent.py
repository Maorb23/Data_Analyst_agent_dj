"""High-level backend facade used by CLI, Streamlit, and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from service.graph import build_graph
from service.llm import NebiusLLM
from service.memory import CheckpointerHandle
from service.profile import ProfileStore
from utils.data_utils import dataset_info, load_dataset


@dataclass
class AgentResult:
    """One completed user turn."""

    route: str
    answer: str
    steps: list[dict[str, Any]] = field(default_factory=list)


class BitextAnalystAgent:
    """Runnable Bitext analyst agent with persistent sessions and profiles."""

    def __init__(self, data_path: str | Path, state_dir: str | Path = ".state") -> None:
        self.data_path = str(data_path)
        self.df = load_dataset(data_path)
        self.info = dataset_info(self.df, data_path)
        self.profile_store = ProfileStore(state_dir)
        self.llm = NebiusLLM()
        self.checkpointer_handle = CheckpointerHandle(state_dir)
        self.checkpointer = self.checkpointer_handle.open()
        self.graph = build_graph(self.df, self.profile_store, self.llm).compile(checkpointer=self.checkpointer)

    def ask(self, query: str, session: str, user_id: str) -> AgentResult:
        """Run one user turn and return answer plus reasoning/tool steps."""

        start = time.perf_counter()
        print(f"[agent] ask start session={session} user_id={user_id} query={query!r}", flush=True)
        config = {
            "configurable": {
                "thread_id": session,
                "user_id": user_id,
                "data_path": self.data_path,
            },
            "recursion_limit": 15,
        }
        initial_state = {"messages": [{"role": "user", "content": query}], "user_id": user_id}
        try:
            output = self.graph.invoke(initial_state, config=config)
            elapsed_ms = (time.perf_counter() - start) * 1000
            print(f"[agent] ask done elapsed_ms={elapsed_ms:.0f} route={output.get('route', 'unknown')}", flush=True)
            return AgentResult(
                route=str(output.get("route", "unknown")),
                answer=str(output.get("answer", "")),
                steps=list(output.get("steps", [])),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            print(f"[agent] ask failed elapsed_ms={elapsed_ms:.0f} error={exc}", flush=True)
            raise

    def close(self) -> None:
        """Release the SQLite checkpointer."""

        self.checkpointer_handle.close()
