"""LangGraph SQLite checkpoint helpers."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any


class CheckpointerHandle:
    """Owns a LangGraph SQLite checkpointer context for the app lifetime."""

    def __init__(self, state_dir: str | Path = ".state") -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "langgraph.sqlite"
        self._stack = ExitStack()
        self.checkpointer: Any | None = None

    def open(self) -> Any:
        """Open and return a SqliteSaver checkpointer."""

        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except ImportError as exc:
            raise RuntimeError(
                "SQLite checkpointing requires compatible LangGraph checkpoint packages. "
                "Run: python -m pip install -U -r requirements.txt and restart the notebook kernel. "
                "If installing manually, quote version specs: python -m pip install -U "
                '"langgraph>=1.2.0,<1.3.0" "langgraph-checkpoint>=4.1.0,<5.0.0" '
                '"langgraph-checkpoint-sqlite>=3.1.0,<4.0.0".'
            ) from exc

        manager = SqliteSaver.from_conn_string(str(self.db_path))
        self.checkpointer = self._stack.enter_context(manager)
        return self.checkpointer

    def close(self) -> None:
        """Close the checkpointer context."""

        self._stack.close()
