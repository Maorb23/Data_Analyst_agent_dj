"""Small in-process agent registry for Django requests."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from threading import Lock

from service.agent import BitextAnalystAgent

_agents: dict[str, BitextAnalystAgent] = {}
_lock = Lock()


def get_agent(data_path: str) -> BitextAnalystAgent:
    """Return a cached agent for a dataset path."""

    resolved = str(Path(data_path).expanduser())
    with _lock:
        agent = _agents.get(resolved)
        if agent is None:
            print(f"[django] creating agent data_path={resolved}", flush=True)
            agent = BitextAnalystAgent(resolved)
            _agents[resolved] = agent
            print(f"[django] agent ready rows={agent.info.row_count}", flush=True)
        return agent


def agent_health(data_path: str) -> dict:
    """Return lightweight health metadata for a dataset-backed agent."""

    agent = get_agent(data_path)
    return {
        "ok": True,
        "dataset": asdict(agent.info),
        "llm_enabled": agent.llm.enabled,
        "llm_model": agent.llm.config.model,
    }
