"""Ctx: what every tool call receives (sandbox + shared budget + where in the agent tree)."""

from dataclasses import dataclass
from typing import Protocol

from agent.budget import Budget
from env.base import Environment


class MemorySearch(Protocol):
    """Read access to the memory of past solved bugs (implemented by rag.memory.MemoryView,
    already restricted to what the current task may see). A Protocol keeps agent/ free of
    any database dependency."""

    def search_cards(self, query: str, k: int) -> str: ...


@dataclass
class Ctx:
    budget: Budget  # shared across the whole agent tree
    env: Environment
    depth: int = 0  # delegation depth (sub-agents, later)
    trace_path: str = "main"
    memory: MemorySearch | None = None  # retrieval: tool (Milestone 7)

    def child(self, name: str) -> "Ctx":
        return Ctx(self.budget, self.env, self.depth + 1, f"{self.trace_path}/{name}", self.memory)
