"""Ctx: what every tool call receives (sandbox + shared budget + where in the agent tree)."""

from dataclasses import dataclass

from agent.budget import Budget
from env.base import Environment


@dataclass
class Ctx:
    budget: Budget  # shared across the whole agent tree
    env: Environment
    depth: int = 0  # delegation depth (sub-agents, later)
    trace_path: str = "main"

    def child(self, name: str) -> "Ctx":
        return Ctx(self.budget, self.env, self.depth + 1, f"{self.trace_path}/{name}")
