"""Money budget shared by every agent working on one task-trial."""

from dataclasses import dataclass


class BudgetExceeded(Exception):
    """Raised when spending goes over the budget. Stops the run (exit_reason="budget")."""


@dataclass
class Budget:
    max_cost_usd: float
    spent: float = 0.0

    def charge(self, cost: float) -> None:
        """Record a cost. Called after each LLM call, so a run can overshoot by one call."""
        self.spent += cost
        if self.spent > self.max_cost_usd:
            raise BudgetExceeded(f"spent ${self.spent:.4f} of ${self.max_cost_usd:.2f} budget")

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_cost_usd - self.spent)
