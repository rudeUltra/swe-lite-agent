"""Task: one issue to solve, plus the grading data that must never reach the agent."""

from typing import Literal

from pydantic import BaseModel, Field

TaskSource = Literal["swebench_mini", "swebench_lite", "swebench_verified", "fresh", "dummy"]


class Task(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str  # the issue text — the only task text the agent sees
    image: str  # docker image; repo checked out at base_commit in /testbed
    source: TaskSource

    # --- grading/analysis only: never put any of these in a prompt -----------
    gold_patch: str = ""  # the reference fix; used only to analyse failures after a run
    fail_to_pass: list[str]  # pytest node ids the fix must make pass
    pass_to_pass: list[str]  # pytest node ids that must keep passing
    # repo-relative path -> content, copied into the container at grading time
    # (custom-graded tasks only; SWE-bench uses the official harness instead)
    hidden_test_files: dict[str, str] = Field(default_factory=dict)
