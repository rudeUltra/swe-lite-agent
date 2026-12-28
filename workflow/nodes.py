"""LiveDeps: what the workflow's nodes really do (Docker, LLM, grader, results files, memory).

Everything is recorded exactly like a benchmark run in results/<run_id>/: one results.jsonl
row per attempt (`attempt` field, trajectories <trial>.attemptN.jsonl), grades.jsonl rows for
test runs and human reviews. The latest attempt's row wins when a run is read back.
"""

import asyncio
import functools
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from agent.config import ExperimentConfig
from agent.llm import LLMClient
from grading.batch_grade import broken_code_errors
from grading.custom_grade import GradeResult, grade
from rag.summarize import explain_fix
from runner.batch import Job, run_job
from runner.results import (
    ENV_ERROR,
    GRADES_FILE,
    RESULTS_FILE,
    GradeRow,
    append_jsonl,
    load_grades,
    load_rows,
)
from runner.solve import make_llm, solve_task
from tasks.fresh_intake import prepare_fresh_task
from tasks.models import Task
from tools.run_tests import summarize_pytest
from workflow.graph import ProbeInfo, SolveOutcome, VerifyOutcome

if TYPE_CHECKING:  # rag imports psycopg: loaded only when memory is used
    from rag.memory import MemoryProvider

TRIAL = 0  # a user task is solved once; retries are attempts, not trials
_PYTEST_HEADER = re.compile(r"^\$ pytest \(exit (-?\d+)\)$", re.M)


class WorkflowInfraError(RuntimeError):
    """Infrastructure kept failing (sandbox, LLM API). The graph stops WITHOUT checkpointing
    past the node, so `solve.py --resume <id>` retries it later."""


def failure_details(result: GradeResult, max_chars: int = 3_000) -> str:
    """What the next attempt needs to know about a failed test run."""
    if not result.patch_applied:
        return "The changes could not be applied cleanly to the original code."
    match = _PYTEST_HEADER.search(result.log)
    if match is None:
        return "The tests did not run."
    output = result.log[match.end() :].lstrip("\n")
    return summarize_pytest(output, int(match.group(1)), max_chars)


class LiveDeps:
    def __init__(
        self,
        config: ExperimentConfig,
        run_dir: Path,
        run_id: str,
        *,
        remember_fixes: bool = True,
        llm: LLMClient | None = None,
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.run_id = run_id
        self.remember_fixes = remember_fixes
        # one client: one rate limiter for every LLM call (the UI shares it across tasks)
        self.llm = llm or make_llm(config)
        self._started = datetime.now(UTC)  # memory cutoff: what existed before this run
        self._memory: MemoryProvider | None = None

    def _memory_provider(self) -> "MemoryProvider | None":
        if self.config.retrieval == "none":
            return None
        if self._memory is None:
            from rag.memory import open_memory

            self._memory = open_memory(self.config, created_before=self._started)
        return self._memory

    # --- nodes -------------------------------------------------------------------------

    def prepare(self, task_dir: Path) -> ProbeInfo:
        probe = prepare_fresh_task(task_dir)
        notes = [f"{name} could not be collected before the fix" for name in probe.uncollected]
        if probe.failing_visible:
            notes.append(
                f"{len(probe.failing_visible)} visible test(s) already fail; not used for grading"
            )
        if not probe.verifiable:
            notes.append("no hidden test fails before the fix: a human will review the result")
        return ProbeInfo(
            verifiable=probe.verifiable,
            fail_to_pass=len(probe.fail_to_pass),
            pass_to_pass=len(probe.pass_to_pass),
            notes=notes,
        )

    async def solve(
        self, task: Task, attempt: int, feedback: str | None, start_patch: str, earlier_cost: float
    ) -> SolveOutcome:
        solve_fn = functools.partial(
            solve_task, memory=self._memory_provider(), feedback=feedback, start_patch=start_patch
        )
        row = await run_job(
            Job(task, TRIAL, attempt), self.config, self.run_dir, self.run_id, self.llm,
            solve_fn, max_attempts=3, backoff_s=15,
        )  # fmt: skip
        if row.failure_category == ENV_ERROR:
            raise WorkflowInfraError(row.error or "infrastructure failure")
        row = row.model_copy(update={"earlier_attempts_cost_usd": earlier_cost})
        append_jsonl(self.run_dir / RESULTS_FILE, row)
        return SolveOutcome(
            patch=Path(row.patch_path).read_text(),
            cost_usd=row.cost_usd,
            steps=row.steps,
            exit_reason=row.exit_reason,
        )

    async def verify(self, task: Task, attempt: int, patch: str) -> VerifyOutcome:
        if not patch.strip():
            append_jsonl(
                self.run_dir / GRADES_FILE,
                GradeRow(instance_id=task.instance_id, trial=TRIAL, attempt=attempt,
                         resolved=False, patch_applied=False, empty_patch=True),
            )  # fmt: skip
            return VerifyOutcome(passed=False, details="The previous attempt made no changes.")
        result = await asyncio.to_thread(grade, task, patch)
        append_jsonl(
            self.run_dir / GRADES_FILE,
            GradeRow(
                instance_id=task.instance_id,
                trial=TRIAL,
                attempt=attempt,
                resolved=result.resolved,
                patch_applied=result.patch_applied,
                fail_to_pass=result.fail_to_pass,
                pass_to_pass=result.pass_to_pass,
                errors=broken_code_errors(result.log),
            ),
        )
        details = "" if result.resolved else failure_details(result)
        return VerifyOutcome(passed=result.resolved, details=details)

    async def explain(self, task: Task, patch: str, tests_passed: bool) -> tuple[str, float]:
        note = await explain_fix(self.llm, task.problem_statement, patch, tests_passed=tests_passed)
        return note.text, note.cost_usd

    def record_review(
        self, task: Task, attempt: int, approved: bool, comments: str, tests_passed: bool | None
    ) -> None:
        previous = load_grades(self.run_dir).get((task.instance_id, TRIAL))
        base = (
            previous
            if previous is not None and previous.attempt == attempt
            else GradeRow(instance_id=task.instance_id, trial=TRIAL, attempt=attempt,
                          resolved=None, patch_applied=True)
        )  # fmt: skip
        append_jsonl(
            self.run_dir / GRADES_FILE,
            base.model_copy(
                update={
                    "resolved": tests_passed if tests_passed else None,  # never a fake test pass
                    "review": "approved" if approved else "rejected",
                    "review_comments": comments,
                }
            ),
        )

    async def remember(
        self, task: Task, attempt: int, patch: str, tests_passed: bool | None, review: str | None
    ) -> tuple[str, float]:
        if self.config.memory is None or not self.remember_fixes:
            return "", 0.0
        from rag.memory import make_embedder, remember
        from rag.store import MemoryStore, MemoryUnavailable

        try:
            store = MemoryStore.from_config(self.config.memory).connect()
        except MemoryUnavailable as e:  # losing a memory must not lose the result
            print(f"warning: not remembered: {e}", file=sys.stderr)
            return "", 0.0
        row = next((r for r in load_rows(self.run_dir) if r.instance_id == task.instance_id), None)
        try:
            memory, cost = await remember(
                store,
                make_embedder(self.config.memory, self.config.api_key_env),
                self.llm,
                task=task,
                run_id=self.run_id,
                trial=TRIAL,
                attempt=attempt,
                patch=patch,
                resolved=True if tests_passed else None,
                review=review,
                steps=row.steps if row else 0,
                cost_usd=(row.cost_usd + row.earlier_attempts_cost_usd) if row else 0.0,
                trajectory_path=row.trajectory_path if row else "",
            )
        finally:
            store.close()
        return memory.summary, cost
