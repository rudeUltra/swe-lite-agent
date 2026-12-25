"""Batch runner: every task x trial, in parallel, resumable, with infra retries.

The one rule that protects the numbers: infrastructure failures (Docker, LLM API down)
are retried; agent failures (wrong fix, max_steps, budget) are recorded and NEVER retried.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from agent.config import ExperimentConfig
from agent.llm import LLMClient
from agent.loop import AgentResult
from runner.results import (
    ENV_ERROR,
    RESULTS_FILE,
    JobKey,
    ResultRow,
    append_jsonl,
    completed_jobs,
    job_paths,
)
from runner.solve import solve_task
from tasks.models import Task

SolveFn = Callable[..., Awaitable[AgentResult]]  # signature of runner.solve.solve_task
OnRow = Callable[[ResultRow, int, int], None]  # (row, finished so far, total jobs)


@dataclass(frozen=True)
class Job:
    task: Task
    trial: int
    attempt: int = 0  # > 0 only in the real-use workflow (retries with feedback)

    @property
    def key(self) -> JobKey:
        return (self.task.instance_id, self.trial)


def plan_jobs(tasks: list[Task], trials: int, done: set[JobKey]) -> list[Job]:
    """Trial-major order: all tasks for trial 0, then trial 1, ... so a run stopped early
    still has complete trials."""
    return [
        job
        for trial in range(trials)
        for task in tasks
        if (job := Job(task, trial)).key not in done
    ]


async def run_batch(
    config: ExperimentConfig,
    tasks: list[Task],
    run_dir: Path,
    run_id: str,
    *,
    llm: LLMClient,
    solve: SolveFn = solve_task,
    max_infra_attempts: int = 3,
    infra_backoff_s: float = 15.0,
    retry_env_errors: bool = True,
    on_row: OnRow | None = None,
) -> list[ResultRow]:
    """Run every not-yet-finished (task, trial). `llm` is shared by all jobs so one rate
    limiter sees every request."""
    done = completed_jobs(run_dir, include_env_errors=not retry_env_errors)
    jobs = plan_jobs(tasks, config.trials, done)
    semaphore = asyncio.Semaphore(config.concurrency)
    rows: list[ResultRow] = []

    async def worker(job: Job) -> None:
        async with semaphore:
            row = await run_job(
                job, config, run_dir, run_id, llm, solve, max_infra_attempts, infra_backoff_s
            )
        # Single event-loop thread and no await between these lines: no lock needed.
        append_jsonl(run_dir / RESULTS_FILE, row)
        rows.append(row)
        if on_row:
            on_row(row, len(rows), len(jobs))

    await asyncio.gather(*(worker(job) for job in jobs))
    return rows


async def run_job(  # one job with infra retries; used by run_batch and the workflow
    job: Job,
    config: ExperimentConfig,
    run_dir: Path,
    run_id: str,
    llm: LLMClient,
    solve: SolveFn,
    max_attempts: int,
    backoff_s: float,
) -> ResultRow:
    trajectory, patch_path = job_paths(run_dir, job.task.instance_id, job.trial, job.attempt)
    discarded_cost = 0.0
    last_error = "unknown"
    last: AgentResult | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = await solve(job.task, config, trajectory, llm=llm)
        except Exception as e:  # sandbox failed to start, or a bug in our code: not the agent
            last_error = f"{type(e).__name__}: {e}"
        else:
            if not result.infra_error:  # the agent's own outcome, good or bad: record it
                patch_path.write_text(result.patch)
                return _row(job, config, run_id, result, trajectory, patch_path).model_copy(
                    update={"infra_attempts": attempt, "discarded_cost_usd": discarded_cost}
                )
            last, last_error = result, result.error or "infrastructure error"
            discarded_cost += result.cost_usd

        _set_aside(trajectory, attempt)  # keep failed attempts' logs for debugging
        if attempt < max_attempts:
            await asyncio.sleep(backoff_s * attempt)

    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text("")
    return ResultRow(
        run_id=run_id,
        config=config.name,
        instance_id=job.task.instance_id,
        trial=job.trial,
        attempt=job.attempt,
        model=config.model,
        cost_usd=0.0,
        steps=last.steps if last else 0,
        input_tokens=last.input_tokens if last else 0,
        output_tokens=last.output_tokens if last else 0,
        wall_time_s=last.wall_time_s if last else 0.0,
        exit_reason="error",
        error=f"infrastructure failure after {max_attempts} attempts: {last_error}",
        failure_category=ENV_ERROR,
        infra_attempts=max_attempts,
        discarded_cost_usd=discarded_cost,
        trajectory_path=str(trajectory),
        patch_path=str(patch_path),
    )


def _row(
    job: Job,
    config: ExperimentConfig,
    run_id: str,
    result: AgentResult,
    trajectory: Path,
    patch_path: Path,
) -> ResultRow:
    return ResultRow(
        run_id=run_id,
        config=config.name,
        instance_id=job.task.instance_id,
        trial=job.trial,
        attempt=job.attempt,
        model=config.model,
        cost_usd=result.cost_usd,
        steps=result.steps,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        wall_time_s=result.wall_time_s,
        exit_reason=result.exit_reason,
        error=result.error,
        trajectory_path=str(trajectory),
        patch_path=str(patch_path),
    )


def _set_aside(trajectory: Path, attempt: int) -> None:
    if trajectory.is_file():
        trajectory.rename(trajectory.with_name(f"{trajectory.stem}.infra{attempt}.jsonl"))
