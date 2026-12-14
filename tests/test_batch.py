"""Batch runner with a fake solve function: no Docker, no API."""

import asyncio
from pathlib import Path

import pytest

from agent.config import ExperimentConfig
from agent.loop import AgentResult
from env.base import EnvError
from runner.batch import Job, plan_jobs, run_batch
from runner.results import (
    ENV_ERROR,
    RESULTS_FILE,
    ResultRow,
    RunConfigMismatch,
    ensure_run_config,
    load_rows,
    read_jsonl,
)
from tasks.models import Task
from tests.fakes import FakeLLM


def make_task(name: str) -> Task:
    return Task(
        instance_id=f"dummy__{name}",
        repo="fake/repo",
        base_commit="abc",
        problem_statement="broken",
        image="fake:latest",
        source="dummy",
        fail_to_pass=[],
        pass_to_pass=[],
    )


TASKS = [make_task("a"), make_task("b")]


def config(trials: int = 2, concurrency: int = 2) -> ExperimentConfig:
    return ExperimentConfig(name="test", model="fake/m", trials=trials, concurrency=concurrency)


def agent_result(task: Task, path: Path, **kw: object) -> AgentResult:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"type": "run_end"}\n')  # pretend a trajectory was written
    fields: dict[str, object] = {
        "instance_id": task.instance_id,
        "patch": "diff --git a/x b/x\n",
        "exit_reason": "done",
        "steps": 5,
        "cost_usd": 0.01,
        "input_tokens": 100,
        "output_tokens": 10,
        "wall_time_s": 1.0,
        "trajectory_path": str(path),
    }
    fields.update(kw)
    return AgentResult.model_validate(fields)


class FakeSolve:
    """Scripted outcomes per (instance_id, trial): a list consumed one per attempt.

    Each item is a dict of AgentResult overrides, or an Exception to raise.
    Unscripted jobs succeed with exit_reason="done".
    """

    def __init__(self, script: dict[tuple[str, int], list[dict | Exception]] | None = None):
        self.script = script or {}
        self.calls: list[tuple[str, int]] = []
        self.running = 0
        self.max_running = 0

    async def __call__(self, task: Task, cfg: ExperimentConfig, trajectory: Path, *, llm):
        trial = int(trajectory.stem)
        self.calls.append((task.instance_id, trial))
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            await asyncio.sleep(0.01)
            outcomes = self.script.get((task.instance_id, trial), [])
            outcome = outcomes.pop(0) if outcomes else {}
            if isinstance(outcome, Exception):
                raise outcome
            return agent_result(task, trajectory, **outcome)
        finally:
            self.running -= 1


def run(tmp_path: Path, solve: FakeSolve, cfg: ExperimentConfig | None = None, **kw):
    cfg = cfg or config()
    return asyncio.run(
        run_batch(
            cfg,
            TASKS,
            tmp_path,
            "run-1",
            llm=FakeLLM([]),
            solve=solve,
            infra_backoff_s=0,
            **kw,
        )
    )


# --- planning & resume -----------------------------------------------------------------


def test_plan_is_trial_major_and_skips_done() -> None:
    jobs = plan_jobs(TASKS, trials=2, done={("dummy__b", 0)})
    # all of trial 0 (minus the finished job) before any of trial 1
    assert [j.key for j in jobs] == [("dummy__a", 0), ("dummy__a", 1), ("dummy__b", 1)]
    assert jobs[0] == Job(TASKS[0], 0)


def test_runs_every_task_and_trial_and_writes_rows(tmp_path: Path) -> None:
    solve = FakeSolve()
    rows = run(tmp_path, solve)
    assert sorted(solve.calls) == [
        ("dummy__a", 0),
        ("dummy__a", 1),
        ("dummy__b", 0),
        ("dummy__b", 1),
    ]
    on_disk = read_jsonl(tmp_path / RESULTS_FILE, ResultRow)
    assert len(rows) == len(on_disk) == 4
    row = on_disk[0]
    assert (row.run_id, row.config, row.model) == ("run-1", "test", "fake/m")
    assert row.resolved is None  # not graded yet
    assert Path(row.patch_path).read_text() == "diff --git a/x b/x\n"


def test_resume_skips_finished_jobs(tmp_path: Path) -> None:
    run(tmp_path, FakeSolve(), cfg=config(trials=1))
    second = FakeSolve()
    rows = run(tmp_path, second, cfg=config(trials=2))  # extend the run with a second trial
    assert sorted(second.calls) == [("dummy__a", 1), ("dummy__b", 1)]
    assert len(rows) == 2
    assert len(load_rows(tmp_path)) == 4


def test_concurrency_limit_is_respected(tmp_path: Path) -> None:
    solve = FakeSolve()
    run(tmp_path, solve, cfg=config(trials=5, concurrency=3))
    assert len(solve.calls) == 10
    assert solve.max_running == 3


# --- the retry rule ---------------------------------------------------------------------


def test_infra_failure_is_retried_and_succeeds(tmp_path: Path) -> None:
    solve = FakeSolve(
        {("dummy__a", 0): [EnvError("docker down"), {"infra_error": True, "cost_usd": 0.02}]}
    )
    rows = run(tmp_path, solve, cfg=config(trials=1))
    row = next(r for r in rows if r.key == ("dummy__a", 0))
    assert solve.calls.count(("dummy__a", 0)) == 3
    assert row.infra_attempts == 3
    assert row.discarded_cost_usd == 0.02
    assert row.failure_category is None
    assert (tmp_path / "dummy__a" / "0.infra2.jsonl").is_file()  # failed attempt kept


def test_infra_failure_exhausted_is_excluded_not_failed(tmp_path: Path) -> None:
    solve = FakeSolve({("dummy__a", 0): [EnvError("docker down")] * 3})
    rows = run(tmp_path, solve, cfg=config(trials=1))
    row = next(r for r in rows if r.key == ("dummy__a", 0))
    assert row.failure_category == ENV_ERROR
    assert row.exit_reason == "error"
    assert "after 3 attempts" in (row.error or "")
    assert Path(row.patch_path).read_text() == ""


def test_env_errors_are_retried_on_resume(tmp_path: Path) -> None:
    run(tmp_path, FakeSolve({("dummy__a", 0): [EnvError("down")] * 3}), cfg=config(trials=1))
    again = FakeSolve()
    run(tmp_path, again, cfg=config(trials=1))
    assert again.calls == [("dummy__a", 0)]
    assert load_rows(tmp_path)[0].failure_category is None  # latest row wins


@pytest.mark.parametrize(
    "outcome",
    [
        {"exit_reason": "max_steps"},
        {"exit_reason": "budget"},
        {"exit_reason": "done", "patch": ""},  # said DONE without a fix
        {"exit_reason": "error", "error": "BadRequestError: context too long"},
    ],
)
def test_agent_failures_are_never_retried(tmp_path: Path, outcome: dict) -> None:
    solve = FakeSolve({("dummy__a", 0): [outcome]})
    rows = run(tmp_path, solve, cfg=config(trials=1))
    row = next(r for r in rows if r.key == ("dummy__a", 0))
    assert solve.calls.count(("dummy__a", 0)) == 1
    assert row.exit_reason == outcome["exit_reason"]
    assert row.infra_attempts == 1
    assert row.failure_category is None


# --- config snapshot ---------------------------------------------------------------------


def test_resume_refuses_a_different_config(tmp_path: Path) -> None:
    ensure_run_config(tmp_path, config())
    ensure_run_config(tmp_path, config(trials=5, concurrency=8))  # allowed to change
    with pytest.raises(RunConfigMismatch, match="max_steps"):
        ensure_run_config(tmp_path, config().model_copy(update={"max_steps": 99}))
