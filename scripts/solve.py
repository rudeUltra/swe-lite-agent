"""Fix a bug in YOUR code: a folder + a bug description (+ optional tests).

    uv run python scripts/solve.py --code ./my_project --issue "median is wrong for even lists"
    uv run python scripts/solve.py --code ./my_project --issue bug.md --tests ./test_median.py

Steps: intake (tasks/fresh/<id>/) -> build image + run the tests at base -> agent solves in
the sandbox -> the hidden tests verify the patch -> everything is stored like a benchmark run
in results/fresh-<config>/ (rows, grades, trajectories, patches). Analyse all user tasks so far:

    uv run python scripts/analyze_run.py fresh-dev

The tests are hidden from the agent and only used to check its fix. Without tests (or if
none fail before the fix) the task is still solved but recorded as unverified.

Memory (Milestone 7, config `memory:` + `retrieval:`): similar past bugs are looked up before
solving (retrieval: prompt / tool), and a fix that passes the tests is remembered afterwards
(`--no-remember` to skip). Unverified fixes are not remembered (human review: Milestone 8).
"""

import asyncio
import functools
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from agent.config import ExperimentConfig, load_config
from grading.batch_grade import grade_run
from runner.batch import run_batch
from runner.results import ResultRow, ensure_run_config, load_grades, load_rows
from runner.solve import make_llm, solve_task
from tasks.fresh_intake import (
    IntakeError,
    create_fresh_task,
    load_fresh_task,
    prepare_fresh_task,
)
from tasks.models import Task


def _issue_text(issue: str) -> str:
    """--issue is either the description itself or a path to a file holding it."""
    try:
        path = Path(issue)
        if path.is_file():
            return path.read_text()
    except OSError:  # e.g. "file name too long": it's text, not a path
        pass
    return issue


def _remember(cfg: ExperimentConfig, task: Task, run_id: str, row: ResultRow) -> None:
    from rag.memory import make_embedder, remember
    from rag.store import MemoryStore, MemoryUnavailable

    assert cfg.memory is not None
    try:
        store = MemoryStore.from_config(cfg.memory).connect()
    except MemoryUnavailable as e:
        typer.secho(f"not remembered: {e}", fg="yellow")
        return
    memory, cost = asyncio.run(  # a new event loop: give it its own client (rate limiter)
        remember(
            store,
            make_embedder(cfg.memory, cfg.api_key_env),
            make_llm(cfg),
            task=task,
            run_id=run_id,
            trial=row.trial,
            patch=Path(row.patch_path).read_text(),
            resolved=True,
            steps=row.steps,
            cost_usd=row.cost_usd,
            trajectory_path=row.trajectory_path,
        )
    )
    store.close()
    typer.echo(f"remembered (${cost:.4f}):\n  " + memory.summary.replace("\n", "\n  "))


def main(
    code: Annotated[Path, typer.Option(help="Folder with the code to fix.")],
    issue: Annotated[str, typer.Option(help="Bug description, or a file containing it.")],
    tests: Annotated[
        Path | None, typer.Option(help="Test file or folder that shows the bug (hidden).")
    ] = None,
    config: Path = Path("configs/dev.yaml"),
    run_id: Annotated[str | None, typer.Option(help="Default: fresh-<config name>.")] = None,
    results: Path = Path("results"),
    remember_fix: Annotated[
        bool, typer.Option("--remember/--no-remember", help="Store a verified fix in memory.")
    ] = True,
) -> None:
    # One attempt per user task, recorded as a "fresh" dataset run (so analyze_run finds it).
    cfg = load_config(config).model_copy(update={"dataset": "fresh", "trials": 1})
    run_id = run_id or f"fresh-{cfg.name}"
    run_dir = results / run_id
    ensure_run_config(run_dir, cfg)  # before intake: a config clash shouldn't leave a task

    try:
        task_dir = create_fresh_task(code, _issue_text(issue), tests)
    except IntakeError as e:
        raise typer.BadParameter(str(e)) from e
    typer.secho(f"\n== INTAKE  {task_dir}", bold=True)

    typer.echo("building the sandbox image and running the tests before any fix ...")
    probe = prepare_fresh_task(task_dir)
    typer.echo(
        f"base commit {probe.base_commit[:12]}: {len(probe.fail_to_pass)} hidden test(s) "
        f"reproduce the bug, {len(probe.pass_to_pass)} test(s) pass and must keep passing"
    )
    for name in probe.uncollected:
        typer.secho(f"  warning: {name} could not be collected before the fix", fg="yellow")
    if probe.failing_visible:
        typer.secho(
            f"  note: {len(probe.failing_visible)} visible test(s) already fail; "
            "they are not used for grading",
            fg="yellow",
        )
    if not probe.verifiable:
        typer.secho(
            "  no hidden test fails before the fix: the result will be UNVERIFIED", fg="yellow"
        )
    task = load_fresh_task(task_dir)

    llm = make_llm(cfg)
    solve_fn = solve_task
    if cfg.retrieval != "none":
        from rag.memory import open_memory
        from rag.store import MemoryUnavailable

        try:  # real use: everything remembered before this task started is visible
            memory = open_memory(cfg, created_before=datetime.now(UTC))
        except MemoryUnavailable as e:
            raise typer.BadParameter(str(e)) from e
        typer.echo(f"memory: {memory.store.count()} past fixes (retrieval: {cfg.retrieval})")
        solve_fn = functools.partial(solve_task, memory=memory)

    typer.secho(f"\n== SOLVE  {task.instance_id} with {cfg.model}", bold=True)
    asyncio.run(run_batch(cfg, [task], run_dir, run_id, llm=llm, solve=solve_fn))
    if probe.verifiable:
        typer.secho("\n== VERIFY  running the hidden tests on the patch", bold=True)
        grade_run(run_dir, {task.instance_id: task}, concurrency=1)

    row = next(r for r in load_rows(run_dir) if r.instance_id == task.instance_id)
    grade = load_grades(run_dir).get(row.key)
    if row.failure_category == "env_error":
        verdict, color = "LOST TO INFRASTRUCTURE", "yellow"
    elif row.resolved is None:
        verdict, color = "UNVERIFIED", "yellow"
    else:
        verdict, color = ("RESOLVED", "green") if row.resolved else ("NOT RESOLVED", "red")
    typer.secho(f"\n{verdict}", fg=color, bold=True, nl=False)
    typer.echo(
        f"  exit={row.exit_reason}  steps={row.steps}  cost=${row.cost_usd:.4f}  "
        f"time={row.wall_time_s:.0f}s"
    )
    if row.error:
        typer.echo(f"error: {row.error}")
    if grade:
        for name, passed in {**grade.fail_to_pass, **grade.pass_to_pass}.items():
            if not passed:
                typer.echo(f"  failing: {name}")
    if row.resolved and remember_fix and cfg.memory is not None:
        _remember(cfg, task, run_id, row)
    elif row.resolved is None and row.failure_category != "env_error":
        typer.echo("not remembered: unverified fixes need human approval (Milestone 8)")
    typer.echo(f"patch:      {row.patch_path}")
    typer.echo(f"trajectory: uv run python scripts/show_trajectory.py {row.trajectory_path}")
    typer.echo(f"report:     uv run python scripts/analyze_run.py {run_id}")


if __name__ == "__main__":
    typer.run(main)
