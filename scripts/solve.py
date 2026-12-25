"""Fix a bug in YOUR code: a folder + a bug description (+ optional tests).

    docker compose up -d     # Postgres: workflow checkpoints (+ memory)
    uv run python scripts/solve.py --code ./my_project --issue "median is wrong for even lists"
    uv run python scripts/solve.py --code ./my_project --issue bug.md --tests ./test_median.py
    uv run python scripts/solve.py --resume <task id>      # after a crash / Ctrl-C

The real-use workflow (Milestone 8, workflow/graph.py), one LangGraph thread per task:

    prepare (build image, run tests at base) → solve → verify
        tests pass                → remember the fix in memory
        tests fail                → solve again with the test output (≤ max_attempts)
        no test can check the fix → AI explanation → human review → approve: remember
                                                                   → reject: solve again

The tests are hidden from the agent and only used to check its fix (and, on a retry, their
failure output is the feedback). Every step is checkpointed in Postgres: a crashed run resumes
with --resume, and a review can be answered now (interactive terminal) or later:

    uv run python scripts/review.py list

Everything is stored like a benchmark run in results/fresh-<config>/ (rows per attempt,
grades, trajectories, patches): uv run python scripts/analyze_run.py fresh-dev
"""

import asyncio
import sys
from pathlib import Path
from typing import Annotated

import typer

from agent.config import load_config
from runner.results import ensure_run_config
from tasks.dummy_loader import read_spec
from tasks.fresh_intake import IntakeError, create_fresh_task
from workflow.console import print_outcome, run_until_done
from workflow.graph import build_graph, thread_config
from workflow.nodes import LiveDeps
from workflow.runtime import (
    CheckpointUnavailable,
    config_of_run,
    open_checkpointer,
    read_only_graph,
)


def _issue_text(issue: str) -> str:
    """--issue is either the description itself or a path to a file holding it."""
    try:
        path = Path(issue)
        if path.is_file():
            return path.read_text()
    except OSError:  # e.g. "file name too long": it's text, not a path
        pass
    return issue


async def _start(
    code: Path, issue: str, tests: Path | None, config: Path, run_id: str | None,
    results: Path, remember: bool, interactive: bool,
) -> None:  # fmt: skip
    # Recorded as a "fresh" dataset run (so analyze_run finds it); retries are attempts.
    cfg = load_config(config).model_copy(update={"dataset": "fresh", "trials": 1})
    run_id = run_id or f"fresh-{cfg.name}"
    run_dir = results / run_id
    ensure_run_config(run_dir, cfg)  # before intake: a config clash shouldn't leave a task
    async with open_checkpointer(cfg) as saver:  # fail early if Postgres is down
        try:
            task_dir = create_fresh_task(code, _issue_text(issue), tests)
        except IntakeError as e:
            raise typer.BadParameter(str(e)) from e
        thread_id = read_spec(task_dir).instance_id
        typer.secho(f"== {thread_id}  ({cfg.model}, up to {cfg.max_attempts} attempts)", bold=True)
        graph = build_graph(LiveDeps(cfg, run_dir, run_id, remember_fixes=remember), saver)
        start = {"task_dir": str(task_dir), "instance_id": thread_id, "run_dir": str(run_dir)}
        print_outcome(await run_until_done(graph, thread_id, start, interactive=interactive),
                      thread_id)  # fmt: skip


async def _resume(thread_id: str, remember: bool, interactive: bool) -> None:
    async with open_checkpointer(None) as saver:
        values = (await read_only_graph(saver).aget_state(thread_config(thread_id))).values
        if not values:
            raise typer.BadParameter(f"no workflow thread {thread_id!r}")
        run_dir = Path(values["run_dir"])
        cfg = config_of_run(run_dir)
        typer.secho(f"== resuming {thread_id}", bold=True)
        graph = build_graph(LiveDeps(cfg, run_dir, run_dir.name, remember_fixes=remember), saver)
        print_outcome(await run_until_done(graph, thread_id, None, interactive=interactive),
                      thread_id)  # fmt: skip


def main(
    code: Annotated[Path | None, typer.Option(help="Folder with the code to fix.")] = None,
    issue: Annotated[str | None, typer.Option(help="Bug description, or a file with it.")] = None,
    tests: Annotated[
        Path | None, typer.Option(help="Test file or folder that shows the bug (hidden).")
    ] = None,
    config: Path = Path("configs/dev.yaml"),
    run_id: Annotated[str | None, typer.Option(help="Default: fresh-<config name>.")] = None,
    results: Path = Path("results"),
    resume: Annotated[str | None, typer.Option(help="Continue this task id.")] = None,
    remember: Annotated[
        bool, typer.Option("--remember/--no-remember", help="Store accepted fixes in memory.")
    ] = True,
    review_now: Annotated[
        bool | None,
        typer.Option(
            "--review-now/--review-later",
            help="Answer a review in this terminal (default: if it is interactive).",
        ),
    ] = None,
) -> None:
    interactive = sys.stdin.isatty() if review_now is None else review_now
    try:
        if resume:
            asyncio.run(_resume(resume, remember, interactive))
        elif code is not None and issue is not None:
            asyncio.run(_start(code, issue, tests, config, run_id, results, remember, interactive))
        else:
            raise typer.BadParameter("give --code and --issue, or --resume <task id>")
    except CheckpointUnavailable as e:
        raise typer.BadParameter(str(e)) from e


if __name__ == "__main__":
    typer.run(main)
