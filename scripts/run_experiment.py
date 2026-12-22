"""Run an experiment: SOLVE every task x trial -> GRADE every patch -> REPORT.

    uv run python scripts/run_experiment.py --config configs/baseline.yaml
    # quick check: one task, one trial
    uv run python scripts/run_experiment.py --config configs/baseline.yaml \
        --tasks slugify_punctuation --trials 1
    # re-grade an existing run without re-running the agent
    uv run python scripts/run_experiment.py --config configs/baseline.yaml \
        --run-id baseline-2026-11-18 --no-solve --regrade

Re-running the same command resumes: finished task-trials are skipped, finished grades
are kept, and the report is rebuilt from everything on disk.
"""

import asyncio
import functools
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from agent.config import load_config
from analysis.report import build_report
from grading.batch_grade import grade_run
from runner.batch import run_batch
from runner.results import (
    GRADES_FILE,
    GradeRow,
    ResultRow,
    ensure_run_config,
    load_rows,
    memory_cutoff,
)
from runner.solve import make_llm, solve_task
from tasks.loader import load_tasks, select_tasks


def _print_row(row: ResultRow, i: int, n: int) -> None:
    note = ""
    if row.failure_category == "env_error":
        note = typer.style("  LOST TO INFRA (excluded)", fg="yellow")
    elif row.infra_attempts > 1:
        note = f"  (infra attempts: {row.infra_attempts})"
    typer.echo(
        f"[{i:>3}/{n}] {row.instance_id:40} t{row.trial}  {row.exit_reason:9} "
        f"{row.steps:>3} steps  ${row.cost_usd:.4f}  {row.wall_time_s:>4.0f}s{note}"
    )


def _print_grade(g: GradeRow, i: int, n: int) -> None:
    verdict = typer.style("resolved", fg="green") if g.resolved else typer.style("failed", fg="red")
    extra = (
        " (empty patch)" if g.empty_patch else "" if g.patch_applied else " (patch did not apply)"
    )
    typer.echo(f"[{i:>3}/{n}] {g.instance_id:40} t{g.trial}  {verdict}{extra}")


def main(
    config: Annotated[Path, typer.Option(help="Experiment YAML in configs/.")],
    run_id: Annotated[str | None, typer.Option(help="Default: <config name>-<date>.")] = None,
    tasks: Annotated[str | None, typer.Option(help="Comma-separated subset of tasks.")] = None,
    trials: Annotated[int | None, typer.Option(help="Override the config's trials.")] = None,
    results: Path = Path("results"),
    solve: Annotated[bool, typer.Option(help="Run the agent (phase 1).")] = True,
    grade: Annotated[bool, typer.Option(help="Grade patches (phase 2).")] = True,
    regrade: Annotated[bool, typer.Option(help="Discard existing grades first.")] = False,
    max_infra_attempts: int = 3,
) -> None:
    cfg = load_config(config)
    if trials is not None:
        cfg = cfg.model_copy(update={"trials": trials})
    selected = select_tasks(load_tasks(cfg.dataset), tasks.split(",") if tasks else [])
    run_id = run_id or f"{cfg.name}-{date.today().isoformat()}"
    run_dir = results / run_id
    ensure_run_config(run_dir, cfg)

    if solve:
        typer.secho(
            f"\n== SOLVE  {run_id}: {len(selected)} tasks x {cfg.trials} trials, "
            f"concurrency {cfg.concurrency}, {cfg.model}",
            bold=True,
        )
        solve_fn = solve_task
        if cfg.retrieval != "none":
            from rag.memory import open_memory

            cutoff = memory_cutoff(run_dir)
            memory = open_memory(cfg, created_before=cutoff)
            typer.echo(
                f"memory: {memory.store.count()} stored fixes, visible if created before "
                f"{cutoff:%Y-%m-%d %H:%M:%S} UTC (retrieval: {cfg.retrieval})"
            )
            solve_fn = functools.partial(solve_task, memory=memory)
        rows = asyncio.run(
            run_batch(
                cfg,
                selected,
                run_dir,
                run_id,
                llm=make_llm(cfg),  # ONE client for all jobs: one shared rate limiter
                solve=solve_fn,
                max_infra_attempts=max_infra_attempts,
                on_row=_print_row,
            )
        )
        if not rows:
            typer.echo("nothing to do: every task-trial already has a result")

    if grade:
        if regrade and (run_dir / GRADES_FILE).is_file():
            (run_dir / GRADES_FILE).rename(run_dir / f"{GRADES_FILE}.old")
        typer.secho(f"\n== GRADE  {run_id}", bold=True)
        graded = grade_run(
            run_dir,
            {t.instance_id: t for t in selected},
            concurrency=cfg.concurrency,
            on_grade=_print_grade,
        )
        if not graded:
            typer.echo("nothing to grade")

    if not load_rows(run_dir):
        typer.echo("no results yet")
        return
    # Phase 3: summary + failure tags + HTML viewer (rebuildable: scripts/analyze_run.py)
    report = build_report(run_dir, {t.instance_id: t for t in load_tasks(cfg.dataset)})
    typer.secho(f"\n== REPORT  {run_dir / 'report.md'}\n", bold=True)
    typer.echo(report.markdown)
    typer.secho(f"viewer: {report.index_html}", bold=True)


if __name__ == "__main__":
    typer.run(main)
