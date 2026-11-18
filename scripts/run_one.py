"""Run the agent on ONE dummy task, grade the patch, and print where the trajectory is.

uv run python scripts/run_one.py slugify_punctuation
uv run python scripts/run_one.py env_bool_override --config configs/dev.yaml
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from agent.config import load_config
from grading.custom_grade import grade
from runner.solve import solve_task
from tasks.dummy_loader import DUMMY_ROOT, load_dummy_task, task_dirs


def main(
    task: Annotated[str, typer.Argument(help="Dummy task directory name.")],
    config: Path = Path("configs/dev.yaml"),
    results: Path = Path("results"),
) -> None:
    task_dir = DUMMY_ROOT / task
    if not (task_dir / "task.toml").is_file():
        names = ", ".join(d.name for d in task_dirs())
        raise typer.BadParameter(f"unknown task {task!r}; available: {names}")
    cfg = load_config(config)
    t = load_dummy_task(task_dir)

    run_id = f"{cfg.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    trajectory = results / run_id / t.instance_id / "0.jsonl"
    typer.echo(
        f"running {t.instance_id} with {cfg.model} (max {cfg.max_steps} steps, "
        f"${cfg.max_cost_usd:.2f}) ..."
    )

    result = asyncio.run(solve_task(t, cfg, trajectory))
    graded = grade(t, result.patch)

    row = {**result.model_dump(), "config": cfg.name, "model": cfg.model,
           "resolved": graded.resolved, "fail_to_pass": graded.fail_to_pass,
           "pass_to_pass": graded.pass_to_pass}  # fmt: skip
    trajectory.with_suffix(".result.json").write_text(json.dumps(row, indent=2))

    verdict = typer.style(
        "RESOLVED" if graded.resolved else "NOT RESOLVED",
        fg="green" if graded.resolved else "red",
        bold=True,
    )
    typer.echo(
        f"\n{verdict}  exit={result.exit_reason}  steps={result.steps}  "
        f"cost=${result.cost_usd:.4f}  tokens={result.input_tokens}+{result.output_tokens}  "
        f"time={result.wall_time_s:.0f}s"
    )
    if result.error:
        typer.echo(f"error: {result.error}")
    for name, ok in {**graded.fail_to_pass, **graded.pass_to_pass}.items():
        if not ok:
            typer.echo(f"  failing: {name}")
    typer.echo(f"trajectory: {trajectory}")
    typer.echo(f"view it:    uv run python scripts/show_trajectory.py {trajectory}")


if __name__ == "__main__":
    typer.run(main)
