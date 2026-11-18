"""Validate the dummy tasks themselves (Milestone 0 "done when").

For every task, grade two patches with the custom grader:
  * empty patch -> every fail_to_pass test must FAIL and every pass_to_pass test must PASS
                   (the bug is real, the visible tests are green at base)
  * gold patch  -> resolved (the task is solvable and the grader works)

    uv run python scripts/build_dummy_images.py   # first
    uv run python scripts/grade_gold_patches.py
"""

from pathlib import Path
from typing import Annotated

import docker
import typer

from grading.custom_grade import GradeResult, grade
from tasks.dummy_loader import DUMMY_ROOT, load_dummy_task, load_gold_patch, task_dirs


def _base_problems(r: GradeResult) -> list[str]:
    problems = [f"f2p passes at base: {t}" for t, ok in r.fail_to_pass.items() if ok]
    problems += [f"p2p fails at base: {t}" for t, ok in r.pass_to_pass.items() if not ok]
    return problems


def _gold_problems(r: GradeResult) -> list[str]:
    if not r.patch_applied:
        return ["gold patch does not apply"]
    failing = {**r.fail_to_pass, **r.pass_to_pass}
    return [f"fails with gold: {t}" for t, ok in failing.items() if not ok]


def main(
    root: Path = DUMMY_ROOT,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Print logs.")] = False,
) -> None:
    client = docker.from_env()
    dirs = task_dirs(root)
    n_valid = 0
    for task_dir in dirs:
        task = load_dummy_task(task_dir)
        if not task.base_commit:
            typer.echo(f"{task.instance_id}: no base_commit — run build_dummy_images.py first")
            raise typer.Exit(1)

        base = grade(task, "", client=client)
        gold = grade(task, load_gold_patch(task_dir), client=client)
        problems = _base_problems(base) + _gold_problems(gold)

        n_valid += not problems
        typer.echo(f"{'OK  ' if not problems else 'FAIL'} {task.instance_id}")
        for p in problems:
            typer.echo(f"       {p}")
        if verbose or problems:
            typer.echo(f"--- base log ---\n{base.log}\n--- gold log ---\n{gold.log}")

    typer.echo(f"\n{n_valid}/{len(dirs)} tasks valid (fail at base, resolved by gold)")
    raise typer.Exit(0 if n_valid == len(dirs) else 1)


if __name__ == "__main__":
    typer.run(main)
