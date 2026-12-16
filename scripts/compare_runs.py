"""Build the results table from several runs (ladder order = argument order).

    uv run python scripts/compare_runs.py baseline-2026-12-14 plus_done_guard-2026-12-16 ...

Writes results/comparison.md and prints it.
"""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from analysis.compare import load_run, render_comparison
from runner.results import CONFIG_FILE
from tasks.loader import load_tasks


def main(
    run_ids: Annotated[list[str], typer.Argument(help="Run folders under results/, in order.")],
    results: Path = Path("results"),
    out: Path = Path("results/comparison.md"),
) -> None:
    runs = []
    for run_id in run_ids:
        run_dir = results / run_id
        if not (run_dir / CONFIG_FILE).is_file():
            raise typer.BadParameter(f"{run_dir} is not a run folder")
        dataset = yaml.safe_load((run_dir / CONFIG_FILE).read_text())["dataset"]
        tasks = {t.instance_id: t for t in load_tasks(dataset)}
        runs.append(load_run(run_dir, tasks))
    table = render_comparison(runs)
    out.write_text(table)
    typer.echo(table)
    typer.secho(f"written to {out}", bold=True)


if __name__ == "__main__":
    typer.run(main)
