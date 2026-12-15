"""Rebuild a run's analysis: failure tags, report.md, and the HTML viewer.

    uv run python scripts/analyze_run.py baseline-2026-12-14
    open results/baseline-2026-12-14/site/index.html

Re-run after editing results/<run_id>/overrides.yaml (manual failure tags), e.g.:

    - instance_id: dummy__paginate_last_page
      trial: 0
      category: gave_up
      note: claimed a fix it never made
"""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from analysis.report import build_report
from runner.results import CONFIG_FILE
from tasks.loader import load_tasks


def main(
    run_id: Annotated[str, typer.Argument(help="Folder name under results/.")],
    results: Path = Path("results"),
) -> None:
    run_dir = results / run_id
    config_file = run_dir / CONFIG_FILE
    if not config_file.is_file():
        raise typer.BadParameter(f"{run_dir} is not a run folder (no {CONFIG_FILE})")
    dataset = yaml.safe_load(config_file.read_text())["dataset"]
    report = build_report(run_dir, {t.instance_id: t for t in load_tasks(dataset)})
    typer.echo(report.markdown)
    typer.secho(f"viewer: {report.index_html}", bold=True)


if __name__ == "__main__":
    typer.run(main)
