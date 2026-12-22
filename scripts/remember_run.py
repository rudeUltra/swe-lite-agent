"""Load a graded run's verified fixes into memory (summary + embedding per fix).

    docker compose up -d
    uv run python scripts/remember_run.py baseline-2026-12-14 --config configs/memory_none.yaml

Eval runs never write to memory on their own; this is the explicit step that "teaches" the
memory (e.g. seed it from runs on tasks/dummy, then evaluate on tasks/siblings). Only fixes
resolved by the hidden tests are stored. Idempotent: fixes already stored are skipped.
`--config` supplies the memory settings and the summarizer model (the run's own config
may have no memory section).
"""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import yaml

from agent.config import load_config
from rag.memory import make_embedder, remember
from rag.store import MemoryStore
from runner.results import CONFIG_FILE, load_rows
from runner.solve import make_llm
from tasks.loader import load_tasks


async def _remember_all(run_dir: Path, config_path: Path, limit: int | None) -> None:
    cfg = load_config(config_path)
    if cfg.memory is None:
        raise typer.BadParameter(f"{config_path} has no `memory:` section")
    run_cfg = yaml.safe_load((run_dir / CONFIG_FILE).read_text())
    tasks = {t.instance_id: t for t in load_tasks(run_cfg["dataset"])}
    store = MemoryStore.from_config(cfg.memory).connect()
    embedder = make_embedder(cfg.memory, cfg.api_key_env)
    llm = make_llm(cfg)
    run_id = run_dir.name

    rows = [r for r in load_rows(run_dir) if r.resolved and r.instance_id in tasks]
    pending = [r for r in rows if not store.exists(run_id, r.instance_id, r.trial)]
    todo = pending if limit is None else pending[:limit]
    typer.echo(
        f"{run_id}: {len(rows)} resolved fixes, {len(rows) - len(pending)} already stored, "
        f"remembering {len(todo)} (memory holds {store.count()})"
    )
    cost = 0.0
    for row in todo:
        memory, summary_cost = await remember(
            store,
            embedder,
            llm,
            task=tasks[row.instance_id],
            run_id=run_id,
            trial=row.trial,
            patch=Path(row.patch_path).read_text(),
            resolved=True,
            steps=row.steps,
            cost_usd=row.cost_usd,
            trajectory_path=row.trajectory_path,
        )
        cost += summary_cost
        typer.echo(f"\n{row.instance_id} t{row.trial}\n  " + memory.summary.replace("\n", "\n  "))
    typer.echo(
        f"\nmemory now holds {store.count()} fixes; spent ${cost:.4f} on summaries "
        f"+ ${embedder.cost_usd:.6f} on embeddings"
    )
    store.close()


def main(
    run_id: Annotated[str, typer.Argument(help="Graded run folder under results/.")],
    config: Annotated[Path, typer.Option(help="Config with a `memory:` section.")],
    results: Path = Path("results"),
    limit: Annotated[int | None, typer.Option(help="Remember at most this many.")] = None,
) -> None:
    run_dir = results / run_id
    if not (run_dir / CONFIG_FILE).is_file():
        raise typer.BadParameter(f"{run_dir} is not a run folder")
    asyncio.run(_remember_all(run_dir, config, limit))


if __name__ == "__main__":
    typer.run(main)
