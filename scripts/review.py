"""Human review of fixes no test could verify (Milestone 8): list, show, approve, reject.

    uv run python scripts/review.py list
    uv run python scripts/review.py show <task id>
    uv run python scripts/review.py approve <task id>
    uv run python scripts/review.py reject <task id> --comments "also handle empty lists"

A paused task is a LangGraph thread stopped at `interrupt()` in the human_review node, saved
in Postgres. approve / reject resume it with `Command(resume=...)`: approve → the fix is
remembered; reject → the comments go back to the agent for another attempt (which may pause
for review again).
"""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from langgraph.types import Command

from tasks.fresh_intake import load_fresh_task
from workflow.console import print_outcome, print_update
from workflow.graph import build_graph, thread_config
from workflow.nodes import LiveDeps
from workflow.runtime import (
    CheckpointUnavailable,
    config_of_run,
    drive,
    open_checkpointer,
    paused_threads,
    pending_review,
    read_only_graph,
    render_review,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)


async def _list() -> None:
    async with open_checkpointer(None) as saver:
        paused = await paused_threads(saver)
    if not paused:
        typer.echo("nothing is waiting for review")
    for thread_id, payload in paused:
        typer.echo(
            f"{thread_id:55} attempt {payload.get('attempt')}  ${payload.get('cost_usd', 0):.4f}"
        )


async def _show(thread_id: str) -> None:
    async with open_checkpointer(None) as saver:
        snapshot = await read_only_graph(saver).aget_state(thread_config(thread_id))
    payload = pending_review(snapshot)
    if payload is None:
        raise typer.BadParameter(f"{thread_id} is not waiting for review")
    task_dir = snapshot.values.get("task_dir")
    typer.echo(render_review(payload, load_fresh_task(Path(task_dir)) if task_dir else None))


async def _answer(thread_id: str, approved: bool, comments: str) -> None:
    async with open_checkpointer(None) as saver:
        snapshot = await read_only_graph(saver).aget_state(thread_config(thread_id))
        if pending_review(snapshot) is None:
            raise typer.BadParameter(f"{thread_id} is not waiting for review")
        run_dir = Path(snapshot.values["run_dir"])
        graph = build_graph(LiveDeps(config_of_run(run_dir), run_dir, run_dir.name), saver)
        decision = {"approved": approved, "comments": comments}
        final = await drive(graph, Command(resume=decision), thread_id, print_update)
        print_outcome(final, thread_id)


def _run(coro: object) -> None:
    try:
        asyncio.run(coro)  # type: ignore[arg-type]
    except CheckpointUnavailable as e:
        raise typer.BadParameter(str(e)) from e


@app.command("list")
def list_() -> None:
    """Tasks waiting for a human decision."""
    _run(_list())


@app.command()
def show(thread_id: str) -> None:
    """The issue, the AI's explanation and the full diff."""
    _run(_show(thread_id))


@app.command()
def approve(thread_id: str) -> None:
    """Accept the change: it is recorded as human-approved and remembered."""
    _run(_answer(thread_id, True, ""))


@app.command()
def reject(
    thread_id: str,
    comments: Annotated[str, typer.Option(help="What should change (sent to the agent).")] = "",
) -> None:
    """Send the change back to the agent with your comments (if attempts are left)."""
    _run(_answer(thread_id, False, comments))


if __name__ == "__main__":
    app()
