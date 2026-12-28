"""Terminal side of the workflow, shared by scripts/solve.py and scripts/review.py."""

from pathlib import Path
from typing import Any

import typer
from langgraph.types import Command, StateSnapshot

from tasks.fresh_intake import load_fresh_task
from tasks.models import Task
from workflow.runtime import Graph, drive, is_finished, pending_review, render_review

Tone = str  # "info" | "ok" | "bad" | "warn"


def describe_update(node: str, update: dict[str, Any]) -> list[tuple[str, Tone]]:
    """Human-readable lines for one finished node (terminal and web UI)."""
    lines: list[tuple[str, Tone]] = []
    for event in update.get("history", []):
        if node == "prepare":
            if event["fail_to_pass"] or event["pass_to_pass"]:
                lines.append((
                    f"{event['fail_to_pass']} hidden test(s) reproduce the bug, "
                    f"{event['pass_to_pass']} must keep passing", "info",
                ))  # fmt: skip
            else:
                lines.append(("sandbox ready (no tests given)", "info"))
            lines += [(f"note: {note}", "warn") for note in event.get("notes", [])]
        elif node == "solve":
            lines.append((
                f"attempt {event['attempt'] + 1}: {event['exit_reason']}, "
                f"{event['steps']} steps, ${event['cost_usd']:.4f}", "info",
            ))  # fmt: skip
        elif node == "verify":
            if event.get("skipped"):
                lines.append(("skipped: no test can check this fix", "warn"))
            else:
                ok = event["passed"]
                lines.append((f"tests {'PASS' if ok else 'FAIL'}", "ok" if ok else "bad"))
        elif node == "human_review":
            comments = f": {event['comments']}" if event.get("comments") else ""
            tone = "ok" if event["review"] == "approved" else "bad"
            lines.append((f"{event['review']}{comments}", tone))
        elif node == "remember":
            lines.append(("stored in memory" if event["stored"] else "not stored", "info"))
        elif node == "give_up":
            lines.append(("gave up: no attempts left", "bad"))
        elif node == "finish_unverified":
            lines.append(("finished without verification", "warn"))
        elif node == "explain":
            lines.append(("explanation written for the reviewer", "info"))
    return lines


_COLOR = {"ok": "green", "bad": "red", "warn": "yellow"}


def print_update(node: str, update: dict[str, Any]) -> None:
    """One line per finished node, as the graph streams them."""
    label = {"human_review": "review", "remember": "memory"}.get(node, node)
    for text, tone in describe_update(node, update):
        typer.secho(f"[{label}]".ljust(10) + text, fg=_COLOR.get(tone))


def ask_reviewer(payload: dict[str, Any], task: Task | None) -> dict[str, Any]:
    typer.echo("\n" + render_review(payload, task) + "\n")
    approved = typer.confirm("Approve this change?", default=False)
    comments = (
        ""
        if approved
        else typer.prompt("What should change? (sent to the agent)", default="", show_default=False)
    )
    return {"approved": approved, "comments": comments}


async def run_until_done(
    graph: Graph, thread_id: str, start: dict[str, Any] | None, *, interactive: bool
) -> StateSnapshot:
    """Start (start=initial state) or continue (start=None) a thread. Answers reviews in the
    terminal if interactive; otherwise returns while paused, to be answered via review.py."""
    if start is not None:
        snapshot = await drive(graph, start, thread_id, print_update)  # type: ignore[arg-type]
    else:
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        if pending_review(snapshot) is None and not is_finished(snapshot):
            snapshot = await drive(graph, None, thread_id, print_update)  # crash → resume
    while (payload := pending_review(snapshot)) is not None and interactive:
        task_dir = snapshot.values.get("task_dir")
        task = load_fresh_task(Path(task_dir)) if task_dir else None
        snapshot = await drive(
            graph, Command(resume=ask_reviewer(payload, task)), thread_id, print_update
        )
    return snapshot


def print_outcome(snapshot: StateSnapshot, thread_id: str) -> None:
    values = snapshot.values
    if pending_review(snapshot) is not None:
        typer.secho("\nPAUSED: waiting for a human review", fg="yellow", bold=True)
        typer.echo(f"  uv run python scripts/review.py show {thread_id}")
        typer.echo(f"  uv run python scripts/review.py approve {thread_id}")
        typer.echo(f'  uv run python scripts/review.py reject {thread_id} --comments "..."')
        return
    status = values.get("status")
    if status is None:
        typer.secho("\nSTOPPED before finishing", fg="yellow", bold=True)
        typer.echo(f"  resume: uv run python scripts/solve.py --resume {thread_id}")
        return
    color = {"resolved": "green", "approved": "green", "unverified": "yellow"}.get(status, "red")
    typer.secho(f"\n{status.upper().replace('_', ' ')}", fg=color, bold=True, nl=False)
    typer.echo(f"  attempts={values.get('attempts', 0)}  cost=${values.get('cost_usd', 0.0):.4f}")
    if values.get("memory_note"):
        typer.echo("remembered:\n  " + values["memory_note"].replace("\n", "\n  "))
    run_dir = values.get("run_dir", "")
    typer.echo(f"results:  {run_dir}/{thread_id}/")
    typer.echo(f"report:   uv run python scripts/analyze_run.py {Path(run_dir).name}")
