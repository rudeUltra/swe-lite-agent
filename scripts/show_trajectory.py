"""Print a trajectory (.jsonl) as a readable conversation in the terminal.

uv run python scripts/show_trajectory.py results/<run_id>/<instance_id>/0.jsonl
uv run python scripts/show_trajectory.py <path> --full     # system prompt + full outputs
"""

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from agent.trajectory import read_trajectory


def _indent(text: str, max_lines: int | None, prefix: str = "    ") -> str:
    lines = text.rstrip("\n").splitlines() or [""]
    hidden = 0
    if max_lines is not None and len(lines) > max_lines:
        hidden = len(lines) - max_lines
        lines = lines[:max_lines]
    out = "\n".join(prefix + line for line in lines)
    if hidden:
        out += f"\n{prefix}... ({hidden} more lines; use --full)"
    return out


def _describe_call(call: dict[str, Any]) -> str:
    fn = call.get("function", {})
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        return f"{fn.get('name')}(<invalid JSON> {fn.get('arguments')!r})"
    if fn.get("name") == "bash" and isinstance(args, dict) and "command" in args:
        timeout = f"   [timeout={args['timeout']}]" if args.get("timeout") else ""
        return f"$ {args['command']}{timeout}"
    return f"{fn.get('name')}({json.dumps(args)})"


def main(
    path: Path,
    full: Annotated[bool, typer.Option(help="Show system prompt and untruncated outputs.")] = False,
    max_lines: Annotated[int, typer.Option(help="Output lines shown per tool call.")] = 20,
) -> None:
    limit = None if full else max_lines
    for ev in read_trajectory(path):
        kind = ev["type"]
        if kind == "run_start":
            typer.secho(f"━━ {ev['instance_id']} · {ev['model']} ━━", bold=True)
            for msg in ev["messages"]:
                if msg["role"] == "system" and not full:
                    continue
                typer.secho(f"[{msg['role']}]", fg="cyan")
                typer.echo(_indent(msg["content"], None))
        elif kind == "llm_call":
            typer.secho(
                f"\n── step {ev['step']} · {ev['input_tokens']} in / {ev['output_tokens']} out"
                f" · ${ev['cost_usd']:.5f} (total ${ev['total_cost_usd']:.4f})"
                f" · {ev['latency_s']:.1f}s",
                fg="bright_black",
            )
            msg = ev["message"]
            if msg.get("content"):
                typer.secho("assistant:", fg="magenta")
                typer.echo(_indent(msg["content"], None))
            for call in msg.get("tool_calls") or []:
                typer.secho(_indent(_describe_call(call), None, prefix="  "), fg="yellow")
        elif kind == "tool_call":
            typer.secho(_indent(ev["output"], limit), fg="red" if ev["is_error"] else None)
        elif kind == "note":
            typer.secho(f"  ! {ev['text']} (nudged the model)", fg="yellow")
        elif kind == "run_end":
            typer.secho(
                f"\n━━ exit={ev['exit_reason']} · {ev['steps']} steps · ${ev['cost_usd']:.4f}"
                f" · {ev['input_tokens']}+{ev['output_tokens']} tokens"
                f" · {ev['wall_time_s']:.0f}s ━━",
                bold=True,
            )
            if ev.get("error"):
                typer.secho(f"error: {ev['error']}", fg="red")
            typer.secho("patch:", fg="cyan")
            typer.echo(_indent(ev["patch"] or "(empty)", None))


if __name__ == "__main__":
    typer.run(main)
