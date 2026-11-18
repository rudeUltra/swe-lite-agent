"""bash: the baseline agent's only tool. Runs one command in the sandbox via env.exec()."""

import asyncio

from pydantic import BaseModel, Field

from agent.ctx import Ctx
from agent.truncate import truncate
from env.base import REPO_DIR, ExecResult
from tools.base import Tool

DESCRIPTION = (
    f"Run a bash command in the repository sandbox ({REPO_DIR}). Each call starts a fresh "
    "shell in the repository root: `cd` and `export` do not persist between calls, so chain "
    "with `&&`. No network access. Returns the exit code, stdout and stderr; long output is "
    "truncated."
)


class BashParams(BaseModel):
    command: str = Field(description="The bash command to run.")
    timeout: int | None = Field(
        default=None, description="Seconds before the command is killed (default 60, max 600)."
    )


def format_exec_result(result: ExecResult, max_chars: int) -> str:
    """What the model sees after a command: exit code, then stdout/stderr (truncated)."""
    parts: list[str] = []
    if result.timed_out:
        parts.append(
            f"ERROR: command timed out after {result.duration_s:.0f}s and was killed. "
            "Use a faster command or pass a larger timeout."
        )
    parts.append(f"exit_code: {result.exit_code}")
    if result.stdout:
        parts.append("stdout:\n" + truncate(result.stdout, max_chars))
    if result.stderr:
        parts.append("stderr:\n" + truncate(result.stderr, max_chars))
    if not result.stdout and not result.stderr:
        parts.append("(no output)")
    return "\n".join(parts)


def make_bash_tool(default_timeout_s: int = 60, max_output_chars: int = 10_000) -> Tool:
    async def run(args: BashParams, ctx: Ctx) -> str:
        if not args.command.strip():
            return "ERROR: empty command"
        timeout = args.timeout or default_timeout_s
        # env.exec is blocking (Docker SDK); run it in a thread to keep the event loop free.
        result = await asyncio.to_thread(ctx.env.exec, args.command, timeout)
        return format_exec_result(result, max_output_chars)

    return Tool(name="bash", description=DESCRIPTION, params=BashParams, fn=run)
