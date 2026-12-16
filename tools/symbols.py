"""find_symbol: where is a Python name defined and used? (Milestone 5, experiment 4)

Uses the syntax tree, so unlike grep it ignores comments and strings and tells definitions
apart from usages. The scanning script runs inside the sandbox (fed over stdin); nothing
the agent asks for runs on the host.
"""

import asyncio
import json
import shlex
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.ctx import Ctx
from env.base import REPO_DIR
from tools.base import Tool

SCRIPT = (Path(__file__).parent / "find_symbol_script.py").read_text()
DESCRIPTION = (
    "Find where a Python name (function, class, method, attribute or module-level variable) "
    "is defined and where it is used, using the syntax tree: unlike grep it skips comments "
    "and strings. Returns file:line and the source line for each match."
)
_HEREDOC = "__SWE_LITE_FIND_SYMBOL__"


class FindSymbolParams(BaseModel):
    name: str = Field(
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="The identifier, e.g. 'total_pages' or 'TTLCache' (no dots).",
    )
    path: str = Field(default=".", description=f"Directory to search, relative to {REPO_DIR}.")


def format_results(name: str, data: dict[str, Any]) -> str:
    defs, uses = data["definitions"], data["usages"]
    parts = [f"Definitions of `{name}` ({len(defs)}):"]
    parts += [f"  {d['file']}:{d['line']}  {d['text']}" for d in defs] or ["  (none found)"]
    parts.append(f"Usages ({data['total_usages']}):")
    parts += [f"  {u['file']}:{u['line']}  {u['text']}" for u in uses] or ["  (none found)"]
    if data["truncated"]:
        parts.append("  ... results truncated; narrow `path` to see more")
    parts.append(f"({data['files_scanned']} Python files scanned)")
    return "\n".join(parts)


def make_find_symbol_tool() -> Tool:
    async def run(args: FindSymbolParams, ctx: Ctx) -> str:
        cmd = (
            f"python - {shlex.quote(args.name)} {shlex.quote(args.path)} <<'{_HEREDOC}'\n"
            f"{SCRIPT}\n{_HEREDOC}"
        )
        result = await asyncio.to_thread(ctx.env.exec, cmd, 120)
        if result.exit_code != 0:
            return f"ERROR: symbol search failed: {(result.stderr or result.stdout).strip()[:500]}"
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            return f"ERROR: unexpected output from symbol search: {result.stdout[:500]}"
        return format_results(args.name, data)

    return Tool(
        name="find_symbol",
        description=DESCRIPTION,
        params=FindSymbolParams,
        fn=run,
        read_only=True,
    )
