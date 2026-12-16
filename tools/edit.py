"""edit_file: search-and-replace edits (Milestone 5, experiment 1), with an optional
syntax check that rejects edits introducing a Python syntax error (experiment 2).

Search/replace instead of whole-file rewrites: the model only has to reproduce the lines it
changes, and an ambiguous or stale `old_str` fails loudly instead of corrupting the file.
"""

import asyncio
import shlex

from pydantic import BaseModel, Field

from agent.ctx import Ctx
from env.base import REPO_DIR
from tools.base import Tool

DESCRIPTION = (
    f"Edit a file in {REPO_DIR} by replacing ONE exact occurrence of `old_str` with `new_str`. "
    "Copy `old_str` exactly from the file, including indentation and whitespace, with enough "
    "surrounding lines to be unique. To create a new file, pass an empty `old_str` and the whole "
    "file as `new_str`. Returns the edited region with line numbers."
)
CONTEXT_LINES = 3
_LINT_STAGING = "/tmp/.swe-lite-lint-candidate.py"
# Runs in the sandbox's Python so the repo's own interpreter decides what is valid syntax.
_SYNTAX_CHECK = (
    "import ast, sys\n"
    "try:\n"
    "    ast.parse(open(sys.argv[1], encoding='utf-8').read(), sys.argv[2])\n"
    "except SyntaxError as e:\n"
    "    print('%s (line %s)' % (e.msg, e.lineno))\n"
    "    sys.exit(1)\n"
)


class EditParams(BaseModel):
    path: str = Field(description=f"File path, relative to {REPO_DIR}.")
    old_str: str = Field(
        description="Exact text to replace (must occur exactly once). Empty = create a new file."
    )
    new_str: str = Field(description="Replacement text, or the full content of a new file.")


def numbered(text: str, first: int, last: int) -> str:
    """Lines first..last (1-based, inclusive) with line numbers."""
    lines = text.splitlines()
    first, last = max(1, first), min(len(lines), last)
    return "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(first, last + 1))


def occurrence_lines(text: str, needle: str) -> list[int]:
    lines, start = [], 0
    while (i := text.find(needle, start)) != -1:
        lines.append(text.count("\n", 0, i) + 1)
        start = i + 1
    return lines


def matches_ignoring_whitespace(text: str, old: str) -> bool:
    """Does `old` occur in `text` if leading/trailing whitespace on each line is ignored?
    (The most common failed edit: right lines, wrong indentation.)"""
    want = [line.strip() for line in old.strip().splitlines()]
    have = [line.strip() for line in text.splitlines()]
    return bool(want) and any(have[i : i + len(want)] == want for i in range(len(have)))


def apply_edit(text: str | None, old: str, new: str, path: str) -> tuple[str | None, str]:
    """Pure part of the tool: (new file content, message). Content None = error, don't write."""
    if text is None:
        if old:
            return None, f"ERROR: {path} does not exist. To create it, pass an empty old_str."
        return new, f"Created {path} ({new.count(chr(10)) + 1} lines)."
    if not old:
        return None, f"ERROR: {path} already exists; old_str must not be empty when editing."
    if "\ufffd" in text:
        return None, f"ERROR: {path} is not valid UTF-8 text; edit it with bash instead."
    where = occurrence_lines(text, old)
    if not where:
        hint = ""
        if matches_ignoring_whitespace(text, old):
            hint = " The text exists with different whitespace/indentation: copy it exactly."
        return None, f"ERROR: old_str not found in {path}.{hint} View the file and try again."
    if len(where) > 1:
        lines = ", ".join(map(str, where[:10]))
        return None, (
            f"ERROR: old_str occurs {len(where)} times in {path} (lines {lines}). "
            "Include more surrounding lines so it matches exactly once."
        )
    if old == new:
        return None, "ERROR: old_str and new_str are identical; nothing to change."
    updated = text.replace(old, new, 1)
    first = where[0]
    last = first + new.count("\n")
    snippet = numbered(updated, first - CONTEXT_LINES, last + CONTEXT_LINES)
    return updated, f"Edited {path}. Lines {first}-{last} now read:\n{snippet}"


async def _syntax_error(ctx: Ctx, file_path: str, display_name: str) -> str | None:
    cmd = (
        f"python -c {shlex.quote(_SYNTAX_CHECK)} "
        f"{shlex.quote(file_path)} {shlex.quote(display_name)}"
    )
    res = await asyncio.to_thread(ctx.env.exec, cmd, 60)
    if res.exit_code == 0:
        return None
    return res.stdout.strip() or res.stderr.strip() or "unknown syntax error"


def make_edit_tool(lint: bool = False) -> Tool:
    async def run(args: EditParams, ctx: Ctx) -> str:
        try:
            text: str | None = await asyncio.to_thread(ctx.env.read_file, args.path)
        except FileNotFoundError:
            text = None
        except IsADirectoryError:
            return f"ERROR: {args.path} is a directory."
        updated, message = apply_edit(text, args.old_str, args.new_str, args.path)
        if updated is None:
            return message

        if lint and args.path.endswith(".py"):
            await asyncio.to_thread(ctx.env.write_file, _LINT_STAGING, updated)
            problem = await _syntax_error(ctx, _LINT_STAGING, args.path)
            # Only reject edits that INTRODUCE an error: a file that was already broken
            # (or is new) must stay editable. The original is checked only when needed.
            if (
                problem
                and text is not None
                and await _syntax_error(ctx, args.path, args.path) is None
            ):
                return (
                    f"ERROR: edit not applied. It would introduce a syntax error in {args.path}: "
                    f"{problem}. The file is unchanged; fix new_str and try again."
                )

        await asyncio.to_thread(ctx.env.write_file, args.path, updated)
        return message

    return Tool(name="edit_file", description=DESCRIPTION, params=EditParams, fn=run)
