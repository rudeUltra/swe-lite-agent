"""Prompts for the single agent. Only the issue text reaches the model: no test names,
no hidden tests, no gold patch (CLAUDE.md rule 4)."""

import re

from env.base import REPO_DIR
from tasks.models import Task

DONE_TOKEN = "DONE"

SYSTEM_PROMPT = f"""\
You are an autonomous software engineer. Your job is to resolve an issue in a code repository.

## Environment
- The repository is at {REPO_DIR}. Every command starts in {REPO_DIR}.
- You have one tool, `bash`. Each call runs in a NEW shell: `cd`, `export` and shell variables
  do not carry over between calls. Chain commands with `&&`, e.g. `cd src && ls`.
- There is no internet access and no interactive input. Do not start editors (vim, nano),
  pagers, or anything that waits for input.
- Long outputs are truncated. Prefer targeted commands (`grep -n`, `sed -n '10,40p' file`)
  over printing large files.

## How to work
1. Find the code relevant to the issue.
2. Reproduce the problem with a small script or command before changing anything.
3. Fix the root cause in the source code. Keep the change minimal and consistent with the
   surrounding code.
4. Re-run your reproduction and the existing tests to confirm the fix and check for regressions.
5. Do not edit existing tests to make them pass.
6. Delete any temporary files you created (e.g. reproduction scripts) before finishing.

## Finishing
When the fix is complete, reply WITHOUT calling a tool: give a short summary of what you
changed, and put {DONE_TOKEN} alone on the last line. Only write {DONE_TOKEN} when you are finished.
"""

NO_TOOL_CALL_NUDGE = (
    "You did not call a tool. If the fix is complete, reply with a short summary and "
    f"{DONE_TOKEN} alone on the last line. Otherwise, continue working using the bash tool."
)

# Last non-empty line is DONE, tolerating markdown decoration such as **DONE** or `DONE.`
_DONE_LINE = re.compile(rf"^[\s*_`#>]*{DONE_TOKEN}[\s*_`.!]*$")


def render_issue_prompt(task: Task) -> str:
    return (
        f"Resolve the following issue in the repository at {REPO_DIR}.\n\n"
        f"<issue>\n{task.problem_statement.strip()}\n</issue>"
    )


def is_done(content: str | None) -> bool:
    """True if the model's reply ends with the DONE marker on its own line."""
    if not content:
        return False
    lines = [line for line in content.strip().splitlines() if line.strip()]
    return bool(lines) and bool(_DONE_LINE.match(lines[-1]))
