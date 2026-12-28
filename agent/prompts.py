"""Prompts for the single agent. Only the issue text reaches the model: no test names,
no hidden tests, no gold patch (ground rule: hidden tests stay hidden).

The system prompt is tool-neutral: it names whichever tools the config enables and adds
bash notes only when bash is one of them. How to use a tool lives in the tool's own
description, so adding a tool is ONE change (the tool), not a tool + a prompt rewrite.
"""

import re

from env.base import REPO_DIR
from tasks.models import Task

DONE_TOKEN = "DONE"

_BASH_NOTES = """\
- Each `bash` call runs in a NEW shell: `cd`, `export` and shell variables do not carry over
  between calls. Chain commands with `&&`, e.g. `cd src && ls`.
- There is no internet access and no interactive input. Do not start editors (vim, nano),
  pagers, or anything that waits for input.
- Long outputs are truncated. Prefer targeted commands (`grep -n`, `sed -n '10,40p' file`)
  over printing large files.
"""

_SYSTEM_TEMPLATE = """\
You are an autonomous software engineer. Your job is to resolve an issue in a code repository.

## Environment
- The repository is at {repo}. Every tool works relative to {repo}.
- Your tools: {tools}. Each tool's description explains how to use it.
{bash_notes}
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
changed, and put {done} alone on the last line. Only write {done} when you are finished.
"""

DONE_GUARD_NUDGE = (
    f"You wrote {DONE_TOKEN}, but no files in the repository have changed (`git diff` is "
    "empty), so nothing has been fixed yet. Make the change with a tool, check it, and then "
    f"finish. If you are certain no change is needed, explain why and write {DONE_TOKEN} again."
)

# Last non-empty line is DONE, tolerating markdown decoration such as **DONE** or `DONE.`
_DONE_LINE = re.compile(rf"^[\s*_`#>]*{DONE_TOKEN}[\s*_`.!]*$")


def render_system_prompt(tool_names: list[str]) -> str:
    return _SYSTEM_TEMPLATE.format(
        repo=REPO_DIR,
        tools=", ".join(f"`{name}`" for name in tool_names),
        bash_notes=_BASH_NOTES if "bash" in tool_names else "",
        done=DONE_TOKEN,
    )


def no_tool_call_nudge(tool_names: list[str]) -> str:
    tools = ", ".join(f"`{name}`" for name in tool_names)
    return (
        "You did not call a tool. If the fix is complete, reply with a short summary and "
        f"{DONE_TOKEN} alone on the last line. Otherwise, continue working using your tools "
        f"({tools})."
    )


def render_issue_prompt(task: Task, extra_context: str | None = None) -> str:
    """The first user message. `extra_context` (e.g. similar past bugs) goes after the issue."""
    prompt = (
        f"Resolve the following issue in the repository at {REPO_DIR}.\n\n"
        f"<issue>\n{task.problem_statement.strip()}\n</issue>"
    )
    return f"{prompt}\n\n{extra_context.strip()}" if extra_context else prompt


def is_done(content: str | None) -> bool:
    """True if the model's reply ends with the DONE marker on its own line."""
    if not content:
        return False
    lines = [line for line in content.strip().splitlines() if line.strip()]
    return bool(lines) and bool(_DONE_LINE.match(lines[-1]))
