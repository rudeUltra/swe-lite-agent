"""run_tests: run pytest and return a short summary (Milestone 5, experiment 3).

Raw pytest output is long and the useful parts (which tests failed and why) are scattered;
this returns counts, the failing test ids, and the first failure's traceback.
Assumes the repo's tests run with plain `python -m pytest` (true for the dummy tasks;
SWE-bench repos with custom runners are a 3b concern).
"""

import asyncio
import re
import shlex

from pydantic import BaseModel, Field

from agent.ctx import Ctx
from agent.truncate import truncate
from grading.custom_grade import parse_pytest_report
from tools.base import Tool

DESCRIPTION = (
    "Run tests with pytest and get a short summary: pass/fail counts, the failing test ids, "
    "and the first failure's traceback. Select test files or node ids, optionally filter by "
    "name with `keyword` (pytest -k). With no tests given, runs the whole test suite."
)
FAILING = frozenset({"FAILED", "ERROR"})
_SECTION = re.compile(r"^=+ (FAILURES|ERRORS) =+$")
_BLOCK = re.compile(r"^_{3,} .* _{3,}$")
_SUMMARY = re.compile(r"^=+ (.*\b(passed|failed|error|errors|skipped|no tests ran)\b.*) =+$")


class RunTestsParams(BaseModel):
    tests: list[str] = Field(
        default_factory=list,
        description="Test files or node ids, e.g. ['tests/test_x.py::test_y']. Empty = all.",
    )
    keyword: str | None = Field(default=None, description="pytest -k expression, e.g. 'slug'.")
    timeout: int | None = Field(default=None, description="Seconds (default 300, max 600).")


def first_failure(output: str) -> str | None:
    """The first block of pytest's FAILURES (or ERRORS) section."""
    lines = output.splitlines()
    in_section, block = False, []
    for line in lines:
        if _SECTION.match(line):
            in_section = True
            continue
        if not in_section:
            continue
        if _BLOCK.match(line):
            if block:
                break
            block.append(line)
        elif line.startswith("=") and block:  # next section (e.g. short test summary)
            break
        elif block:
            block.append(line)
    return "\n".join(block) if block else None


def summarize_pytest(output: str, exit_code: int, max_chars: int = 4000) -> str:
    statuses = parse_pytest_report(output)
    failing = [test for test, status in statuses.items() if status in FAILING]
    summary = next(
        (m.group(1) for line in reversed(output.splitlines()) if (m := _SUMMARY.match(line))),
        None,
    )
    if summary is None:  # pytest didn't get to run tests (bad path, usage error, crash)
        return f"exit_code: {exit_code}\npytest did not report results:\n" + truncate(
            output, max_chars
        )
    parts = [f"exit_code: {exit_code}", f"summary: {summary}"]
    if failing:
        parts.append("failing:\n" + "\n".join(f"  {t}" for t in failing[:30]))
        if len(failing) > 30:
            parts.append(f"  ... and {len(failing) - 30} more")
        if block := first_failure(output):
            parts.append("first failure:\n" + truncate(block, max_chars))
    return "\n".join(parts)


def make_run_tests_tool(default_timeout_s: int = 300, max_output_chars: int = 4000) -> Tool:
    async def run(args: RunTestsParams, ctx: Ctx) -> str:
        cmd = ["python", "-m", "pytest", "-rA", "-p", "no:cacheprovider", "--tb=short"]
        cmd += [shlex.quote(t) for t in args.tests]
        if args.keyword:
            cmd += ["-k", shlex.quote(args.keyword)]
        result = await asyncio.to_thread(
            ctx.env.exec, " ".join(cmd), args.timeout or default_timeout_s
        )
        if result.timed_out:
            return (
                f"ERROR: tests timed out after {result.duration_s:.0f}s. Select fewer tests "
                "or pass a larger timeout."
            )
        return summarize_pytest(result.stdout + result.stderr, result.exit_code, max_output_chars)

    return Tool(name="run_tests", description=DESCRIPTION, params=RunTestsParams, fn=run)
