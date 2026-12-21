"""Grade phase: grade every solved-but-ungraded task-trial of a run, append to grades.jsonl.

Separate from solving so a run can be re-graded without re-running (or re-paying for)
the agent. Dummy/fresh tasks use the custom grader; SWE-bench uses the official harness
(Milestone 3b).
"""

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from grading.custom_grade import GradeResult, grade
from runner.results import (
    ENV_ERROR,
    GRADES_FILE,
    GradeRow,
    ResultRow,
    append_jsonl,
    load_grades,
    load_rows,
)
from tasks.models import Task

GradeFn = Callable[[Task, str], GradeResult]
OnGrade = Callable[[GradeRow, int, int], None]

CUSTOM_GRADED_SOURCES = frozenset({"dummy", "fresh"})

# Errors meaning "the patched code doesn't even load" (vs. code that runs but is wrong).
BROKEN_CODE = re.compile(
    r"\b(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError)\b"
)


def broken_code_errors(log: str, limit: int = 5) -> list[str]:
    """Distinct log lines showing the patched code failed to load, for failure analysis."""
    found: list[str] = []
    for line in log.splitlines():
        line = line.strip()
        if BROKEN_CODE.search(line) and line[:200] not in found:
            found.append(line[:200])
            if len(found) == limit:
                break
    return found


def is_verifiable(task: Task) -> bool:
    """A task can be graded only if some test reproduces the bug."""
    return bool(task.fail_to_pass)


def grade_one(row: ResultRow, task: Task, grade_fn: GradeFn) -> GradeRow:
    patch = Path(row.patch_path).read_text()
    if not patch.strip():  # nothing to apply: unresolved without spending a container
        return GradeRow(
            instance_id=row.instance_id,
            trial=row.trial,
            resolved=False,
            patch_applied=False,
            empty_patch=True,
        )
    if task.source not in CUSTOM_GRADED_SOURCES:
        raise NotImplementedError(f"{task.source}: official SWE-bench grading is Milestone 3b")
    result = grade_fn(task, patch)
    return GradeRow(
        instance_id=row.instance_id,
        trial=row.trial,
        resolved=result.resolved,
        patch_applied=result.patch_applied,
        fail_to_pass=result.fail_to_pass,
        pass_to_pass=result.pass_to_pass,
        errors=broken_code_errors(result.log),
    )


def grade_run(
    run_dir: Path,
    tasks: dict[str, Task],
    *,
    grade_fn: GradeFn = grade,
    concurrency: int = 4,
    on_grade: OnGrade | None = None,
) -> list[GradeRow]:
    """Grade what isn't graded yet. Skipped (left ungraded, so not scored): jobs lost to
    infrastructure, and unverifiable tasks (a fresh task with no test that fails at base)."""
    graded = load_grades(run_dir)
    todo = [
        row
        for row in load_rows(run_dir)
        if row.key not in graded
        and row.failure_category != ENV_ERROR
        and row.instance_id in tasks
        and is_verifiable(tasks[row.instance_id])
    ]
    out: list[GradeRow] = []
    # grade() blocks on Docker; threads let several grading containers run at once.
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(grade_one, row, tasks[row.instance_id], grade_fn) for row in todo]
        for future in as_completed(futures):
            grade_row = future.result()
            append_jsonl(run_dir / GRADES_FILE, grade_row)  # main thread only: no races
            out.append(grade_row)
            if on_grade:
                on_grade(grade_row, len(out), len(todo))
    return out
