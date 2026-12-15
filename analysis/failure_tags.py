"""Tag every unresolved task-trial with exactly one category from the fixed taxonomy.

Rules run in order; the first that matches wins. Rules are heuristics, so a run folder may
contain `overrides.yaml` with human corrections; both the rule's answer and the override
are kept, so you can see how often the rules were wrong.

The gold patch is used here (after the run) to compare which files the agent touched.
It never reaches a prompt.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel

from runner.results import ENV_ERROR, GradeRow, JobKey, ResultRow

Category = Literal[
    "wrong_location",
    "wrong_fix",
    "broke_other_tests",
    "bad_edit",
    "out_of_steps",
    "out_of_budget",
    "env_error",
    "gave_up",
]
CATEGORIES: tuple[Category, ...] = get_args(Category)

DESCRIPTIONS: dict[Category, str] = {
    "wrong_location": "never changed the code the real fix changes",
    "wrong_fix": "changed the right files, but the hidden tests still fail",
    "broke_other_tests": "the target tests pass, but previously passing tests now fail",
    "bad_edit": "the patch doesn't apply, or the patched code no longer loads",
    "out_of_steps": "hit max_steps",
    "out_of_budget": "hit the cost limit",
    "env_error": "lost to infrastructure (excluded from the score)",
    "gave_up": "declared DONE without changing anything",
}

OVERRIDES_FILE = "overrides.yaml"
FAILURES_FILE = "failures.jsonl"
_DIFF_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


class FailureTag(BaseModel):
    instance_id: str
    trial: int
    category: Category  # final answer (override if present, else the rule's)
    rule_category: Category  # what the rules decided
    reason: str  # which rule fired, in words
    overridden: bool = False
    note: str | None = None  # from the override
    files_touched: list[str] = []
    gold_files: list[str] = []

    @property
    def key(self) -> JobKey:
        return (self.instance_id, self.trial)


class Override(BaseModel):
    instance_id: str
    trial: int
    category: Category
    note: str | None = None


def changed_files(patch: str) -> list[str]:
    """Paths a unified git diff touches (new path for renames)."""
    return sorted({b for _, b in _DIFF_HEADER.findall(patch)})


def classify(
    row: ResultRow, grade: GradeRow | None, patch: str, gold_patch: str
) -> tuple[Category, str] | None:
    """(category, reason) for a failed task-trial; None if resolved or not gradeable yet."""
    if row.failure_category == ENV_ERROR:
        return "env_error", row.error or "infrastructure failure"
    if row.resolved:
        return None
    if row.exit_reason == "budget":
        return "out_of_budget", row.error or "budget exceeded"
    if row.exit_reason == "max_steps":
        return "out_of_steps", f"stopped at {row.steps} steps"
    if not patch.strip():
        return "gave_up", f"exit={row.exit_reason} with an empty patch"
    if grade is None:
        return None  # not graded yet: nothing to say
    if not grade.patch_applied:
        return "bad_edit", "patch did not apply"
    if grade.errors:
        return "bad_edit", f"patched code does not load: {grade.errors[0]}"
    f2p_ok = all(grade.fail_to_pass.values())
    broken = [t for t, ok in grade.pass_to_pass.items() if not ok]
    if f2p_ok and broken:
        return "broke_other_tests", f"{len(broken)} previously passing test(s) fail: {broken[0]}"
    touched, gold = set(changed_files(patch)), set(changed_files(gold_patch))
    if gold and not touched & gold:
        return "wrong_location", f"touched {sorted(touched)}, the fix is in {sorted(gold)}"
    failing = [t for t, ok in grade.fail_to_pass.items() if not ok]
    return (
        "wrong_fix",
        f"{len(failing)} target test(s) still fail: {failing[0] if failing else '?'}",
    )


def load_overrides(run_dir: Path) -> dict[JobKey, Override]:
    path = run_dir / OVERRIDES_FILE
    if not path.is_file():
        return {}
    items = yaml.safe_load(path.read_text()) or []
    return {(o.instance_id, o.trial): o for o in (Override.model_validate(i) for i in items)}


def tag_failures(
    rows: list[ResultRow],
    grades: dict[JobKey, GradeRow],
    gold_patches: dict[str, str],
    overrides: dict[JobKey, Override] | None = None,
) -> list[FailureTag]:
    overrides = overrides or {}
    tags = []
    for row in rows:
        patch = Path(row.patch_path).read_text() if Path(row.patch_path).is_file() else ""
        gold = gold_patches.get(row.instance_id, "")
        verdict = classify(row, grades.get(row.key), patch, gold)
        if verdict is None:
            continue
        rule_category, reason = verdict
        override = overrides.get(row.key)
        tags.append(
            FailureTag(
                instance_id=row.instance_id,
                trial=row.trial,
                category=override.category if override else rule_category,
                rule_category=rule_category,
                reason=reason,
                overridden=override is not None,
                note=override.note if override else None,
                files_touched=changed_files(patch),
                gold_files=changed_files(gold),
            )
        )
    return tags


def breakdown(tags: list[FailureTag], *, include_env_errors: bool = False) -> dict[Category, int]:
    """Count per category, in taxonomy order, zeros included (the taxonomy is fixed)."""
    counts = Counter(t.category for t in tags)
    return {c: counts.get(c, 0) for c in CATEGORIES if include_env_errors or c != "env_error"}


def render_failures_markdown(tags: list[FailureTag]) -> str:
    counts = breakdown(tags)
    total = sum(counts.values())
    lines = ["## Failure breakdown", ""]
    if not total:
        return "\n".join([*lines, "No scored failures.", ""])
    biggest = max(counts, key=lambda c: counts[c])
    lines += [
        f"{total} scored failures · biggest category: **{biggest}** "
        f"({counts[biggest]}/{total}) — {DESCRIPTIONS[biggest]}",
        "",
        "| category | count | share | meaning |",
        "|---|---|---|---|",
    ]
    for category, n in counts.items():
        lines.append(f"| {category} | {n} | {n / total:.0%} | {DESCRIPTIONS[category]} |")
    lines += ["", "| task | trial | category | why |", "|---|---|---|---|"]
    for t in sorted(tags, key=lambda t: (t.category, t.instance_id, t.trial)):
        why = t.note if t.overridden and t.note else t.reason
        mark = " (manual)" if t.overridden else ""
        lines.append(f"| {t.instance_id} | {t.trial} | {t.category}{mark} | {why} |")
    return "\n".join([*lines, ""])
