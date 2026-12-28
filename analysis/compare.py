"""The results table: one row per run, each compared with its parent config (the ladder).

Each config names its `parent` and must differ from it in exactly ONE setting (ground rule:
one change per experiment); `config_changes` computes that difference and the table prints it.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from analysis.failure_tags import Category, breakdown, load_overrides, tag_failures
from analysis.summary import RunSummary, summarize
from runner.results import CONFIG_FILE, load_grades, load_rows
from tasks.models import Task

# Fields that don't change what is measured (or are bookkeeping).
NOT_MEASURED = frozenset({"name", "parent", "seed_note", "trials", "concurrency"})


class RunComparison(BaseModel):
    run_id: str
    config: str
    parent: str | None
    config_values: dict[str, Any]
    summary: RunSummary
    failures: dict[Category, int]
    per_task_rate: dict[str, float]  # fraction of scored trials resolved, per task


def config_changes(parent: dict[str, Any], child: dict[str, Any]) -> list[str]:
    """Human-readable list of measured settings that differ, e.g. ['tools: +edit_file']."""
    changes = []
    for key in sorted((set(parent) | set(child)) - NOT_MEASURED):
        before, after = parent.get(key), child.get(key)
        if before == after:
            continue
        if key == "tools" and isinstance(before, list) and isinstance(after, list):
            added = [f"+{t}" for t in after if t not in before]
            removed = [f"-{t}" for t in before if t not in after]
            changes.append("tools: " + " ".join(added + removed))
        else:
            changes.append(f"{key}: {before} → {after}")
    return changes


def load_run(run_dir: Path, tasks: dict[str, Task]) -> RunComparison:
    rows = load_rows(run_dir)
    summary = summarize(rows)
    gold = {iid: t.gold_patch for iid, t in tasks.items()}
    tags = tag_failures(rows, load_grades(run_dir), gold, load_overrides(run_dir))
    values = yaml.safe_load((run_dir / CONFIG_FILE).read_text())
    per_task = {}
    for task, outcomes in summary.per_task.items():
        known = [o for o in outcomes if o is not None]
        per_task[task] = sum(known) / len(known) if known else 0.0
    return RunComparison(
        run_id=run_dir.name,
        config=summary.config,
        parent=values.get("parent"),
        config_values=values,
        summary=summary,
        failures=breakdown(tags),
        per_task_rate=per_task,
    )


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_comparison(runs: list[RunComparison]) -> str:
    by_config = {r.config: r for r in runs}  # latest run per config wins
    lines = [
        "| harness | change from parent | resolve rate | Δ vs parent | tasks ↑/↓ "
        "| cost/task | steps | biggest failure |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        s = run.summary
        parent = by_config.get(run.parent) if run.parent else None
        if run.parent is None:
            change, delta, moves = "—", "—", "—"
        elif parent is None:
            change, delta, moves = f"(parent `{run.parent}` not in table)", "—", "—"
        else:
            change = ", ".join(config_changes(parent.config_values, run.config_values)) or "none"
            delta = f"{100 * (s.resolve_rate_mean - parent.summary.resolve_rate_mean):+.1f} pts"
            common = set(run.per_task_rate) & set(parent.per_task_rate)
            up = sum(run.per_task_rate[t] > parent.per_task_rate[t] for t in common)
            down = sum(run.per_task_rate[t] < parent.per_task_rate[t] for t in common)
            moves = f"{up}↑ {down}↓"
        total = sum(run.failures.values())
        biggest = "none"
        if total:
            top = max(run.failures, key=lambda c: run.failures[c])
            biggest = f"{top} ({run.failures[top]}/{total})"
        lines.append(
            f"| `{run.config}` | {change} | {_pct(s.resolve_rate_mean)} ± "
            f"{_pct(s.resolve_rate_std)} | {delta} | {moves} | ${s.cost_per_job_mean:.4f} "
            f"| {s.steps_mean:.1f} | {biggest} |"
        )
    lines += [
        "",
        "Δ is resolve-rate points vs the parent row; tasks ↑/↓ counts tasks whose per-task "
        "solve rate rose/fell (paired comparison on the same tasks). Differences within the "
        "± spread are noise.",
        "",
        "### Failures by category",
        "",
        "| harness | " + " | ".join(runs[0].failures) + " |" if runs else "",
        "|---|" + "---|" * len(runs[0].failures) if runs else "",
    ]
    for run in runs:
        lines.append(f"| `{run.config}` | " + " | ".join(map(str, run.failures.values())) + " |")
    return "\n".join(lines) + "\n"
