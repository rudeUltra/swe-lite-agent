"""Turn a run's rows into the numbers that go in the results table.

Resolve rate is computed per trial, then reported as mean ± sample std across trials
(ground rule: report variance). Jobs lost to infrastructure (env_error) are excluded from
every rate, and the report says how many were excluded.
"""

import statistics
from collections import Counter

from pydantic import BaseModel

from runner.results import ENV_ERROR, ResultRow


class RunSummary(BaseModel):
    run_id: str
    config: str
    model: str
    n_tasks: int
    n_trials: int
    n_jobs: int
    n_excluded: int  # env_error: lost to infrastructure, not scored
    n_ungraded: int  # finished but not graded yet, not scored
    per_trial_resolve_rate: list[float]
    resolve_rate_mean: float
    resolve_rate_std: float  # sample std across trials (0 with a single trial)
    tasks_solved_every_trial: int
    tasks_solved_some_trials: int
    tasks_never_solved: int
    cost_per_job_mean: float
    total_cost_usd: float  # including attempts discarded for infra failures
    steps_mean: float
    wall_time_mean_s: float
    exit_reasons: dict[str, int]  # scored jobs only
    per_task: dict[str, list[bool | None]]  # by trial; None = excluded / ungraded / missing
    # Real-use workflow only (Milestone 8); always 0 for benchmark runs.
    n_resolved_after_retry: int = 0  # resolved by tests, but not on the first attempt
    n_human_approved: int = 0  # no test could verify; a human approved (NOT a test pass)
    n_human_rejected: int = 0


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(rows: list[ResultRow]) -> RunSummary:
    if not rows:
        raise ValueError("no results to summarize")
    scored = [r for r in rows if r.failure_category != ENV_ERROR and r.resolved is not None]
    n_trials = max(r.trial for r in rows) + 1
    tasks = sorted({r.instance_id for r in rows})

    per_trial = []
    for t in range(n_trials):
        trial_rows = [r for r in scored if r.trial == t]
        if trial_rows:
            per_trial.append(sum(bool(r.resolved) for r in trial_rows) / len(trial_rows))

    per_task: dict[str, list[bool | None]] = {task: [None] * n_trials for task in tasks}
    for r in scored:
        per_task[r.instance_id][r.trial] = r.resolved

    every = some = never = 0
    for outcomes in per_task.values():
        known = [o for o in outcomes if o is not None]
        if not known:
            continue
        if all(known):
            every += 1
        elif any(known):
            some += 1
        else:
            never += 1

    return RunSummary(
        run_id=rows[0].run_id,
        config=rows[0].config,
        model=rows[0].model,
        n_tasks=len(tasks),
        n_trials=n_trials,
        n_jobs=len(rows),
        n_excluded=sum(r.failure_category == ENV_ERROR for r in rows),
        n_ungraded=sum(r.failure_category != ENV_ERROR and r.resolved is None for r in rows),
        per_trial_resolve_rate=per_trial,
        resolve_rate_mean=_mean(per_trial),
        resolve_rate_std=statistics.stdev(per_trial) if len(per_trial) >= 2 else 0.0,
        tasks_solved_every_trial=every,
        tasks_solved_some_trials=some,
        tasks_never_solved=never,
        cost_per_job_mean=_mean([r.cost_usd for r in scored]),
        total_cost_usd=sum(
            r.cost_usd + r.discarded_cost_usd + r.earlier_attempts_cost_usd for r in rows
        ),
        steps_mean=_mean([float(r.steps) for r in scored]),
        wall_time_mean_s=_mean([r.wall_time_s for r in scored]),
        exit_reasons=dict(Counter(r.exit_reason for r in scored).most_common()),
        per_task=per_task,
        n_resolved_after_retry=sum(bool(r.resolved) and r.attempt > 0 for r in scored),
        n_human_approved=sum(r.resolved is None and r.review == "approved" for r in rows),
        n_human_rejected=sum(r.review == "rejected" for r in rows),
    )


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_markdown(s: RunSummary) -> str:
    trials = ", ".join(_pct(r) for r in s.per_trial_resolve_rate) or "n/a"
    exits = " · ".join(f"{k} {v}" for k, v in s.exit_reasons.items()) or "n/a"
    lines = [
        f"# Run `{s.run_id}`",
        "",
        f"config `{s.config}` · model `{s.model}` · {s.n_tasks} tasks x {s.n_trials} trials "
        f"({s.n_jobs} task-trials)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| resolve rate | **{_pct(s.resolve_rate_mean)} ± {_pct(s.resolve_rate_std)}** "
        f"(per trial: {trials}) |",
        f"| tasks solved in every trial | {s.tasks_solved_every_trial} / {s.n_tasks} |",
        f"| tasks solved in some trials | {s.tasks_solved_some_trials} |",
        f"| tasks never solved | {s.tasks_never_solved} |",
        f"| cost per task-trial | ${s.cost_per_job_mean:.4f} |",
        f"| total spend (incl. discarded infra attempts) | ${s.total_cost_usd:.4f} |",
        f"| steps per task-trial | {s.steps_mean:.1f} |",
        f"| wall time per task-trial | {s.wall_time_mean_s:.0f}s |",
        f"| exit reasons (scored) | {exits} |",
        f"| excluded: lost to infrastructure | {s.n_excluded} |",
        f"| not graded (yet, or no test to verify with) | {s.n_ungraded} |",
        *(
            [
                f"| resolved only after a retry (real use) | {s.n_resolved_after_retry} |",
                f"| no test, approved by a human (not a test pass) | {s.n_human_approved} |",
                f"| rejected by a human | {s.n_human_rejected} |",
            ]
            if s.n_resolved_after_retry or s.n_human_approved or s.n_human_rejected
            else []
        ),
        "",
        "## Per task",
        "",
        "| task | " + " | ".join(f"t{t}" for t in range(s.n_trials)) + " | solved |",
        "|---|" + "---|" * s.n_trials + "---|",
    ]
    symbol = {True: "✅", False: "❌", None: "·"}
    for task, outcomes in s.per_task.items():
        known = [o for o in outcomes if o is not None]
        cells = " | ".join(symbol[o] for o in outcomes)
        lines.append(f"| {task} | {cells} | {sum(known)}/{len(known)} |")
    lines += ["", "✅ resolved · ❌ not resolved · `·` excluded, ungraded or not run", ""]
    return "\n".join(lines)
