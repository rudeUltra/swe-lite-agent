"""Results store for one run. Everything for run `<run_id>` lives in results/<run_id>/:

    config.yaml                     config snapshot; resuming with a different config is refused
    results.jsonl                   one row per finished task-trial (solve phase), append-only
    grades.jsonl                    one row per graded task-trial (grade phase), append-only
    <instance_id>/<trial>.jsonl     trajectory
    <instance_id>/<trial>.patch     the agent's patch
    <instance_id>/<trial>.attemptN.{jsonl,patch}   real-use workflow retries (Milestone 8)
    report.md                       summary (analysis/summary.py)
    memory_cutoff.txt               runs with memory: only memories older than this are visible

Append-only files + "last row wins" on read make every phase crash-safe and resumable.
"""

from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from agent.config import ExperimentConfig
from agent.loop import ExitReason

RESULTS_FILE = "results.jsonl"
GRADES_FILE = "grades.jsonl"
CONFIG_FILE = "config.yaml"
MEMORY_CUTOFF_FILE = "memory_cutoff.txt"
ENV_ERROR = "env_error"  # failure_category for jobs lost to infrastructure (excluded from score)

# Config fields that may change when resuming a run: they don't change what is measured.
RESUMABLE_FIELDS = frozenset({"trials", "concurrency"})

JobKey = tuple[str, int]  # (instance_id, trial)


class ResultRow(BaseModel):
    """One task-trial (CLAUDE.md results schema + a few runner fields)."""

    run_id: str
    config: str
    instance_id: str
    trial: int
    model: str
    resolved: bool | None = None  # None until graded (merged in from grades.jsonl)
    cost_usd: float
    steps: int
    input_tokens: int
    output_tokens: int
    wall_time_s: float
    exit_reason: ExitReason
    error: str | None = None
    failure_category: str | None = None  # runner sets "env_error"; the rest in Milestone 4
    infra_attempts: int = 1  # >1: earlier attempts were lost to infrastructure and retried
    discarded_cost_usd: float = 0.0  # LLM spend on those discarded attempts
    # Real-use workflow (Milestone 8): retries after failed tests / rejected review. Benchmark
    # runs never retry, so these stay 0 / None there. The latest attempt's row wins.
    attempt: int = 0
    earlier_attempts_cost_usd: float = 0.0
    review: str | None = None  # "approved" / "rejected" (merged in from grades.jsonl)
    trajectory_path: str
    patch_path: str

    @property
    def key(self) -> JobKey:
        return (self.instance_id, self.trial)


class GradeRow(BaseModel):
    instance_id: str
    trial: int
    attempt: int = 0
    # None = no test could verify it (a human review may stand in: `review`, never counted
    # as a test pass)
    resolved: bool | None
    patch_applied: bool
    empty_patch: bool = False
    fail_to_pass: dict[str, bool] = {}
    pass_to_pass: dict[str, bool] = {}
    errors: list[str] = []  # "code doesn't load" lines from the test run (SyntaxError, ...)
    review: str | None = None  # human review (Milestone 8): "approved" / "rejected"
    review_comments: str = ""

    @property
    def key(self) -> JobKey:
        return (self.instance_id, self.trial)


def job_paths(run_dir: Path, instance_id: str, trial: int, attempt: int = 0) -> tuple[Path, Path]:
    """(trajectory path, patch path) for one task-trial (and workflow attempt)."""
    stem = f"{trial}" if attempt == 0 else f"{trial}.attempt{attempt}"
    base = run_dir / instance_id
    return base / f"{stem}.jsonl", base / f"{stem}.patch"


def append_jsonl(path: Path, row: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(row.model_dump_json() + "\n")


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.is_file():
        return []
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line]


def _last_per_key[R: (ResultRow, GradeRow)](rows: list[R]) -> dict[JobKey, R]:
    return {row.key: row for row in rows}  # later rows overwrite earlier ones


def load_rows(run_dir: Path) -> list[ResultRow]:
    """All task-trials of a run, latest row per job, with `resolved` filled from grades."""
    rows = _last_per_key(read_jsonl(run_dir / RESULTS_FILE, ResultRow))
    grades = _last_per_key(read_jsonl(run_dir / GRADES_FILE, GradeRow))
    merged = []
    for key, row in rows.items():
        grade = grades.get(key)
        if grade and grade.attempt == row.attempt:  # a grade of an older attempt doesn't count
            row = row.model_copy(update={"resolved": grade.resolved, "review": grade.review})
        merged.append(row)
    return sorted(merged, key=lambda r: (r.trial, r.instance_id))


def load_grades(run_dir: Path) -> dict[JobKey, GradeRow]:
    return _last_per_key(read_jsonl(run_dir / GRADES_FILE, GradeRow))


def completed_jobs(run_dir: Path, *, include_env_errors: bool) -> set[JobKey]:
    """Jobs that already have a result. Jobs lost to infra count only if asked to."""
    rows = _last_per_key(read_jsonl(run_dir / RESULTS_FILE, ResultRow)).values()
    return {r.key for r in rows if include_env_errors or r.failure_category != ENV_ERROR}


class RunConfigMismatch(Exception):
    pass


def ensure_run_config(run_dir: Path, config: ExperimentConfig) -> None:
    """First run: save the config. Resume: refuse if anything that affects results changed."""
    path = run_dir / CONFIG_FILE
    current = config.model_dump(mode="json")
    if not path.is_file():
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(current, sort_keys=False))
        return
    saved = yaml.safe_load(path.read_text())
    changed = sorted(
        k
        for k in set(saved) | set(current)
        if k not in RESUMABLE_FIELDS and saved.get(k) != current.get(k)
    )
    if changed:
        raise RunConfigMismatch(
            f"{run_dir} was started with a different config (changed: {', '.join(changed)}). "
            "Use a new --run-id for a different experiment."
        )


def memory_cutoff(run_dir: Path) -> datetime:
    """When this run started using memory, fixed on first call. A resumed run keeps the same
    cutoff, so memories written while it was running (or paused) are never visible to it."""
    path = run_dir / MEMORY_CUTOFF_FILE
    if path.is_file():
        return datetime.fromisoformat(path.read_text().strip())
    now = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(now.isoformat() + "\n")
    return now
