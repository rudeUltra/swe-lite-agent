"""Build everything a human reads after a run, from the files on disk:

    results/<run_id>/failures.jsonl           one tag per failed task-trial
    results/<run_id>/report.md                summary + failure breakdown (for the README)
    results/<run_id>/site/index.html          run page: metrics, breakdown chart, task matrix
    results/<run_id>/site/t/<task>__<n>.html  one page per trajectory

Static HTML (Jinja2, autoescaped): no server, no JavaScript, opens from disk.
Rebuilding is cheap and safe, e.g. after editing overrides.yaml.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel

from agent.trajectory import describe_tool_call, read_trajectory
from analysis.failure_tags import (
    CATEGORIES,
    DESCRIPTIONS,
    FAILURES_FILE,
    FailureTag,
    breakdown,
    load_overrides,
    render_failures_markdown,
    tag_failures,
)
from analysis.summary import RunSummary, render_markdown, summarize
from runner.results import ENV_ERROR, GradeRow, ResultRow, load_grades, load_rows
from tasks.models import Task

TEMPLATES = Path(__file__).parent / "viewer" / "templates"
LONG_OUTPUT_LINES = 12  # outputs longer than this start collapsed


@dataclass
class CallView:
    command: str
    output: str
    is_error: bool
    latency_s: float
    collapsed: bool


@dataclass
class StepView:
    n: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    attempts: int
    text: str | None
    calls: list[CallView] = field(default_factory=list)
    note: str | None = None


@dataclass
class TrajectoryView:
    system_prompt: str
    issue: str
    steps: list[StepView]
    end: dict[str, Any]


class BuiltReport(BaseModel):
    markdown: str
    index_html: Path
    tags: list[FailureTag]


def page_name(instance_id: str, trial: int) -> str:
    return f"{instance_id}__{trial}.html"


def parse_trajectory(events: list[dict[str, Any]]) -> TrajectoryView:
    """Group trajectory events into steps for display."""
    start = next(e for e in events if e["type"] == "run_start")
    messages = {m["role"]: m["content"] for m in start["messages"]}
    steps: list[StepView] = []
    end: dict[str, Any] = {}
    for ev in events:
        if ev["type"] == "llm_call":
            steps.append(
                StepView(
                    n=ev["step"],
                    input_tokens=ev["input_tokens"],
                    output_tokens=ev["output_tokens"],
                    cost_usd=ev["cost_usd"],
                    latency_s=ev["latency_s"],
                    attempts=ev.get("attempts", 1),
                    text=ev["message"].get("content"),
                )
            )
        elif ev["type"] == "tool_call" and steps:
            steps[-1].calls.append(
                CallView(
                    command=describe_tool_call(ev["tool"], ev["arguments"]),
                    output=ev["output"],
                    is_error=ev["is_error"],
                    latency_s=ev["latency_s"],
                    collapsed=ev["output"].count("\n") >= LONG_OUTPUT_LINES,
                )
            )
        elif ev["type"] == "note" and steps:
            steps[-1].note = ev["text"]
        elif ev["type"] == "run_end":
            end = ev
    return TrajectoryView(
        system_prompt=messages.get("system", ""),
        issue=messages.get("user", ""),
        steps=steps,
        end=end,
    )


def diff_lines(patch: str) -> list[tuple[str, str]]:
    """(css class, line) pairs for a colored unified diff."""
    out = []
    for line in patch.splitlines():
        if line.startswith(("diff --git", "index ", "+++", "---", "new file", "deleted file")):
            kind = "meta"
        elif line.startswith("@@"):
            kind = "hunk"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        else:
            kind = "ctx"
        out.append((kind, line))
    return out


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=True,  # trajectories contain arbitrary code/HTML: always render as text
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(diff_lines=diff_lines, descriptions=DESCRIPTIONS, page_name=page_name)
    return env


def build_report(run_dir: Path, tasks: dict[str, Task]) -> BuiltReport:
    rows = load_rows(run_dir)
    grades = load_grades(run_dir)
    summary = summarize(rows)
    gold = {iid: t.gold_patch for iid, t in tasks.items()}
    tags = tag_failures(rows, grades, gold, load_overrides(run_dir))

    (run_dir / FAILURES_FILE).write_text("".join(t.model_dump_json() + "\n" for t in tags))
    markdown = render_markdown(summary) + "\n" + render_failures_markdown(tags)
    (run_dir / "report.md").write_text(markdown)

    site = run_dir / "site"
    (site / "t").mkdir(parents=True, exist_ok=True)
    env = _environment()
    tag_by_key = {t.key: t for t in tags}

    pages: set[tuple[str, int]] = set()
    for row in rows:
        if _write_trajectory_page(env, site, row, grades.get(row.key), tag_by_key, gold):
            pages.add(row.key)

    index = site / "index.html"
    index.write_text(_render_index(env, summary, rows, tags, tag_by_key, pages))
    return BuiltReport(markdown=markdown, index_html=index, tags=tags)


def _write_trajectory_page(
    env: Environment,
    site: Path,
    row: ResultRow,
    grade: GradeRow | None,
    tag_by_key: dict[tuple[str, int], FailureTag],
    gold: dict[str, str],
) -> bool:
    trajectory = Path(row.trajectory_path)
    if not trajectory.is_file():  # e.g. env_error: only set-aside attempts exist
        return False
    view = parse_trajectory(read_trajectory(trajectory))
    patch_file = Path(row.patch_path)
    html = env.get_template("trajectory.html.j2").render(
        row=row,
        grade=grade,
        tag=tag_by_key.get(row.key),
        view=view,
        patch=patch_file.read_text() if patch_file.is_file() else "",
        gold_patch=gold.get(row.instance_id, ""),
    )
    (site / "t" / page_name(row.instance_id, row.trial)).write_text(html)
    return True


def _render_index(
    env: Environment,
    summary: RunSummary,
    rows: list[ResultRow],
    tags: list[FailureTag],
    tag_by_key: dict[tuple[str, int], FailureTag],
    pages: set[tuple[str, int]],
) -> str:
    counts = breakdown(tags)
    total = sum(counts.values())
    biggest = max(counts, key=lambda c: counts[c]) if total else None
    by_key = {r.key: r for r in rows}
    matrix = []
    for instance_id in summary.per_task:
        cells = []
        for trial in range(summary.n_trials):
            row = by_key.get((instance_id, trial))
            tag = tag_by_key.get((instance_id, trial))
            if row is None:
                status = "missing"
            elif row.failure_category == ENV_ERROR:
                status = "excluded"
            elif row.resolved is None:
                status = "ungraded"
            else:
                status = "resolved" if row.resolved else "failed"
            cells.append(
                {
                    "status": status,
                    "category": tag.category if tag else None,
                    "href": f"t/{page_name(instance_id, trial)}"
                    if (instance_id, trial) in pages
                    else None,
                }
            )
        matrix.append((instance_id, cells))
    overridden = [t for t in tags if t.overridden]
    return env.get_template("index.html.j2").render(
        s=summary,
        counts=counts,
        total=total,
        biggest=biggest,
        max_count=max(counts.values(), default=0) or 1,
        categories=[c for c in CATEGORIES if c != "env_error"],
        matrix=matrix,
        tags=sorted(tags, key=lambda t: (t.category, t.instance_id, t.trial)),
        n_overridden=len(overridden),
        n_rule_wrong=sum(t.rule_category != t.category for t in overridden),
    )
