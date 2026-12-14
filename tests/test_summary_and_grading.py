"""Report math and the grading phase (fake grader: no Docker)."""

from pathlib import Path

import pytest

from analysis.summary import render_markdown, summarize
from grading.batch_grade import grade_run
from grading.custom_grade import GradeResult
from runner.results import ENV_ERROR, GRADES_FILE, RESULTS_FILE, ResultRow, append_jsonl, load_rows
from tasks.models import Task


def row(task: str, trial: int, resolved: bool | None = None, **kw: object) -> ResultRow:
    fields: dict[str, object] = {
        "run_id": "r",
        "config": "c",
        "instance_id": task,
        "trial": trial,
        "model": "m",
        "resolved": resolved,
        "cost_usd": 0.01,
        "steps": 10,
        "input_tokens": 1,
        "output_tokens": 1,
        "wall_time_s": 20.0,
        "exit_reason": "done",
        "trajectory_path": "t",
        "patch_path": "p",
    }
    fields.update(kw)
    return ResultRow.model_validate(fields)


# --- summary ---------------------------------------------------------------------------


def test_resolve_rate_is_mean_and_std_across_trials() -> None:
    rows = [
        # trial 0: 2/2   trial 1: 1/2   trial 2: 0/2
        row("a", 0, True), row("b", 0, True),
        row("a", 1, True), row("b", 1, False),
        row("a", 2, False), row("b", 2, False),
    ]  # fmt: skip
    s = summarize(rows)
    assert s.per_trial_resolve_rate == [1.0, 0.5, 0.0]
    assert s.resolve_rate_mean == pytest.approx(0.5)
    assert s.resolve_rate_std == pytest.approx(0.5)  # sample std of [1, .5, 0]
    assert s.per_task == {"a": [True, True, False], "b": [True, False, False]}
    assert (s.tasks_solved_every_trial, s.tasks_solved_some_trials, s.tasks_never_solved) == (
        0,
        2,
        0,
    )


def test_env_errors_and_ungraded_are_excluded_from_rates() -> None:
    rows = [
        row("a", 0, True),
        row("b", 0, None, failure_category=ENV_ERROR, cost_usd=0.0, discarded_cost_usd=0.05),
        row("c", 0, None),  # not graded yet
    ]
    s = summarize(rows)
    assert s.per_trial_resolve_rate == [1.0]  # 1/1, not 1/3
    assert (s.n_excluded, s.n_ungraded) == (1, 1)
    assert s.per_task["b"] == [None]
    assert s.total_cost_usd == pytest.approx(0.01 + 0.0 + 0.05 + 0.01)
    assert s.resolve_rate_std == 0.0  # single trial


def test_markdown_report_renders() -> None:
    md = render_markdown(summarize([row("a", 0, True), row("a", 1, False)]))
    assert "**50.0% ± 70.7%**" in md
    assert "| a | ✅ | ❌ | 1/2 |" in md


# --- grading phase ------------------------------------------------------------------------


def task(name: str) -> Task:
    return Task(
        instance_id=name,
        repo="r",
        base_commit="b",
        problem_statement="p",
        image="i",
        source="dummy",
        fail_to_pass=["t::f"],
        pass_to_pass=["t::p"],
    )


def test_grade_run_grades_once_and_skips_env_errors(tmp_path: Path) -> None:
    patch = tmp_path / "x.patch"
    patch.write_text("diff --git a/x b/x\n")
    empty = tmp_path / "empty.patch"
    empty.write_text("")
    for r in [
        row("a", 0, patch_path=str(patch)),
        row("b", 0, patch_path=str(empty)),
        row("c", 0, patch_path=str(empty), failure_category=ENV_ERROR),
    ]:
        append_jsonl(tmp_path / RESULTS_FILE, r)

    calls: list[str] = []

    def fake_grade(t: Task, p: str) -> GradeResult:
        calls.append(t.instance_id)
        return GradeResult(
            instance_id=t.instance_id,
            resolved=True,
            patch_applied=True,
            fail_to_pass={"t::f": True},
            pass_to_pass={"t::p": True},
            log="",
        )

    tasks = {n: task(n) for n in "abc"}
    graded = grade_run(tmp_path, tasks, grade_fn=fake_grade)
    assert calls == ["a"]  # empty patch needs no container; env_error is not graded
    assert {g.instance_id: g.resolved for g in graded} == {"a": True, "b": False}
    assert next(g for g in graded if g.instance_id == "b").empty_patch

    rows = {r.instance_id: r.resolved for r in load_rows(tmp_path)}
    assert rows == {"a": True, "b": False, "c": None}

    assert grade_run(tmp_path, tasks, grade_fn=fake_grade) == []  # resumable: nothing left
    assert len((tmp_path / GRADES_FILE).read_text().splitlines()) == 2
