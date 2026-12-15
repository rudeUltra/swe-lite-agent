"""Failure tagging rules, overrides, and the HTML viewer (synthetic run folder: no Docker/API)."""

import json
from pathlib import Path

import pytest

from analysis.failure_tags import (
    CATEGORIES,
    breakdown,
    changed_files,
    classify,
    load_overrides,
    render_failures_markdown,
    tag_failures,
)
from analysis.report import build_report, diff_lines, parse_trajectory
from grading.batch_grade import broken_code_errors
from runner.results import ENV_ERROR, GRADES_FILE, RESULTS_FILE, GradeRow, ResultRow, append_jsonl
from tasks.models import Task

GOLD = (
    "diff --git a/pkg/core.py b/pkg/core.py\n"
    "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-x\n+y\n"
)
PATCH_RIGHT_FILE = GOLD.replace("+y", "+z")
PATCH_WRONG_FILE = GOLD.replace("pkg/core.py", "pkg/other.py")


def row(**kw: object) -> ResultRow:
    fields: dict[str, object] = {
        "run_id": "r", "config": "c", "instance_id": "t", "trial": 0, "model": "m",
        "resolved": False, "cost_usd": 0.01, "steps": 10, "input_tokens": 1, "output_tokens": 1,
        "wall_time_s": 1.0, "exit_reason": "done", "trajectory_path": "x", "patch_path": "x",
    }  # fmt: skip
    fields.update(kw)
    return ResultRow.model_validate(fields)


def grade(f2p: bool = False, p2p: bool = True, **kw: object) -> GradeRow:
    fields: dict[str, object] = {
        "instance_id": "t", "trial": 0, "resolved": f2p and p2p, "patch_applied": True,
        "fail_to_pass": {"tests/a.py::test_new": f2p},
        "pass_to_pass": {"tests/a.py::test_old": p2p},
    }  # fmt: skip
    fields.update(kw)
    return GradeRow.model_validate(fields)


# --- rules, one per category --------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "graded", "patch", "expected"),
    [
        (row(failure_category=ENV_ERROR, resolved=None), None, "", "env_error"),
        (row(exit_reason="budget"), grade(), PATCH_RIGHT_FILE, "out_of_budget"),
        (row(exit_reason="max_steps"), grade(), PATCH_RIGHT_FILE, "out_of_steps"),
        (row(), grade(), "", "gave_up"),
        (row(), grade(patch_applied=False), PATCH_RIGHT_FILE, "bad_edit"),
        (row(), grade(errors=["E   SyntaxError: invalid syntax"]), PATCH_RIGHT_FILE, "bad_edit"),
        (row(), grade(f2p=True, p2p=False), PATCH_RIGHT_FILE, "broke_other_tests"),
        (row(), grade(), PATCH_WRONG_FILE, "wrong_location"),
        (row(), grade(), PATCH_RIGHT_FILE, "wrong_fix"),
    ],
)
def test_each_rule(result: ResultRow, graded: GradeRow | None, patch: str, expected: str) -> None:
    verdict = classify(result, graded, patch, GOLD)
    assert verdict is not None
    assert verdict[0] == expected
    assert verdict[1]  # always says why


def test_resolved_and_ungraded_are_not_tagged() -> None:
    assert classify(row(resolved=True), grade(f2p=True), PATCH_RIGHT_FILE, GOLD) is None
    assert classify(row(resolved=None), None, PATCH_RIGHT_FILE, GOLD) is None


def test_limits_win_over_patch_based_rules() -> None:
    # hit max_steps with a patch that also breaks tests: primary cause is out_of_steps
    verdict = classify(row(exit_reason="max_steps"), grade(f2p=True, p2p=False), GOLD, GOLD)
    assert verdict is not None and verdict[0] == "out_of_steps"


def test_changed_files() -> None:
    patch = GOLD + "diff --git a/new.py b/new.py\nnew file mode 100644\n"
    assert changed_files(patch) == ["new.py", "pkg/core.py"]
    assert changed_files("") == []


def test_broken_code_errors() -> None:
    log = "\n".join(
        [
            "ok",
            'E     File "x.py", line 3',
            "E   SyntaxError: invalid syntax",
            "ERROR tests/a.py - ModuleNotFoundError: no module named q",
            "E   SyntaxError: invalid syntax",  # duplicate: reported once
        ]
    )
    assert broken_code_errors(log) == [
        "E   SyntaxError: invalid syntax",
        "ERROR tests/a.py - ModuleNotFoundError: no module named q",
    ]


# --- tagging a run, overrides, breakdown -------------------------------------------------


def test_overrides_keep_the_rule_answer(tmp_path: Path) -> None:
    patch = tmp_path / "p.patch"
    patch.write_text(PATCH_WRONG_FILE)
    (tmp_path / "overrides.yaml").write_text(
        "- instance_id: t\n  trial: 0\n  category: wrong_fix\n"
        "  note: fixed the right logic in a helper\n"
    )
    tags = tag_failures(
        [row(patch_path=str(patch))], {("t", 0): grade()}, {"t": GOLD}, load_overrides(tmp_path)
    )
    assert len(tags) == 1
    t = tags[0]
    assert (t.category, t.rule_category, t.overridden) == ("wrong_fix", "wrong_location", True)
    assert t.note == "fixed the right logic in a helper"
    assert (t.files_touched, t.gold_files) == (["pkg/other.py"], ["pkg/core.py"])


def test_breakdown_has_every_category_in_order() -> None:
    tags = tag_failures([row(failure_category=ENV_ERROR, resolved=None)], {}, {})
    counts = breakdown(tags)
    assert list(counts) == [c for c in CATEGORIES if c != "env_error"]
    assert sum(counts.values()) == 0  # env_error is not a scored failure
    assert breakdown(tags, include_env_errors=True)["env_error"] == 1
    assert "No scored failures." in render_failures_markdown(tags)


# --- viewer --------------------------------------------------------------------------------


def _write_run(run_dir: Path) -> Task:
    """A two-job run: one resolved, one failed, with HTML-looking text in the trajectory."""
    task = Task(
        instance_id="dummy__x", repo="r", base_commit="b", problem_statement="p", image="i",
        source="dummy", gold_patch=GOLD, fail_to_pass=["tests/a.py::test_new"],
        pass_to_pass=["tests/a.py::test_old"],
    )  # fmt: skip
    events = [
        {"type": "run_start", "instance_id": "dummy__x", "model": "m", "started_at": "now",
         "run_info": {}, "tools": [],
         "messages": [{"role": "system", "content": "sys"},
                      {"role": "user", "content": "<b>issue</b>"}]},
        {"type": "llm_call", "step": 1, "input_tokens": 5, "output_tokens": 2, "cost_usd": 0.001,
         "total_cost_usd": 0.001, "latency_s": 0.5, "finish_reason": "tool_calls", "attempts": 2,
         "message": {"role": "assistant", "content": "looking"}},
        {"type": "tool_call", "step": 1, "call_id": "c", "tool": "bash",
         "arguments": json.dumps({"command": "echo '<script>alert(1)</script>'"}),
         "output": "exit_code: 0\nstdout:\n<script>alert(1)</script>\n", "is_error": False,
         "latency_s": 0.1},
        {"type": "note", "step": 1, "text": "no tool call and no DONE"},
        {"type": "run_end", "exit_reason": "done", "error": None, "steps": 1, "cost_usd": 0.001,
         "input_tokens": 5, "output_tokens": 2, "wall_time_s": 1.0, "patch": PATCH_WRONG_FILE},
    ]  # fmt: skip
    for trial, (resolved, patch) in enumerate([(True, GOLD), (False, PATCH_WRONG_FILE)]):
        traj = run_dir / "dummy__x" / f"{trial}.jsonl"
        traj.parent.mkdir(parents=True, exist_ok=True)
        traj.write_text("".join(json.dumps(e) + "\n" for e in events))
        patch_path = run_dir / "dummy__x" / f"{trial}.patch"
        patch_path.write_text(patch)
        append_jsonl(
            run_dir / RESULTS_FILE,
            row(instance_id="dummy__x", trial=trial, resolved=None,
                trajectory_path=str(traj), patch_path=str(patch_path)),
        )  # fmt: skip
        append_jsonl(
            run_dir / GRADES_FILE,
            grade(instance_id="dummy__x", trial=trial, f2p=resolved, p2p=True),
        )
    return task


def test_parse_trajectory_groups_steps(tmp_path: Path) -> None:
    _write_run(tmp_path)
    from agent.trajectory import read_trajectory

    view = parse_trajectory(read_trajectory(tmp_path / "dummy__x" / "0.jsonl"))
    assert view.issue == "<b>issue</b>"
    assert len(view.steps) == 1
    step = view.steps[0]
    assert step.attempts == 2
    assert step.calls[0].command == "$ echo '<script>alert(1)</script>'"
    assert step.note == "no tool call and no DONE"
    assert view.end["exit_reason"] == "done"


def test_build_report_writes_site_and_escapes_html(tmp_path: Path) -> None:
    task = _write_run(tmp_path)
    report = build_report(tmp_path, {task.instance_id: task})

    assert [t.category for t in report.tags] == ["wrong_location"]
    assert "biggest category: **wrong_location**" in report.markdown
    assert (tmp_path / "failures.jsonl").read_text().count("\n") == 1

    index = report.index_html.read_text()
    assert "wrong_location" in index
    assert 'href="t/dummy__x__1.html"' in index

    page = (tmp_path / "site" / "t" / "dummy__x__1.html").read_text()
    assert "<script>alert(1)</script>" not in page  # never executable
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;b&gt;issue&lt;/b&gt;" in page
    assert "tests/a.py::test_new" in page  # hidden test results shown after the run


def test_diff_lines_classes() -> None:
    kinds = [k for k, _ in diff_lines(GOLD)]
    assert kinds == ["meta", "meta", "meta", "hunk", "del", "add"]
