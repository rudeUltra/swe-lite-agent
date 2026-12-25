"""The real-use workflow graph (Milestone 8), driven with fake deps: no Docker, no LLM.

Every path through the graph: pass first time, retry with test feedback, give up, human
review (approve / reject + comments / reject on the last attempt), review never / always,
and crash → resume from the last checkpoint. Plus one Postgres test: a review paused in one
"process" is answered from a brand-new graph + connection.
"""

import asyncio
import secrets
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.config import ExperimentConfig
from grading.custom_grade import GradeResult
from runner.results import (
    GRADES_FILE,
    RESULTS_FILE,
    GradeRow,
    append_jsonl,
    job_paths,
    load_rows,
)
from tasks.fresh_intake import create_fresh_task
from tasks.models import Task
from tests.test_summary_and_grading import row
from workflow.graph import (
    ProbeInfo,
    RunState,
    SolveOutcome,
    VerifyOutcome,
    build_graph,
    failing_tests_feedback,
)
from workflow.nodes import failure_details
from workflow.runtime import drive, is_finished, pending_review, render_review

PATCH_1 = "diff --git a/stats.py b/stats.py\n-a\n+b\n"
PATCH_2 = "diff --git a/stats.py b/stats.py\n-a\n+c\n"


class FakeDeps:
    def __init__(
        self,
        *,
        verifiable: bool = True,
        tests: list[bool] | None = None,
        max_attempts: int = 3,
        review: str = "unverified",
        solve_errors: int = 0,
    ) -> None:
        self.config = ExperimentConfig(
            name="wf",
            model="m",
            max_attempts=max_attempts,
            review=review,  # type: ignore[arg-type]
        )
        self.verifiable = verifiable
        self.tests = list(tests or [])
        self.solve_errors = solve_errors
        self.calls: list[tuple[str, Any]] = []

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def prepare(self, task_dir: Path) -> ProbeInfo:
        self.calls.append(("prepare", task_dir.name))
        return ProbeInfo(verifiable=self.verifiable, fail_to_pass=1, pass_to_pass=2)

    async def solve(
        self, task: Task, attempt: int, feedback: str | None, start_patch: str, earlier_cost: float
    ) -> SolveOutcome:
        if self.solve_errors:
            self.solve_errors -= 1
            raise RuntimeError("sandbox died")  # infra failure: the graph stops here
        self.calls.append(("solve", (attempt, feedback, start_patch, earlier_cost)))
        patch = [PATCH_1, PATCH_2][min(attempt, 1)]
        return SolveOutcome(patch=patch, cost_usd=0.01, steps=5, exit_reason="done")

    async def verify(self, task: Task, attempt: int, patch: str) -> VerifyOutcome:
        passed = self.tests.pop(0)
        self.calls.append(("verify", (attempt, passed)))
        return VerifyOutcome(passed=passed, details="" if passed else "FAILED test_even")

    async def explain(self, task: Task, patch: str, tests_passed: bool) -> tuple[str, float]:
        self.calls.append(("explain", tests_passed))
        return "What changed: median averages the middle pair", 0.001

    def record_review(
        self, task: Task, attempt: int, approved: bool, comments: str, tests_passed: bool | None
    ) -> None:
        self.calls.append(("record_review", (attempt, approved, comments)))

    async def remember(
        self, task: Task, attempt: int, patch: str, tests_passed: bool | None, review: str | None
    ) -> tuple[str, float]:
        self.calls.append(("remember", (attempt, tests_passed, review)))
        return "Bug: x\nRoot cause: y\nFix: z", 0.002


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    code = tmp_path / "code"
    code.mkdir()
    (code / "stats.py").write_text("def median(xs): ...\n")
    return create_fresh_task(code, "median is wrong", root=tmp_path / "fresh")


def run(deps: FakeDeps, task_dir: Path, inputs: list[Any], saver: Any = None) -> Any:
    """Feed the graph several inputs in a row (start state, Command(resume=...), None)."""

    async def go() -> Any:
        graph = build_graph(deps, saver or InMemorySaver())
        snapshot = None
        for item in inputs:
            snapshot = await drive(graph, item, "t1")
        return snapshot

    return asyncio.run(go())


def start(task_dir: Path) -> RunState:
    return {"task_dir": str(task_dir), "instance_id": "fresh__t1", "run_dir": "results/x"}


# --- tests decide -----------------------------------------------------------------------


def test_tests_pass_first_time(task_dir: Path) -> None:
    deps = FakeDeps(tests=[True])
    snap = run(deps, task_dir, [start(task_dir)])
    assert is_finished(snap)
    v = snap.values
    assert (v["status"], v["attempts"], v["tests_passed"]) == ("resolved", 1, True)
    assert deps.names() == ["prepare", "solve", "verify", "remember"]
    assert deps.calls[-1] == ("remember", (0, True, None))
    assert v["cost_usd"] == pytest.approx(0.012)
    assert [e["node"] for e in v["history"]] == ["prepare", "solve", "verify", "remember"]


def test_failed_tests_become_feedback_for_the_next_attempt(task_dir: Path) -> None:
    deps = FakeDeps(tests=[False, True])
    snap = run(deps, task_dir, [start(task_dir)])
    assert snap.values["status"] == "resolved" and snap.values["attempts"] == 2
    solves = [args for name, args in deps.calls if name == "solve"]
    assert solves[0] == (0, None, "", 0.0)
    attempt, feedback, start_patch, earlier_cost = solves[1]
    assert attempt == 1 and start_patch == PATCH_1  # continues from the first attempt
    assert feedback == failing_tests_feedback("FAILED test_even")
    assert earlier_cost == pytest.approx(0.01)


def test_gives_up_after_max_attempts(task_dir: Path) -> None:
    deps = FakeDeps(tests=[False, False], max_attempts=2)
    snap = run(deps, task_dir, [start(task_dir)])
    assert snap.values["status"] == "gave_up" and snap.values["attempts"] == 2
    assert "remember" not in deps.names()


# --- human in the loop ------------------------------------------------------------------


def test_no_tests_pauses_for_review_then_approve(task_dir: Path) -> None:
    deps = FakeDeps(verifiable=False)
    saver = InMemorySaver()
    snap = run(deps, task_dir, [start(task_dir)], saver)
    payload = pending_review(snap)
    assert payload is not None and snap.next == ("human_review",)
    assert payload["explanation"].startswith("What changed")
    assert payload["patch"] == PATCH_1 and payload["tests_passed"] is None
    assert "remember" not in deps.names()

    snap = run(deps, task_dir, [Command(resume={"approved": True})], saver)
    assert snap.values["status"] == "approved" and snap.values["review"] == "approved"
    assert deps.calls[-2:] == [
        ("record_review", (0, True, "")),
        ("remember", (0, None, "approved")),
    ]
    # the review node ran twice (pause + resume) but its side effect happened once
    assert deps.names().count("record_review") == 1


def test_reject_sends_comments_back_to_the_agent(task_dir: Path) -> None:
    deps = FakeDeps(verifiable=False)
    saver = InMemorySaver()
    run(deps, task_dir, [start(task_dir)], saver)
    snap = run(deps, task_dir, [Command(resume={"approved": False, "comments": "handle []"})],
               saver)  # fmt: skip
    assert pending_review(snap) is not None  # attempt 2 is waiting for review again
    _, feedback, start_patch, _ = [a for n, a in deps.calls if n == "solve"][1]
    assert "rejected" in feedback and "handle []" in feedback and start_patch == PATCH_1
    snap = run(deps, task_dir, [Command(resume={"approved": True})], saver)
    assert snap.values["status"] == "approved" and snap.values["attempts"] == 2


def test_reject_on_the_last_attempt_gives_up(task_dir: Path) -> None:
    deps = FakeDeps(verifiable=False, max_attempts=1)
    saver = InMemorySaver()
    run(deps, task_dir, [start(task_dir)], saver)
    snap = run(deps, task_dir, [Command(resume={"approved": False, "comments": "no"})], saver)
    assert snap.values["status"] == "gave_up"
    assert "remember" not in deps.names()


def test_review_never_ends_unverified(task_dir: Path) -> None:
    deps = FakeDeps(verifiable=False, review="never")
    snap = run(deps, task_dir, [start(task_dir)])
    assert snap.values["status"] == "unverified" and pending_review(snap) is None
    assert "explain" not in deps.names() and "remember" not in deps.names()


def test_review_always_asks_even_when_tests_pass(task_dir: Path) -> None:
    deps = FakeDeps(tests=[True], review="always")
    saver = InMemorySaver()
    snap = run(deps, task_dir, [start(task_dir)], saver)
    assert pending_review(snap) is not None and ("explain", True) in deps.calls
    snap = run(deps, task_dir, [Command(resume={"approved": True})], saver)
    assert snap.values["status"] == "resolved"  # tests passed: still a test-verified fix
    assert deps.calls[-1] == ("remember", (0, True, "approved"))


# --- crash → resume ---------------------------------------------------------------------


def test_crash_resumes_from_the_last_finished_node(task_dir: Path) -> None:
    deps = FakeDeps(tests=[True], solve_errors=1)
    saver = InMemorySaver()
    with pytest.raises(RuntimeError, match="sandbox died"):
        run(deps, task_dir, [start(task_dir)], saver)
    assert deps.names() == ["prepare"]  # prepare finished and was checkpointed
    snap = run(deps, task_dir, [None], saver)  # resume: same thread, no new input
    assert snap.values["status"] == "resolved"
    assert deps.names() == ["prepare", "solve", "verify", "remember"]  # prepare NOT re-run


@pytest.mark.postgres
def test_paused_review_survives_a_new_process(task_dir: Path) -> None:
    psycopg = pytest.importorskip("psycopg")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from rag.store import DEFAULT_DB_URL
    from workflow.runtime import paused_threads

    thread = f"test-{secrets.token_hex(4)}"

    async def go() -> None:
        deps = FakeDeps(verifiable=False)
        try:
            async with AsyncPostgresSaver.from_conn_string(DEFAULT_DB_URL) as saver:
                await saver.setup()
                await drive(build_graph(deps, saver), start(task_dir), thread)
        except psycopg.OperationalError:
            pytest.skip("workflow database not running (docker compose up -d)")
        # "another process": new connection, new graph object, only the thread id is shared
        async with AsyncPostgresSaver.from_conn_string(DEFAULT_DB_URL) as saver:
            try:
                assert thread in [t for t, _ in await paused_threads(saver)]
                graph = build_graph(deps, saver)
                snap = await drive(graph, Command(resume={"approved": True}), thread)
                assert snap.values["status"] == "approved"
                assert thread not in [t for t, _ in await paused_threads(saver)]
            finally:
                await saver.adelete_thread(thread)

    asyncio.run(go())


# --- helpers ----------------------------------------------------------------------------


def test_failure_details_summarizes_the_pytest_run() -> None:
    log = (
        "$ git apply (exit 0)\n\n$ pytest (exit 1)\n"
        "tests/test_even.py F\n=== short test summary info ===\n"
        "FAILED tests/test_even.py::test_even - assert 3 == 2.5\n=== 1 failed in 0.1s ===\n"
    )
    result = GradeResult(instance_id="x", resolved=False, patch_applied=True,
                         fail_to_pass={}, pass_to_pass={}, log=log)  # fmt: skip
    details = failure_details(result)
    assert "tests/test_even.py::test_even" in details
    unapplied = result.model_copy(update={"patch_applied": False})
    assert "could not be applied" in failure_details(unapplied)


def test_render_review_shows_issue_explanation_and_diff(task_dir: Path) -> None:
    from tasks.fresh_intake import load_fresh_task

    text = render_review(
        {"instance_id": "fresh__t1", "attempt": 1, "tests_passed": None,
         "explanation": "What changed: x", "patch": PATCH_1, "cost_usd": 0.01},
        load_fresh_task(task_dir),
    )  # fmt: skip
    assert "tests: none could verify it" in text
    assert text.index("median is wrong") < text.index("What changed") < text.index("diff --git")


def test_attempt_paths_and_latest_attempt_wins(tmp_path: Path) -> None:
    assert job_paths(tmp_path, "t", 0)[0].name == "0.jsonl"
    assert job_paths(tmp_path, "t", 0, attempt=2)[0].name == "0.attempt2.jsonl"
    append_jsonl(tmp_path / RESULTS_FILE, row("t", 0, attempt=0))
    append_jsonl(tmp_path / GRADES_FILE, GradeRow(instance_id="t", trial=0, attempt=0,
                                                  resolved=False, patch_applied=True))  # fmt: skip
    append_jsonl(tmp_path / RESULTS_FILE, row("t", 0, attempt=1))
    [latest] = load_rows(tmp_path)
    assert latest.attempt == 1 and latest.resolved is None  # attempt 0's grade doesn't count
    append_jsonl(tmp_path / GRADES_FILE, GradeRow(instance_id="t", trial=0, attempt=1,
                                                  resolved=None, patch_applied=True,
                                                  review="approved"))  # fmt: skip
    [latest] = load_rows(tmp_path)
    assert latest.review == "approved" and latest.resolved is None  # never a fake test pass
