"""Real-use workflow (Milestone 8): a LangGraph state machine AROUND the unchanged agent loop.

    START → prepare → solve → verify ─ tests pass ───────────────────────→ remember → END
                        ▲       ├─ tests fail, attempts left ─┐ (failing-test output = feedback)
                        │       ├─ tests fail, no attempts left ─────────→ give_up  → END
                        │       └─ no tests ─→ explain → human_review ─ approve ─→ remember
                        │                                   │
                        └───────── reject + comments ───────┘   (no attempts left → give_up)

LangGraph is the process manager (steps, branches, retries, a pause, persistence); the agent
loop stays the brain inside `solve`. Every node returns a partial state update; the
checkpointer saves the state after each node, so a crashed run resumes from the last
finished node and a paused review survives the process exiting.

Nodes never touch Docker, the LLM or files directly: they call a WorkflowDeps object
(workflow/nodes.py has the real one; tests pass fakes). Benchmark runs never use this graph:
retries and human review would change what is being measured.
"""

import asyncio
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from agent.config import ExperimentConfig
from tasks.fresh_intake import load_fresh_task
from tasks.models import Task

Status = Literal["resolved", "approved", "unverified", "gave_up"]


class RunState(TypedDict, total=False):
    task_dir: str  # tasks/fresh/<id>: the task is re-loaded from disk, not kept in state
    instance_id: str
    run_dir: str  # results/<run_id>: its config.yaml rebuilds the deps when resuming elsewhere
    verifiable: bool  # some hidden test fails at base, so the fix can be checked
    attempts: int  # solve attempts made so far
    patch: str  # the latest attempt's full diff vs base (cumulative across attempts)
    tests_passed: bool | None  # None = no test could check it
    feedback: str  # what the NEXT attempt must fix (test output or reviewer comments)
    explanation: str  # for the human reviewer, written from the diff
    review: str | None  # "approved" / "rejected"
    review_comments: str
    memory_note: str  # what was remembered
    status: Status  # final outcome
    cost_usd: float  # all LLM spend so far (agent attempts + explanation + memory note)
    history: Annotated[list[dict[str, Any]], operator.add]  # reducer: appended, never replaced


class ProbeInfo(BaseModel):
    verifiable: bool
    fail_to_pass: int
    pass_to_pass: int
    notes: list[str] = []  # warnings for the user (uncollectable tests, ...)


class SolveOutcome(BaseModel):
    patch: str
    cost_usd: float
    steps: int
    exit_reason: str


class VerifyOutcome(BaseModel):
    passed: bool
    details: str  # short summary of what failed (empty when passed)


class WorkflowDeps(Protocol):
    config: ExperimentConfig

    def prepare(self, task_dir: Path) -> ProbeInfo: ...

    async def solve(
        self, task: Task, attempt: int, feedback: str | None, start_patch: str, earlier_cost: float
    ) -> SolveOutcome: ...

    async def verify(self, task: Task, attempt: int, patch: str) -> VerifyOutcome: ...

    async def explain(self, task: Task, patch: str, tests_passed: bool) -> tuple[str, float]: ...

    def record_review(
        self, task: Task, attempt: int, approved: bool, comments: str, tests_passed: bool | None
    ) -> None: ...

    async def remember(
        self, task: Task, attempt: int, patch: str, tests_passed: bool | None, review: str | None
    ) -> tuple[str, float]: ...


# --- feedback for the next attempt --------------------------------------------------------


def failing_tests_feedback(details: str) -> str:
    return (
        "<previous_attempt>\nA previous attempt already changed the code (those changes are "
        "applied in the repository now: run `git diff` to see them), but the project's tests "
        f"still fail:\n\n{details.strip()}\n\nContinue from here and fix what is still wrong."
        "\n</previous_attempt>"
    )


def review_rejected_feedback(comments: str) -> str:
    return (
        "<previous_attempt>\nA previous attempt already changed the code (those changes are "
        "applied in the repository now: run `git diff` to see them), but a human reviewer "
        f"rejected it with these comments:\n\n{comments.strip() or '(no comments given)'}\n\n"
        "Continue from here and address the comments.\n</previous_attempt>"
    )


# --- graph ------------------------------------------------------------------------------


def build_graph(
    deps: WorkflowDeps, checkpointer: BaseCheckpointSaver | None
) -> CompiledStateGraph[RunState, None, RunState, RunState]:
    cfg = deps.config

    def task_of(state: RunState) -> Task:
        return load_fresh_task(Path(state.get("task_dir", "")))

    async def prepare(state: RunState) -> RunState:
        probe = await asyncio.to_thread(deps.prepare, Path(state.get("task_dir", "")))
        event = {"node": "prepare", **probe.model_dump()}
        return {"verifiable": probe.verifiable, "attempts": 0, "cost_usd": 0.0, "history": [event]}

    async def solve(state: RunState) -> RunState:
        attempt = state.get("attempts", 0)
        out = await deps.solve(
            task_of(state),
            attempt,
            state.get("feedback") or None,
            state.get("patch", ""),
            state.get("cost_usd", 0.0),
        )
        event = {"node": "solve", "attempt": attempt, **out.model_dump(exclude={"patch"})}
        return {
            "attempts": attempt + 1,
            "patch": out.patch,
            "feedback": "",
            "tests_passed": None,
            "cost_usd": state.get("cost_usd", 0.0) + out.cost_usd,
            "history": [event],
        }

    async def verify(state: RunState) -> RunState:
        if not state.get("verifiable"):
            return {"tests_passed": None, "history": [{"node": "verify", "skipped": "no tests"}]}
        attempt = state.get("attempts", 0) - 1
        out = await deps.verify(task_of(state), attempt, state.get("patch", ""))
        return {
            "tests_passed": out.passed,
            "feedback": "" if out.passed else failing_tests_feedback(out.details),
            "history": [{"node": "verify", "attempt": attempt, "passed": out.passed}],
        }

    def after_verify(state: RunState) -> str:
        passed = state.get("tests_passed")
        if passed is None:  # nothing can check the fix: a human must, unless review is off
            return "finish_unverified" if cfg.review == "never" else "explain"
        if passed:
            return "explain" if cfg.review == "always" else "remember"
        return "solve" if state.get("attempts", 0) < cfg.max_attempts else "give_up"

    async def explain(state: RunState) -> RunState:
        text, cost = await deps.explain(
            task_of(state), state.get("patch", ""), bool(state.get("tests_passed"))
        )
        return {
            "explanation": text,
            "cost_usd": state.get("cost_usd", 0.0) + cost,
            "history": [{"node": "explain"}],
        }

    def human_review(state: RunState) -> RunState:
        # interrupt() pauses here: the state is checkpointed and the caller gets the payload.
        # On resume this node runs AGAIN from the top and interrupt() returns the answer,
        # so nothing with side effects may happen before it.
        decision = interrupt(
            {
                "instance_id": state.get("instance_id", ""),
                "attempt": state.get("attempts", 0),
                "tests_passed": state.get("tests_passed"),
                "explanation": state.get("explanation", ""),
                "patch": state.get("patch", ""),
                "cost_usd": state.get("cost_usd", 0.0),
            }
        )
        approved = bool(decision.get("approved"))
        comments = str(decision.get("comments") or "")
        deps.record_review(
            task_of(state),
            state.get("attempts", 0) - 1,
            approved,
            comments,
            state.get("tests_passed"),
        )
        verdict = "approved" if approved else "rejected"
        return {
            "review": verdict,
            "review_comments": comments,
            "feedback": "" if approved else review_rejected_feedback(comments),
            "history": [{"node": "human_review", "review": verdict, "comments": comments}],
        }

    def after_review(state: RunState) -> str:
        if state.get("review") == "approved":
            return "remember"
        return "solve" if state.get("attempts", 0) < cfg.max_attempts else "give_up"

    async def remember(state: RunState) -> RunState:
        note, cost = await deps.remember(
            task_of(state),
            state.get("attempts", 0) - 1,
            state.get("patch", ""),
            state.get("tests_passed"),
            state.get("review"),
        )
        status: Status = "resolved" if state.get("tests_passed") else "approved"
        return {
            "status": status,
            "memory_note": note,
            "cost_usd": state.get("cost_usd", 0.0) + cost,
            "history": [{"node": "remember", "status": status, "stored": bool(note)}],
        }

    def give_up(state: RunState) -> RunState:
        return {"status": "gave_up", "history": [{"node": "give_up"}]}

    def finish_unverified(state: RunState) -> RunState:
        return {"status": "unverified", "history": [{"node": "finish_unverified"}]}

    g = StateGraph(RunState)
    for name, fn in [
        ("prepare", prepare),
        ("solve", solve),
        ("verify", verify),
        ("explain", explain),
        ("human_review", human_review),
        ("remember", remember),
        ("give_up", give_up),
        ("finish_unverified", finish_unverified),
    ]:
        g.add_node(name, fn)  # type: ignore[call-overload]
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "solve")
    g.add_edge("solve", "verify")
    g.add_conditional_edges(
        "verify", after_verify, ["remember", "solve", "give_up", "explain", "finish_unverified"]
    )
    g.add_edge("explain", "human_review")
    g.add_conditional_edges("human_review", after_review, ["remember", "solve", "give_up"])
    for last in ["remember", "give_up", "finish_unverified"]:
        g.add_edge(last, END)
    return g.compile(checkpointer=checkpointer)


def thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}
