"""Running the workflow: Postgres checkpointer, streaming progress, paused reviews.

    async with open_checkpointer(config) as saver:
        graph = build_graph(LiveDeps(...), saver)
        snapshot = await drive(graph, {"task_dir": ...}, thread_id, on_update=print)
        if pending_review(snapshot): ...   # paused: answer now, or later via scripts/review.py

Resuming is the same call with `Command(resume={...})` (answer a review) or `None` (continue
after a crash): LangGraph loads the thread's last checkpoint from Postgres.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg
import yaml
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from agent.config import ExperimentConfig, resolve_setting
from rag.store import DEFAULT_DB_URL
from runner.results import CONFIG_FILE
from tasks.models import Task
from workflow.graph import ProbeInfo, RunState, SolveOutcome, VerifyOutcome, build_graph
from workflow.graph import thread_config as thread_config

Graph = CompiledStateGraph[RunState, None, RunState, RunState]
OnUpdate = Callable[[str, dict[str, Any]], None]  # (node name, its state update)


class CheckpointUnavailable(RuntimeError):
    pass


def database_url(config: ExperimentConfig | None) -> str:
    env = config.memory.db_url_env if config and config.memory else "MEMORY_DB_URL"
    return resolve_setting(env, DEFAULT_DB_URL)


@asynccontextmanager
async def open_checkpointer(config: ExperimentConfig | None) -> AsyncIterator[AsyncPostgresSaver]:
    """Checkpoints live in the same Postgres as memory (their own tables, made by setup())."""
    try:
        async with AsyncPostgresSaver.from_conn_string(database_url(config)) as saver:
            await saver.setup()
            yield saver
    except psycopg.OperationalError as e:
        raise CheckpointUnavailable(
            f"cannot reach the workflow database ({e.__class__.__name__}). "
            "Start it with: docker compose up -d"
        ) from e


async def drive(
    graph: Graph,
    graph_input: RunState | Command | None,
    thread_id: str,
    on_update: OnUpdate | None = None,
) -> StateSnapshot:
    """Run until the graph ends or pauses; report each finished node. Returns the snapshot."""
    async for chunk in graph.astream(graph_input, thread_config(thread_id), stream_mode="updates"):
        for node, update in chunk.items():
            if node != "__interrupt__" and on_update is not None:
                on_update(node, dict(update or {}))
    return await graph.aget_state(thread_config(thread_id))


def pending_review(snapshot: StateSnapshot) -> dict[str, Any] | None:
    """The review payload if this thread is paused at human_review."""
    for item in snapshot.interrupts:
        if isinstance(item.value, dict):
            return item.value
    return None


def is_finished(snapshot: StateSnapshot) -> bool:
    return not snapshot.next and bool(snapshot.values.get("status"))


def config_of_run(run_dir: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load((run_dir / CONFIG_FILE).read_text()))


class _NoDeps:
    """For reading thread state only: running any node is a bug."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    @staticmethod
    def _fail() -> RuntimeError:
        return RuntimeError("read-only workflow graph: nodes must not run")

    def prepare(self, task_dir: Path) -> ProbeInfo:
        raise self._fail()

    async def solve(
        self, task: Task, attempt: int, feedback: str | None, start_patch: str, earlier_cost: float
    ) -> SolveOutcome:
        raise self._fail()

    async def verify(self, task: Task, attempt: int, patch: str) -> VerifyOutcome:
        raise self._fail()

    async def explain(self, task: Task, patch: str, tests_passed: bool) -> tuple[str, float]:
        raise self._fail()

    def record_review(
        self, task: Task, attempt: int, approved: bool, comments: str, tests_passed: bool | None
    ) -> None:
        raise self._fail()

    async def remember(
        self, task: Task, attempt: int, patch: str, tests_passed: bool | None, review: str | None
    ) -> tuple[str, float]:
        raise self._fail()


def read_only_graph(saver: AsyncPostgresSaver) -> Graph:
    return build_graph(_NoDeps(ExperimentConfig(name="read-only", model="none")), saver)


async def paused_threads(saver: AsyncPostgresSaver) -> list[tuple[str, dict[str, Any]]]:
    """(thread_id, review payload) for every thread waiting for a human."""
    # Collect the ids first: the saver holds its connection lock while alist() iterates, so
    # reading a state inside the loop would wait on that lock forever (deadlock).
    thread_ids: list[str] = []
    async for checkpoint in saver.alist(None):
        thread_id = str(checkpoint.config.get("configurable", {}).get("thread_id", ""))
        if thread_id not in thread_ids:
            thread_ids.append(thread_id)
    graph = read_only_graph(saver)
    paused = []
    for thread_id in thread_ids:
        payload = pending_review(await graph.aget_state(thread_config(thread_id)))
        if payload is not None:
            paused.append((thread_id, payload))
    return sorted(paused)


def render_review(payload: dict[str, Any], task: Task | None = None) -> str:
    """What a reviewer sees: the issue, the AI's explanation, and the full diff."""
    tests = {True: "PASS", None: "none could verify it", False: "FAIL"}[payload.get("tests_passed")]
    parts = [
        f"Review: {payload.get('instance_id', '?')}   attempt {payload.get('attempt', '?')}   "
        f"tests: {tests}   cost so far: ${payload.get('cost_usd', 0.0):.4f}",
    ]
    if task is not None:
        parts += ["", "── issue " + "─" * 60, task.problem_statement.strip()]
    parts += [
        "",
        "── AI explanation (written from the diff) " + "─" * 27,
        payload.get("explanation", "").strip() or "(none)",
        "",
        "── diff " + "─" * 61,
        payload.get("patch", "").rstrip() or "(no changes)",
    ]
    return "\n".join(parts)
