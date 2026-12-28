"""What the web UI talks to: start / review / resume workflows and read their state.

One server process owns ONE Postgres checkpointer and runs each task's workflow as a
background asyncio task. Everything shown in the UI is read back from the checkpoints
(plus results files), so the UI survives a server restart: a task that was running when the
server died shows up as "stopped" with a Resume button.
"""

import asyncio
import contextlib
from pathlib import Path
from typing import Any, Literal

import yaml
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from pydantic import BaseModel

from agent.config import ExperimentConfig, load_config
from agent.llm import LLMClient
from analysis.report import build_report, page_name
from runner.results import ensure_run_config
from runner.solve import make_llm
from tasks.dummy_loader import read_spec
from tasks.fresh_intake import FRESH_ROOT, create_fresh_task, load_fresh_task, load_fresh_tasks
from workflow.console import describe_update
from workflow.graph import RunState, build_graph, thread_config
from workflow.nodes import TRIAL, LiveDeps
from workflow.runtime import config_of_run, drive, pending_review, read_only_graph

TaskStatus = Literal[
    "running", "needs_review", "resolved", "approved", "unverified", "gave_up", "stopped", "error"
]


class TimelineItem(BaseModel):
    node: str
    text: str
    tone: str


class TaskSummary(BaseModel):
    thread_id: str
    title: str
    status: TaskStatus
    current_node: str | None  # what is running / waiting right now
    attempts: int
    cost_usd: float
    run_id: str
    updated_at: str | None


class TaskDetail(TaskSummary):
    issue: str
    verifiable: bool | None
    timeline: list[TimelineItem]
    patch: str
    explanation: str
    review: str | None
    review_comments: str
    memory_note: str
    review_request: dict[str, Any] | None
    error: str | None
    can_resume: bool


class _LiveRun:
    def __init__(self) -> None:
        self.task: asyncio.Task[None] | None = None
        self.error: str | None = None
        self.start_values: dict[str, Any] = {}  # shown until the first checkpoint exists

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()


def _title(issue: str) -> str:
    return next((line.strip() for line in issue.splitlines() if line.strip()), "(no title)")


class Backend:
    def __init__(
        self,
        saver: AsyncPostgresSaver,
        results_dir: Path,
        configs_dir: Path,
        fresh_root: Path = FRESH_ROOT,
    ) -> None:
        self.saver = saver
        self.results_dir = results_dir
        self.configs_dir = configs_dir
        self.fresh_root = fresh_root
        self._live: dict[str, _LiveRun] = {}
        self._llms: dict[str, LLMClient] = {}  # one client per config: one shared rate limit
        self._reader = read_only_graph(saver)

    # --- configs ---------------------------------------------------------------------

    def configs(self) -> list[str]:
        """Configs meant for real use: user, dev, and any config with `dataset: fresh`
        (the benchmark ladder configs would work too, but only clutter the menu)."""
        names = []
        for path in sorted(self.configs_dir.glob("*.yaml")):
            data = yaml.safe_load(path.read_text()) or {}
            if path.stem in {"user", "dev"} or data.get("dataset") == "fresh":
                names.append(path.stem)
        return sorted(names, key=lambda n: (n != "user", n != "dev", n))

    def _config(self, name: str) -> ExperimentConfig:
        path = self.configs_dir / f"{name}.yaml"
        if name not in self.configs() or not path.is_file():
            raise ValueError(f"unknown config {name!r}")
        return load_config(path).model_copy(update={"dataset": "fresh", "trials": 1})

    def _deps(self, cfg: ExperimentConfig, run_dir: Path) -> LiveDeps:
        llm = self._llms.setdefault(cfg.name, make_llm(cfg))
        return LiveDeps(cfg, run_dir, run_dir.name, llm=llm)

    # --- actions ---------------------------------------------------------------------

    def start(self, issue: str, config: str, code_dir: Path, tests: Path | None) -> str:
        cfg = self._config(config)
        run_dir = self.results_dir / f"fresh-{cfg.name}"
        ensure_run_config(run_dir, cfg)
        task_dir = create_fresh_task(code_dir, issue, tests, root=self.fresh_root)
        thread_id = read_spec(task_dir).instance_id
        state: RunState = {
            "task_dir": str(task_dir), "instance_id": thread_id, "run_dir": str(run_dir)
        }  # fmt: skip
        self._launch(thread_id, cfg, run_dir, state)
        self._live[thread_id].start_values = dict(state)
        return thread_id

    async def review(self, thread_id: str, approved: bool, comments: str) -> None:
        snapshot = await self._reader.aget_state(thread_config(thread_id))
        if pending_review(snapshot) is None or self._is_running(thread_id):
            raise ValueError("this task is not waiting for a review")
        run_dir = Path(snapshot.values["run_dir"])
        decision = Command(resume={"approved": approved, "comments": comments})
        self._launch(thread_id, config_of_run(run_dir), run_dir, decision)

    async def resume(self, thread_id: str) -> None:
        detail = await self.get_task(thread_id)
        if not detail.can_resume:
            raise ValueError("this task cannot be resumed")
        run_dir = self.results_dir / detail.run_id
        self._launch(thread_id, config_of_run(run_dir), run_dir, None)

    def _launch(
        self, thread_id: str, cfg: ExperimentConfig, run_dir: Path, graph_input: Any
    ) -> None:
        if self._is_running(thread_id):
            raise ValueError("this task is already running")
        live = self._live.setdefault(thread_id, _LiveRun())
        live.error = None
        graph = build_graph(self._deps(cfg, run_dir), self.saver)

        async def run() -> None:
            try:
                await drive(graph, graph_input, thread_id)
            except Exception as e:  # shown in the UI; the checkpoint allows a resume
                live.error = f"{type(e).__name__}: {e}"

        live.task = asyncio.create_task(run(), name=f"workflow:{thread_id}")

    def _is_running(self, thread_id: str) -> bool:
        live = self._live.get(thread_id)
        return live is not None and live.running

    async def shutdown(self) -> None:
        for live in self._live.values():
            if live.task and not live.task.done():
                live.task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await live.task

    # --- reading ---------------------------------------------------------------------

    async def thread_ids(self) -> list[str]:
        """Workflow threads, most recently updated first (only user tasks)."""
        ids: list[str] = []
        async for checkpoint in self.saver.alist(None):
            tid = str(checkpoint.config.get("configurable", {}).get("thread_id", ""))
            if tid.startswith("fresh__") and tid not in ids:
                ids.append(tid)
        return ids

    async def list_tasks(self) -> list[TaskSummary]:
        tasks = []
        for tid in await self.thread_ids():  # ids first: alist holds the connection lock
            detail = await self.get_task(tid)
            tasks.append(TaskSummary.model_validate(detail.model_dump()))
        return tasks

    async def get_task(self, thread_id: str) -> TaskDetail:
        snapshot = await self._reader.aget_state(thread_config(thread_id))
        values: dict[str, Any] = dict(snapshot.values or {})
        live = self._live.get(thread_id)
        if not values and live is not None:  # just started: no checkpoint written yet
            values = dict(live.start_values)
        if not values:
            raise KeyError(thread_id)
        running = live is not None and live.running
        review_request = None if running else pending_review(snapshot)
        status: TaskStatus
        if running:
            status = "running"
        elif review_request is not None:
            status = "needs_review"
        elif values.get("status"):
            status = values["status"]
        elif live is not None and live.error:
            status = "error"
        else:
            status = "stopped"  # e.g. the server stopped while it was running
        issue = ""
        if values.get("task_dir") and Path(values["task_dir"]).is_dir():
            issue = load_fresh_task(Path(values["task_dir"])).problem_statement
        timeline = [
            TimelineItem(node=event.get("node", "?"), text=text, tone=tone)
            for event in values.get("history", [])
            for text, tone in describe_update(event.get("node", "?"), {"history": [event]})
        ]
        return TaskDetail(
            thread_id=thread_id,
            title=_title(issue),
            status=status,
            current_node=snapshot.next[0] if snapshot.next else None,
            attempts=values.get("attempts", 0),
            cost_usd=values.get("cost_usd", 0.0),
            run_id=Path(values.get("run_dir", "")).name,
            updated_at=snapshot.created_at,
            issue=issue,
            verifiable=values.get("verifiable"),
            timeline=timeline,
            patch=values.get("patch", ""),
            explanation=values.get("explanation", ""),
            review=values.get("review"),
            review_comments=values.get("review_comments", ""),
            memory_note=values.get("memory_note", ""),
            review_request=review_request,
            error=live.error if live else None,
            can_resume=status in {"stopped", "error"},
        )

    async def trajectory_page(self, thread_id: str) -> str:
        """Build the static report for the task's run; return the trajectory page path."""
        detail = await self.get_task(thread_id)
        run_dir = self.results_dir / detail.run_id
        tasks = {t.instance_id: t for t in load_fresh_tasks(self.fresh_root)}
        await asyncio.to_thread(build_report, run_dir, tasks)
        return f"{detail.run_id}/site/t/{page_name(thread_id, TRIAL)}"
