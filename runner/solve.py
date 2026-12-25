"""Solve one task-trial: sandbox up -> agent loop -> patch -> sandbox down.

This is the unit the batch runner (Milestone 3) will run many of in parallel.
"""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.budget import Budget
from agent.config import ExperimentConfig, resolve_api_key
from agent.llm import LiteLLMClient, LLMClient
from agent.loop import AgentResult, run_agent
from env.base import EnvError, Environment
from env.docker_env import DockerEnvironment
from tasks.models import Task
from tools.registry import build_tools

if TYPE_CHECKING:  # rag imports psycopg: only needed when memory is on
    from rag.memory import MemoryProvider


START_PATCH_PATH = "/tmp/.swe-lite-start.patch"


def apply_patch(env: Environment, patch: str) -> None:
    """Apply an earlier attempt's patch in the sandbox (it was made on the same base)."""
    env.write_file(START_PATCH_PATH, patch)
    res = env.exec(f"git apply {START_PATCH_PATH} && rm -f {START_PATCH_PATH}", timeout=60)
    if res.exit_code != 0:
        raise EnvError(f"could not apply the previous attempt's patch: {res.stderr.strip()}")


def make_llm(config: ExperimentConfig) -> LiteLLMClient:
    return LiteLLMClient(
        config.model,
        resolve_api_key(config.api_key_env),
        temperature=config.temperature,
        timeout_s=config.llm_timeout_s,
        retries=config.llm_retries,
        requests_per_minute=config.requests_per_minute,
    )


async def solve_task(
    task: Task,
    config: ExperimentConfig,
    trajectory_path: Path,
    *,
    llm: LLMClient | None = None,
    memory: "MemoryProvider | None" = None,
    feedback: str | None = None,
    start_patch: str = "",
) -> AgentResult:
    """`feedback` + `start_patch`: real-use workflow retries (Milestone 8). The sandbox starts
    from the previous attempt's changes and the first message says what is still wrong."""
    if config.retrieval != "none" and memory is None:
        raise ValueError(f"retrieval: {config.retrieval} needs a MemoryProvider")
    run_info: dict[str, Any] = {"config": config.model_dump()}
    extra_context: str | None = None
    view = memory.for_task(task) if memory and config.retrieval != "none" else None
    if view is not None and config.retrieval == "prompt" and memory is not None:
        from rag.memory import similar_bugs_section

        # A failure here (database down) raises out of solve_task: the runner retries it
        # as an infrastructure error, like a sandbox that fails to start.
        hits = await asyncio.to_thread(view.search, task.problem_statement, memory.k)
        extra_context = similar_bugs_section(hits)
        run_info["memory"] = {
            "retrieval": "prompt",
            "hits": [h.model_dump(include={"instance_id", "score", "vector_rank", "text_rank"})
                     for h in hits],
        }  # fmt: skip

    if feedback:
        extra_context = "\n\n".join(filter(None, [extra_context, feedback]))

    env = DockerEnvironment(config.sandbox)
    await asyncio.to_thread(env.start, task)  # EnvError here = infra failure (retryable)
    try:
        if start_patch.strip():
            await asyncio.to_thread(apply_patch, env, start_patch)
        return await run_agent(
            task,
            env,
            llm or make_llm(config),
            build_tools(config),
            budget=Budget(config.max_cost_usd),
            max_steps=config.max_steps,
            trajectory_path=trajectory_path,
            run_info=run_info,
            done_guard=config.done_guard,
            extra_context=extra_context,
            memory=view if config.retrieval == "tool" else None,
        )
    finally:
        await asyncio.to_thread(env.stop)
