"""Solve one task-trial: sandbox up -> agent loop -> patch -> sandbox down.

This is the unit the batch runner (Milestone 3) will run many of in parallel.
"""

import asyncio
from pathlib import Path

from agent.budget import Budget
from agent.config import ExperimentConfig, resolve_api_key
from agent.llm import LiteLLMClient, LLMClient
from agent.loop import AgentResult, run_agent
from env.docker_env import DockerEnvironment
from tasks.models import Task
from tools.registry import build_tools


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
) -> AgentResult:
    env = DockerEnvironment(config.sandbox)
    await asyncio.to_thread(env.start, task)  # EnvError here = infra failure (retryable)
    try:
        return await run_agent(
            task,
            env,
            llm or make_llm(config),
            build_tools(config),
            budget=Budget(config.max_cost_usd),
            max_steps=config.max_steps,
            trajectory_path=trajectory_path,
            run_info={"config": config.model_dump()},
            done_guard=config.done_guard,
        )
    finally:
        await asyncio.to_thread(env.stop)
