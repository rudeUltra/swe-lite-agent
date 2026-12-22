"""The agent loop: ask the model -> run the tool calls it asks for -> repeat.

One implementation, reused later by sub-agents. Stops when the model replies without a
tool call and ends with DONE, or at max_steps, or when the budget is exceeded.

done_guard (Milestone 5, experiment 0): DONE with an empty `git diff` is refused with a
reminder, at most DONE_GUARD_MAX_REJECTIONS times per run.
"""

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from agent.budget import Budget, BudgetExceeded
from agent.ctx import Ctx, MemorySearch
from agent.llm import LLMClient, LLMUnavailable, ToolCallRequest
from agent.prompts import (
    DONE_GUARD_NUDGE,
    is_done,
    no_tool_call_nudge,
    render_issue_prompt,
    render_system_prompt,
)
from agent.trajectory import LLMCall, Note, RunEnd, RunStart, ToolCall, TrajectoryWriter
from env.base import EnvError, Environment
from tasks.models import Task
from tools.base import Tool

ExitReason = Literal["done", "max_steps", "budget", "error"]
DONE_GUARD_MAX_REJECTIONS = 2  # after this, DONE is accepted even with an empty patch


class AgentResult(BaseModel):
    instance_id: str
    patch: str
    exit_reason: ExitReason
    error: str | None = None
    steps: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    wall_time_s: float
    trajectory_path: str
    # True when the run was cut short by infrastructure (sandbox died, LLM API unavailable
    # after retries) rather than by the agent. The batch runner retries these.
    infra_error: bool = False


@dataclass
class _ToolOutcome:
    output: str
    is_error: bool
    latency_s: float


async def run_agent(
    task: Task,
    env: Environment,
    llm: LLMClient,
    tools: list[Tool],
    *,
    budget: Budget,
    max_steps: int,
    trajectory_path: Path,
    run_info: dict[str, Any] | None = None,
    done_guard: bool = False,
    extra_context: str | None = None,
    memory: MemorySearch | None = None,
) -> AgentResult:
    started = time.monotonic()
    ctx = Ctx(budget=budget, env=env, memory=memory)
    by_name = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    tool_names = list(by_name)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": render_system_prompt(tool_names)},
        {"role": "user", "content": render_issue_prompt(task, extra_context)},
    ]
    guard_rejections = 0

    steps = input_tokens = output_tokens = 0
    cost = 0.0
    exit_reason: ExitReason = "max_steps"
    error: str | None = None
    infra_error = False

    with TrajectoryWriter(trajectory_path) as traj:
        traj.write(
            RunStart(
                instance_id=task.instance_id,
                model=llm.model,
                started_at=datetime.now(UTC).isoformat(),
                run_info=run_info or {},
                tools=schemas,
                messages=list(messages),
            )
        )
        try:
            while steps < max_steps:
                steps += 1
                t0 = time.monotonic()
                resp = await llm.complete(messages, schemas)
                input_tokens += resp.input_tokens
                output_tokens += resp.output_tokens
                cost += resp.cost_usd
                traj.write(
                    LLMCall(
                        step=steps,
                        message=resp.message,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cost_usd=resp.cost_usd,
                        total_cost_usd=cost,
                        latency_s=round(time.monotonic() - t0, 3),
                        finish_reason=resp.finish_reason,
                        attempts=resp.attempts,
                    )
                )
                messages.append(resp.message)
                budget.charge(resp.cost_usd)  # after logging, so the costly call is recorded

                if not resp.tool_calls:
                    if is_done(resp.content):
                        if (
                            done_guard
                            and guard_rejections < DONE_GUARD_MAX_REJECTIONS
                            and not (await asyncio.to_thread(env.diff)).strip()
                        ):
                            guard_rejections += 1
                            nudge = {"role": "user", "content": DONE_GUARD_NUDGE}
                            messages.append(nudge)
                            traj.write(
                                Note(
                                    step=steps,
                                    text=f"done_guard: DONE with an empty patch refused "
                                    f"({guard_rejections}/{DONE_GUARD_MAX_REJECTIONS})",
                                    message=nudge,
                                )
                            )
                            continue
                        exit_reason = "done"
                        break
                    nudge = {"role": "user", "content": no_tool_call_nudge(tool_names)}
                    messages.append(nudge)
                    traj.write(Note(step=steps, text="no tool call and no DONE", message=nudge))
                    continue

                outcomes = await _run_tool_calls(resp.tool_calls, by_name, ctx)
                for call, outcome in zip(resp.tool_calls, outcomes, strict=True):
                    traj.write(
                        ToolCall(
                            step=steps,
                            call_id=call.id,
                            tool=call.name,
                            arguments=call.arguments,
                            output=outcome.output,
                            is_error=outcome.is_error,
                            latency_s=outcome.latency_s,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": outcome.output,
                        }
                    )
        except BudgetExceeded as e:
            exit_reason, error = "budget", str(e)
        except (EnvError, LLMUnavailable) as e:  # infrastructure, not the agent
            exit_reason, error, infra_error = "error", f"{type(e).__name__}: {e}", True
        except Exception as e:  # e.g. bad request / context too long: counts against the run
            exit_reason, error = "error", f"{type(e).__name__}: {e}"

        patch = ""
        try:
            patch = await asyncio.to_thread(env.diff)
        except Exception as e:
            exit_reason, infra_error = "error", True
            error = f"{error}; " if error else ""
            error += f"diff failed: {type(e).__name__}: {e}"

        wall_time_s = round(time.monotonic() - started, 3)
        traj.write(
            RunEnd(
                exit_reason=exit_reason,
                error=error,
                steps=steps,
                cost_usd=cost,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                wall_time_s=wall_time_s,
                patch=patch,
            )
        )

    return AgentResult(
        instance_id=task.instance_id,
        patch=patch,
        exit_reason=exit_reason,
        error=error,
        steps=steps,
        cost_usd=cost,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        wall_time_s=wall_time_s,
        trajectory_path=str(trajectory_path),
        infra_error=infra_error,
    )


async def _run_tool_calls(
    calls: list[ToolCallRequest], by_name: dict[str, Tool], ctx: Ctx
) -> list[_ToolOutcome]:
    """Read-only tools may run concurrently; anything that can write runs in order."""
    if all(c.name in by_name and by_name[c.name].read_only for c in calls):
        return list(await asyncio.gather(*(_run_tool_call(c, by_name, ctx) for c in calls)))
    return [await _run_tool_call(c, by_name, ctx) for c in calls]


async def _run_tool_call(call: ToolCallRequest, by_name: dict[str, Tool], ctx: Ctx) -> _ToolOutcome:
    t0 = time.monotonic()

    def outcome(output: str, is_error: bool) -> _ToolOutcome:
        return _ToolOutcome(output, is_error, round(time.monotonic() - t0, 3))

    tool = by_name.get(call.name)
    if tool is None:
        return outcome(f"ERROR: unknown tool {call.name!r}; available: {', '.join(by_name)}", True)
    try:
        args = tool.params.model_validate_json(call.arguments or "{}")
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, d['loc']))}: {d['msg']}" for d in e.errors())
        return outcome(f"ERROR: invalid arguments for {call.name}: {problems}", True)
    try:
        output = await tool.fn(args, ctx)
    except (BudgetExceeded, EnvError):
        raise
    except Exception as e:
        return outcome(f"ERROR: {type(e).__name__}: {e}", True)
    return outcome(output, output.startswith("ERROR"))
