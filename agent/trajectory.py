"""Trajectory = the full record of one agent run, one JSON event per line.

Each event is written and flushed immediately, so a crash loses nothing.
"""

import json
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from pydantic import BaseModel


class RunStart(BaseModel):
    type: Literal["run_start"] = "run_start"
    instance_id: str
    model: str
    started_at: str  # ISO timestamp
    run_info: dict[str, Any]  # config snapshot etc.
    tools: list[dict[str, Any]]  # tool schemas exactly as sent to the model
    messages: list[dict[str, Any]]  # system + first user message


class LLMCall(BaseModel):
    type: Literal["llm_call"] = "llm_call"
    step: int
    message: dict[str, Any]  # assistant message (content + tool calls)
    input_tokens: int
    output_tokens: int
    cost_usd: float
    total_cost_usd: float
    latency_s: float  # includes rate-limit waits and retries
    finish_reason: str | None
    attempts: int = 1  # >1: transient API errors were retried


class ToolCall(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    step: int
    call_id: str
    tool: str
    arguments: str  # raw JSON from the model
    output: str  # exactly what the model was shown
    is_error: bool
    latency_s: float


class Note(BaseModel):
    """Loop-level events that are not LLM or tool calls (e.g. nudges)."""

    type: Literal["note"] = "note"
    step: int
    text: str
    message: dict[str, Any] | None = None  # message added to the history, if any


class RunEnd(BaseModel):
    type: Literal["run_end"] = "run_end"
    exit_reason: str
    error: str | None
    steps: int
    cost_usd: float
    input_tokens: int
    output_tokens: int
    wall_time_s: float
    patch: str


class TrajectoryWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w")

    def write(self, event: BaseModel) -> None:
        self._file.write(event.model_dump_json() + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "TrajectoryWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_trajectory(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def describe_tool_call(name: str, arguments: str) -> str:
    """Human-readable rendering of a tool call, used by the terminal and HTML viewers."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return f"{name}(<invalid JSON> {arguments!r})"
    if not isinstance(args, dict):
        return f"{name}({json.dumps(args)})"
    if name == "bash" and "command" in args:
        timeout = f"   [timeout={args['timeout']}]" if args.get("timeout") else ""
        return f"$ {args['command']}{timeout}"
    if name == "edit_file" and "path" in args:
        old, new = str(args.get("old_str", "")), str(args.get("new_str", ""))
        header = f"edit_file {args['path']}" + ("  (create)" if not old else "")
        removed = [f"- {line}" for line in old.splitlines()]
        added = [f"+ {line}" for line in new.splitlines()]
        return "\n".join([header, *removed, *added])
    if name == "run_tests":
        selection = " ".join(args.get("tests") or []) or "(all tests)"
        keyword = f" -k {args['keyword']!r}" if args.get("keyword") else ""
        return f"run_tests {selection}{keyword}"
    if name == "find_symbol" and "name" in args:
        where = f" in {args['path']}" if args.get("path") not in (None, ".") else ""
        return f"find_symbol {args['name']}{where}"
    if name == "search_memory" and "query" in args:
        return f"search_memory {args['query']!r}" + (f" (k={args['k']})" if "k" in args else "")
    return f"{name}({json.dumps(args)})"
