"""Test doubles: a scripted LLM and an in-memory sandbox. No API calls, no Docker."""

import json
from collections.abc import Callable
from typing import Any

from agent.llm import LLMResponse, ToolCallRequest
from env.base import EnvError, ExecResult
from tasks.models import Task


def reply(
    content: str | None = None,
    calls: list[tuple[str, dict[str, Any] | str]] | None = None,
    cost: float = 0.001,
) -> LLMResponse:
    """One scripted model turn. `calls` = [(tool_name, args_dict_or_raw_json), ...]."""
    requests = [
        ToolCallRequest(
            id=f"call_{i}",
            name=name,
            arguments=args if isinstance(args, str) else json.dumps(args),
        )
        for i, (name, args) in enumerate(calls or [])
    ]
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if requests:
        message["tool_calls"] = [
            {"id": r.id, "type": "function", "function": {"name": r.name, "arguments": r.arguments}}
            for r in requests
        ]
    return LLMResponse(
        message=message,
        content=content,
        tool_calls=requests,
        input_tokens=100,
        output_tokens=10,
        cost_usd=cost,
    )


class FakeLLM:
    model = "fake/scripted"

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.seen: list[list[dict[str, Any]]] = []  # messages sent on each call

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.seen.append([dict(m) for m in messages])
        if not self._script:
            raise AssertionError("FakeLLM script exhausted")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeEnv:
    """Records commands; answers from a {command: ExecResult} map (default: exit 0)."""

    def __init__(
        self,
        outputs: dict[str, ExecResult] | None = None,
        patch: str = "",
        fail_on: str | None = None,
        files: dict[str, str] | None = None,
        patch_after: dict[str, str] | None = None,
        handler: Callable[[str], ExecResult | None] | None = None,
    ) -> None:
        self.handler = handler  # consulted first; return None to fall through
        self.outputs = outputs or {}
        self.patch = patch
        self.fail_on = fail_on
        self.commands: list[tuple[str, int]] = []
        self.files: dict[str, str] = dict(files or {})
        self.patch_after: dict[str, str] = dict(patch_after or {})  # cmd -> patch it produces

    def start(self, task: Task) -> None: ...

    def exec(self, cmd: str, timeout: int = 60) -> ExecResult:
        self.commands.append((cmd, timeout))
        if self.fail_on is not None and cmd == self.fail_on:
            raise EnvError("container died")
        if cmd in self.patch_after:
            self.patch = self.patch_after[cmd]
        if self.handler and (result := self.handler(cmd)) is not None:
            return result
        return self.outputs.get(cmd) or ok(f"ran: {cmd}\n")

    def read_file(self, path: str) -> str:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def write_file(self, path: str, content: str) -> None:
        self.files[path] = content

    def diff(self) -> str:
        return self.patch

    def stop(self) -> None: ...


def ok(stdout: str = "", stderr: str = "", exit_code: int = 0, **kw: Any) -> ExecResult:
    return ExecResult(
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        truncated=kw.get("truncated", False),
        timed_out=kw.get("timed_out", False),
        duration_s=kw.get("duration_s", 0.01),
    )


def make_task() -> Task:
    return Task(
        instance_id="fake__task",
        repo="fake/repo",
        base_commit="abc123",
        problem_statement="Something is broken.",
        image="fake:latest",
        source="dummy",
        fail_to_pass=["tests/test_secret.py::test_hidden_behaviour"],
        pass_to_pass=["tests/test_a.py::test_ok"],
        hidden_test_files={"tests/test_secret.py": "def test_hidden_behaviour(): ..."},
    )
