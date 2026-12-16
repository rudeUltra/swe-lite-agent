"""Small agent pieces: budget, prompts/DONE detection, bash tool, tool schemas, config."""

import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel, Field, ValidationError

from agent.budget import Budget, BudgetExceeded
from agent.config import ExperimentConfig, load_config, read_env_file
from agent.ctx import Ctx
from agent.prompts import is_done, render_issue_prompt, render_system_prompt
from tasks.dummy_loader import load_dummy_tasks
from tests.fakes import FakeEnv, ok
from tools.base import Tool
from tools.bash import BashParams, format_exec_result, make_bash_tool
from tools.registry import build_tools

CONFIGS = Path(__file__).parent.parent / "configs"

# --- budget -----------------------------------------------------------------------------


def test_budget_raises_only_when_exceeded() -> None:
    b = Budget(1.0)
    b.charge(0.6)
    b.charge(0.4)  # exactly at the limit is fine
    assert b.remaining == 0.0
    with pytest.raises(BudgetExceeded):
        b.charge(0.01)


# --- prompts ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["DONE", "Fixed it.\nDONE", "Fixed.\n\n**DONE**\n", "summary\n`DONE.`", "x\n  DONE!  "]
)
def test_is_done_accepts(text: str) -> None:
    assert is_done(text)


@pytest.mark.parametrize(
    "text", [None, "", "I am not DONE yet", "DONE\nbut wait, one more thing", "done", "UNDONE"]
)
def test_is_done_rejects(text: str | None) -> None:
    assert not is_done(text)


def test_prompts_contain_issue_but_no_hidden_test_data() -> None:
    for task in load_dummy_tasks():
        prompt = render_system_prompt(["bash", "edit_file"]) + render_issue_prompt(task)
        assert task.problem_statement.strip() in prompt
        for node in task.fail_to_pass + task.pass_to_pass:
            assert node.rsplit("::", 1)[-1] not in prompt
        for path in task.hidden_test_files:
            assert path not in prompt
        assert task.gold_patch  # loaded for analysis ...
        assert "diff --git" not in prompt  # ... but never shown
        for line in task.gold_patch.splitlines():
            added = line[1:].strip()
            is_code = line.startswith("+") and not line.startswith("+++") and len(added) > 12
            # the issue may quote examples itself; anything else from the fix must not appear
            if is_code and added not in task.problem_statement:
                assert added not in prompt


# --- bash tool --------------------------------------------------------------------------


def test_format_exec_result() -> None:
    out = format_exec_result(ok("hello\n", "warn\n", exit_code=1), 1000)
    assert out == "exit_code: 1\nstdout:\nhello\n\nstderr:\nwarn\n"
    assert format_exec_result(ok(), 1000) == "exit_code: 0\n(no output)"


def test_format_exec_result_timeout_is_an_error() -> None:
    out = format_exec_result(ok(exit_code=124, timed_out=True, duration_s=60.2), 1000)
    assert out.startswith("ERROR: command timed out after 60s")


def test_format_exec_result_truncates_long_output() -> None:
    out = format_exec_result(ok("x\n" * 50_000), 2000)
    assert len(out) < 2200
    assert "lines omitted" in out


def test_bash_tool_runs_in_env_with_default_timeout() -> None:
    env = FakeEnv()
    tool = make_bash_tool(default_timeout_s=45)
    ctx = Ctx(budget=Budget(1.0), env=env)
    out = asyncio.run(tool.fn(BashParams(command="ls"), ctx))
    assert env.commands == [("ls", 45)]
    assert "ran: ls" in out
    assert asyncio.run(tool.fn(BashParams(command="  "), ctx)) == "ERROR: empty command"


# --- tool schema ------------------------------------------------------------------------


def test_bash_schema_is_clean() -> None:
    schema = make_bash_tool().schema()
    params = schema["function"]["parameters"]
    assert schema["function"]["name"] == "bash"
    assert params["required"] == ["command"]
    assert set(params["properties"]) == {"command", "timeout"}
    assert "title" not in params and "title" not in params["properties"]["command"]


def test_schema_keeps_a_property_named_title() -> None:
    class P(BaseModel):
        title: str = Field(description="a property literally called title")

    async def fn(args: P, ctx: Ctx) -> str:
        return ""

    params = Tool("t", "d", P, fn).schema()["function"]["parameters"]
    assert "title" in params["properties"]


# --- config -----------------------------------------------------------------------------


def test_dev_config_loads_and_builds_tools() -> None:
    cfg = load_config(CONFIGS / "dev.yaml")
    assert cfg.tools == ["bash"]
    assert cfg.max_steps > 0 and cfg.max_cost_usd > 0
    assert [t.name for t in build_tools(cfg)] == ["bash"]


def test_config_rejects_unknown_keys_and_tools(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"name": "x", "model": "m", "max_stpes": 5})
    with pytest.raises(ValueError, match="unknown tools"):
        build_tools(ExperimentConfig(name="x", model="m", tools=["bash", "teleport"]))


def test_read_env_file(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# comment\nA=1\nexport B = two \nC='quoted value'\nD=\"x=y\"\nnot a pair\n")
    assert read_env_file(f) == {"A": "1", "B": "two", "C": "quoted value", "D": "x=y"}
    assert read_env_file(tmp_path / "missing") == {}
