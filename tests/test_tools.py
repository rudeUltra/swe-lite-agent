"""The Milestone 5 tools against a fake sandbox (no Docker, no API)."""

import asyncio
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.budget import Budget
from agent.config import ExperimentConfig, load_config
from agent.ctx import Ctx
from agent.prompts import render_system_prompt
from agent.trajectory import describe_tool_call
from analysis.compare import NOT_MEASURED, config_changes
from env.base import ExecResult
from tasks.dummy_loader import DUMMY_ROOT
from tests.fakes import FakeEnv, ok
from tools.edit import EditParams, apply_edit, make_edit_tool
from tools.find_symbol_script import scan
from tools.registry import build_tools
from tools.run_tests import RunTestsParams, first_failure, make_run_tests_tool, summarize_pytest
from tools.symbols import FindSymbolParams, format_results, make_find_symbol_tool

CONFIGS = Path(__file__).parent.parent / "configs"


def ctx(env: FakeEnv) -> Ctx:
    return Ctx(budget=Budget(1.0), env=env)


# --- edit_file: the pure part ------------------------------------------------------------

SRC = "def f(x):\n    return x + 1\n\n\ndef g(x):\n    return x + 1\n"


def test_apply_edit_replaces_exactly_once_and_shows_lines() -> None:
    new, msg = apply_edit(SRC, "def g(x):\n    return x + 1", "def g(x):\n    return x + 2", "m.py")
    assert new == SRC.replace("def g(x):\n    return x + 1", "def g(x):\n    return x + 2")
    assert msg.startswith("Edited m.py. Lines 5-6 now read:")
    assert "    6      return x + 2" in msg


@pytest.mark.parametrize(
    ("text", "old", "new", "error"),
    [
        (SRC, "return x + 1", "return x", "occurs 2 times in m.py (lines 2, 6)"),
        (SRC, "return x + 3", "y", "old_str not found in m.py."),
        (SRC, "def f(x):\n  return x + 1", "y", "different whitespace/indentation"),
        (SRC, "", "new file", "already exists"),
        (None, "something", "y", "does not exist. To create it"),
        (SRC, "def f(x):", "def f(x):", "identical"),
        ("bad � bytes", "bad", "good", "not valid UTF-8"),
    ],
)
def test_apply_edit_errors(text: str | None, old: str, new: str, error: str) -> None:
    updated, msg = apply_edit(text, old, new, "m.py")
    assert updated is None
    assert msg.startswith("ERROR")
    assert error in msg


def test_apply_edit_creates_new_file() -> None:
    updated, msg = apply_edit(None, "", "print(1)\nprint(2)\n", "new.py")
    assert updated == "print(1)\nprint(2)\n"
    assert msg.startswith("Created new.py")


# --- edit_file: the tool -----------------------------------------------------------------


def run_edit(env: FakeEnv, lint: bool = False, **args: str) -> str:
    tool = make_edit_tool(lint=lint)
    return asyncio.run(tool.fn(EditParams.model_validate(args), ctx(env)))


def test_edit_tool_writes_through_the_sandbox() -> None:
    env = FakeEnv(files={"m.py": SRC})
    out = run_edit(env, path="m.py", old_str="def f(x):", new_str="def f(x, y=0):")
    assert out.startswith("Edited m.py")
    assert env.files["m.py"].startswith("def f(x, y=0):")


def test_edit_tool_error_leaves_file_untouched() -> None:
    env = FakeEnv(files={"m.py": SRC})
    out = run_edit(env, path="m.py", old_str="return x + 1", new_str="return x")
    assert out.startswith("ERROR")
    assert env.files["m.py"] == SRC


def _lint_env(candidate_broken: bool, original_broken: bool = False) -> FakeEnv:
    """Syntax-check commands fail for the staged candidate and/or the original file."""

    def handler(cmd: str) -> ExecResult | None:
        if "ast.parse" not in cmd:
            return None
        checking_candidate = ".swe-lite-lint-candidate.py" in cmd
        broken = candidate_broken if checking_candidate else original_broken
        return ok("invalid syntax (line 2)\n", exit_code=1) if broken else ok()

    return FakeEnv(files={"m.py": SRC}, handler=handler)


def test_lint_rejects_edit_that_breaks_syntax() -> None:
    env = _lint_env(candidate_broken=True)
    out = run_edit(env, lint=True, path="m.py", old_str="def f(x):", new_str="def f(x:")
    assert out.startswith("ERROR: edit not applied")
    assert "invalid syntax (line 2)" in out
    assert env.files["m.py"] == SRC  # unchanged


def test_lint_allows_valid_edits_and_edits_to_already_broken_files() -> None:
    env = _lint_env(candidate_broken=False)
    assert run_edit(
        env, lint=True, path="m.py", old_str="def f(x):", new_str="def f(y):"
    ).startswith("Edited")
    env = _lint_env(candidate_broken=True, original_broken=True)
    assert run_edit(
        env, lint=True, path="m.py", old_str="def f(x):", new_str="def f(x:"
    ).startswith("Edited")


def test_lint_off_does_not_check_syntax() -> None:
    env = _lint_env(candidate_broken=True)
    out = run_edit(env, lint=False, path="m.py", old_str="def f(x):", new_str="def f(x:")
    assert out.startswith("Edited")
    assert not any("ast.parse" in c for c, _ in env.commands)


# --- run_tests --------------------------------------------------------------------------

PYTEST_OUT = """\
============================= test session starts ==============================
collected 3 items

tests/test_a.py .F.                                                      [100%]

=================================== FAILURES ===================================
_________________________________ test_broken __________________________________
tests/test_a.py:5: in test_broken
    assert f(1) == 3
E   assert 2 == 3
=========================== short test summary info ============================
PASSED tests/test_a.py::test_ok
FAILED tests/test_a.py::test_broken - assert 2 == 3
PASSED tests/test_a.py::test_other
========================= 1 failed, 2 passed in 0.05s ==========================
"""


def test_summarize_pytest() -> None:
    out = summarize_pytest(PYTEST_OUT, 1)
    assert "summary: 1 failed, 2 passed in 0.05s" in out
    assert "failing:\n  tests/test_a.py::test_broken" in out
    assert "E   assert 2 == 3" in out
    assert "test_ok" not in out  # passing tests are not listed


def test_first_failure_block() -> None:
    block = first_failure(PYTEST_OUT)
    assert block is not None
    assert block.startswith("_____")
    assert block.rstrip().endswith("E   assert 2 == 3")


def test_summarize_pytest_when_nothing_ran() -> None:
    out = summarize_pytest("ERROR: file or directory not found: tests/nope.py\n", 4)
    assert out.startswith("exit_code: 4\npytest did not report results")
    assert "not found" in out


def test_run_tests_tool_builds_a_quoted_command() -> None:
    env = FakeEnv(outputs={}, handler=lambda cmd: ok(PYTEST_OUT, exit_code=1))
    tool = make_run_tests_tool()
    params = RunTestsParams(tests=["tests/test_a.py"], keyword="broken or ok")
    out = asyncio.run(tool.fn(params, ctx(env)))
    cmd, timeout = env.commands[0]
    assert cmd.endswith("tests/test_a.py -k 'broken or ok'")
    assert timeout == 300
    assert out.startswith("exit_code: 1\nsummary:")


# --- find_symbol ------------------------------------------------------------------------


def test_find_symbol_script_on_a_dummy_repo() -> None:
    repo = DUMMY_ROOT / "paginate_last_page" / "repo"
    data = scan(str(repo), "total_pages")
    # the function AND the `Page.total_pages` dataclass field (same name, both real)
    assert [(d["file"], d["kind"]) for d in data["definitions"]] == [
        ("pager/paginate.py", "attribute"),
        ("pager/paginate.py", "def"),
    ]
    files = {u["file"] for u in data["usages"]}
    assert {"pager/__init__.py", "pager/paginate.py", "tests/test_paginate.py"} <= files
    assert data["files_scanned"] >= 3


def test_find_symbol_script_ignores_comments_strings_and_bad_files(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(
        "# total = 1 in a comment\nx = 'total in a string'\ntotal = 2\nprint(total)\n"
    )
    (tmp_path / "broken.py").write_text("def (:\n")
    data = scan(str(tmp_path), "total")
    assert [(d["line"], d["kind"]) for d in data["definitions"]] == [(3, "assign")]
    assert [u["line"] for u in data["usages"]] == [4]
    assert data["files_scanned"] == 1


def test_find_symbol_tool_runs_the_script_in_the_sandbox() -> None:
    result = {"definitions": [{"file": "a.py", "line": 3, "kind": "def", "text": "def f():"}],
              "usages": [], "truncated": False, "total_usages": 0, "files_scanned": 1}  # fmt: skip
    env = FakeEnv(handler=lambda cmd: ok(json.dumps(result)))
    tool = make_find_symbol_tool()
    out = asyncio.run(tool.fn(FindSymbolParams(name="f"), ctx(env)))
    assert "a.py:3  def f():" in out
    cmd = env.commands[0][0]
    assert cmd.startswith("python - f . <<'__SWE_LITE_FIND_SYMBOL__'")
    assert tool.read_only


@pytest.mark.parametrize("bad", ["a.b", "x; rm -rf /", "", "1abc"])
def test_find_symbol_rejects_non_identifiers(bad: str) -> None:
    with pytest.raises(ValidationError):
        FindSymbolParams(name=bad)


def test_format_results_when_nothing_found() -> None:
    out = format_results("nope", {"definitions": [], "usages": [], "truncated": False,
                                  "total_usages": 0, "files_scanned": 4})  # fmt: skip
    assert out.count("(none found)") == 2


# --- prompt, registry, viewers ------------------------------------------------------------


def test_system_prompt_lists_tools_and_bash_notes_only_with_bash() -> None:
    with_bash = render_system_prompt(["bash", "edit_file"])
    assert "Your tools: `bash`, `edit_file`." in with_bash
    assert "Each `bash` call runs in a NEW shell" in with_bash
    without = render_system_prompt(["edit_file"])
    assert "NEW shell" not in without


def test_registry_builds_every_tool_and_checks_lint() -> None:
    cfg = ExperimentConfig(
        name="x", model="m", tools=["bash", "edit_file", "run_tests", "find_symbol"]
    )
    assert [t.name for t in build_tools(cfg)] == ["bash", "edit_file", "run_tests", "find_symbol"]
    with pytest.raises(ValueError, match="lint_after_edit needs"):
        build_tools(ExperimentConfig(name="x", model="m", lint_after_edit=True))


def test_every_tool_schema_is_valid_json_schema() -> None:
    cfg = ExperimentConfig(
        name="x", model="m", tools=["bash", "edit_file", "run_tests", "find_symbol"]
    )
    for tool in build_tools(cfg):
        params = tool.schema()["function"]["parameters"]
        assert params["type"] == "object"
        assert set(params.get("required", [])) <= set(params["properties"])
        json.dumps(params)


def test_describe_new_tool_calls() -> None:
    edit = describe_tool_call(
        "edit_file", json.dumps({"path": "m.py", "old_str": "a = 1", "new_str": "a = 2"})
    )
    assert edit == "edit_file m.py\n- a = 1\n+ a = 2"
    assert describe_tool_call("run_tests", json.dumps({"tests": ["t.py"], "keyword": "x"})) == (
        "run_tests t.py -k 'x'"
    )
    assert describe_tool_call("find_symbol", json.dumps({"name": "f"})) == "find_symbol f"


# --- the ladder: every experiment changes exactly ONE thing --------------------------------


def _configs() -> dict[str, ExperimentConfig]:
    return {c.name: c for c in (load_config(p) for p in sorted(CONFIGS.glob("*.yaml")))}


def test_ladder_configs_change_exactly_one_setting() -> None:
    configs = _configs()
    ladder = [c for c in configs.values() if c.parent is not None]
    assert len(ladder) >= 4
    for cfg in ladder:
        assert cfg.parent in configs, f"{cfg.name}: parent {cfg.parent} missing"
        parent = configs[cfg.parent]
        changes = config_changes(parent.model_dump(), cfg.model_dump())
        assert len(changes) == 1, f"{cfg.name} changes {changes} vs {cfg.parent}"
        build_tools(cfg)  # every config is runnable


def test_config_changes_ignores_bookkeeping() -> None:
    a = ExperimentConfig(name="a", model="m").model_dump()
    b = ExperimentConfig(name="b", model="m", parent="a", trials=5, concurrency=8,
                         tools=["bash", "edit_file"]).model_dump()  # fmt: skip
    assert config_changes(a, b) == ["tools: +edit_file"]
    assert {"trials", "concurrency", "name"} <= NOT_MEASURED
    assert re.match(r"done_guard: False → True", config_changes(
        a, {**a, "done_guard": True})[0])  # fmt: skip
