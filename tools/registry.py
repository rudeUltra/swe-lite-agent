"""Build the tool list named in an experiment config (+ search_memory for retrieval: tool)."""

from collections.abc import Callable

from agent.config import ExperimentConfig
from tools.base import Tool
from tools.bash import make_bash_tool
from tools.edit import make_edit_tool
from tools.memory import make_search_memory_tool
from tools.run_tests import make_run_tests_tool
from tools.symbols import make_find_symbol_tool


def build_tools(config: ExperimentConfig) -> list[Tool]:
    factories: dict[str, Callable[[], Tool]] = {
        "bash": lambda: make_bash_tool(config.command_timeout_s, config.max_tool_output_chars),
        "edit_file": lambda: make_edit_tool(lint=config.lint_after_edit),
        "run_tests": lambda: make_run_tests_tool(),
        "find_symbol": make_find_symbol_tool,
    }
    unknown = [name for name in config.tools if name not in factories]
    if unknown:
        raise ValueError(f"unknown tools {unknown}; available: {sorted(factories)}")
    if config.lint_after_edit and "edit_file" not in config.tools:
        raise ValueError("lint_after_edit needs the edit_file tool")
    tools = [factories[name]() for name in config.tools]
    # Not listed in `tools`: `retrieval: tool` alone switches it on (one setting = one change).
    if config.retrieval == "tool":
        tools.append(make_search_memory_tool())
    return tools
