"""Build the tool list named in an experiment config."""

from agent.config import ExperimentConfig
from tools.base import Tool
from tools.bash import make_bash_tool


def build_tools(config: ExperimentConfig) -> list[Tool]:
    factories = {
        "bash": lambda: make_bash_tool(config.command_timeout_s, config.max_tool_output_chars),
    }
    unknown = [name for name in config.tools if name not in factories]
    if unknown:
        raise ValueError(f"unknown tools {unknown}; available: {sorted(factories)}")
    return [factories[name]() for name in config.tools]
