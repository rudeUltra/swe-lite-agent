"""Smoke test: the project packages and core dependencies import cleanly."""

import importlib

import pytest

PROJECT_PACKAGES = ["agent", "tools", "env", "tasks", "runner", "grading", "analysis"]
CORE_DEPS = ["pydantic", "litellm", "docker", "swebench", "typer"]


@pytest.mark.parametrize("name", PROJECT_PACKAGES + CORE_DEPS)
def test_imports(name: str) -> None:
    importlib.import_module(name)
