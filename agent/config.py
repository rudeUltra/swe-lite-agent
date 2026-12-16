"""Experiment config: one YAML file per experiment in configs/. Its `name` is the harness
version reported in the results table."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from env.base import SandboxLimits


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in a YAML key is an error, not ignored

    name: str
    parent: str | None = None  # the config this one changes ONE thing from (results ladder)
    model: str  # LiteLLM model id, e.g. "gemini/gemini-3.5-flash-lite"
    api_key_env: str = "LLM_API_KEY"  # env var (or .env entry) holding the API key
    dataset: Literal["dummy", "swebench_mini", "swebench_lite", "swebench_verified", "fresh"] = (
        "dummy"
    )
    trials: int = 1
    max_steps: int = 30
    max_cost_usd: float = 0.50  # per task-trial
    tools: list[str] = Field(default_factory=lambda: ["bash"])
    done_guard: bool = False  # refuse DONE while the patch is empty (Milestone 5, exp. 0)
    lint_after_edit: bool = False  # edit_file rejects edits that break Python syntax
    temperature: float | None = None  # None = provider default
    llm_timeout_s: int = 120
    llm_retries: int = 5  # transient API errors (429/5xx), retried with backoff
    requests_per_minute: int | None = None  # client-side rate limit; None = unlimited
    command_timeout_s: int = 60  # default bash timeout the model sees
    max_tool_output_chars: int = 10_000  # LLM-facing truncation (agent/truncate.py)
    sandbox: SandboxLimits = Field(default_factory=SandboxLimits)
    orchestration: Literal["single", "subagents"] = "single"
    retrieval: Literal["none", "prompt", "tool"] = "none"
    concurrency: int = 4
    seed_note: str = ""


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))


def read_env_file(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=VALUE lines, optional `export`, optional quotes, # comments."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def resolve_api_key(env_var: str, env_file: Path = Path(".env")) -> str:
    """Process environment first, then the .env file. Never logged."""
    key = os.environ.get(env_var) or read_env_file(env_file).get(env_var)
    if not key:
        raise RuntimeError(f"API key not found: set {env_var} in the environment or in {env_file}")
    return key
