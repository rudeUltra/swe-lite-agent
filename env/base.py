"""The sandbox interface. The agent touches a task's repo ONLY through an Environment.

Implementations must stay swappable (Docker now; a managed sandbox such as E2B/Modal later),
so nothing outside env/ may depend on Docker specifics.
"""

from typing import Protocol

from pydantic import BaseModel

from tasks.models import Task

REPO_DIR = "/testbed"  # every task image has the repo here, committed at base_commit


class EnvError(Exception):
    """Infrastructure failure (Docker down, container died, ...).

    The runner retries these; they are never counted as agent failures.
    """


class ExecResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    truncated: bool  # the sandbox's hard output cap dropped bytes from stdout or stderr
    timed_out: bool
    duration_s: float


class SandboxLimits(BaseModel):
    """Resource limits for one sandbox. Defaults are for local dev; configs override them."""

    cpus: float = 2.0
    mem_limit: str = "2g"  # also the swap ceiling: no swapping past this
    pids_limit: int = 512  # stops fork bombs
    network: bool = False
    max_lifetime_s: int = 3600  # container exits on its own after this
    max_timeout_s: int = 600  # ceiling for any single exec() timeout
    max_output_bytes: int = 100_000  # per stream, per command (hard safety cap)
    max_file_bytes: int = 2_000_000  # read_file() refuses bigger files
    max_diff_bytes: int = 10_000_000  # diff() fails rather than return a cut patch


class Environment(Protocol):
    def start(self, task: Task) -> None:
        """Start a sandbox with the task's repo at task.base_commit."""
        ...

    def exec(self, cmd: str, timeout: int = 60) -> ExecResult:
        """Run one bash command in REPO_DIR. Stateless: `cd`/exports don't carry over."""
        ...

    def read_file(self, path: str) -> str:
        """Read a file (relative paths are relative to REPO_DIR)."""
        ...

    def write_file(self, path: str, content: str) -> None:
        """Create or overwrite a file (relative to REPO_DIR); keeps an existing file's mode."""
        ...

    def diff(self) -> str:
        """All changes since base_commit, new files included, as a git patch."""
        ...

    def stop(self) -> None:
        """Destroy the sandbox. Safe to call twice."""
        ...
