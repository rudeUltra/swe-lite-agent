"""DockerEnvironment: one task's sandbox, as one Docker container.

Lifecycle: start() runs `sleep <max_lifetime_s>` as the container's main process (so the
container dies on its own if we forget it), exec() runs each command as a separate
`docker exec` (stateless, decision 2026-11-15), stop() force-removes the container.
"""

import io
import shlex
import tarfile
import time
import uuid
from types import TracebackType
from typing import Any

import docker
import requests
from docker.errors import DockerException, NotFound
from docker.models.containers import Container

from env.base import REPO_DIR, EnvError, ExecResult, SandboxLimits
from env.capture import CappedBuffer
from tasks.models import Task

LABEL = "swe-lite.sandbox"  # lets a runner find and clean up orphaned sandboxes

# coreutils `timeout`: 124 = command got SIGTERM at the deadline, 137 = needed SIGKILL.
_TIMEOUT_EXIT_CODES = frozenset({124, 137})
_KILL_GRACE_S = 5
# No pagers or colour codes: there is no terminal, and the output is read by a model.
_EXEC_ENV = {"PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "PYTHONDONTWRITEBYTECODE": "1"}


class DockerEnvironment:
    def __init__(
        self, limits: SandboxLimits | None = None, client: docker.DockerClient | None = None
    ) -> None:
        self.limits = limits or SandboxLimits()
        self._client = client
        self._container: Container | None = None
        self._task: Task | None = None

    # --- lifecycle -----------------------------------------------------------------------

    def start(self, task: Task) -> None:
        if self._container is not None:
            raise EnvError("sandbox already started")
        if not task.base_commit:
            raise ValueError(f"{task.instance_id}: task has no base_commit")
        try:
            self._container = self.client.containers.run(
                task.image,
                command=["sleep", str(self.limits.max_lifetime_s)],
                detach=True,
                network_mode="bridge" if self.limits.network else "none",
                mem_limit=self.limits.mem_limit,
                memswap_limit=self.limits.mem_limit,
                nano_cpus=int(self.limits.cpus * 1e9),
                pids_limit=self.limits.pids_limit,
                working_dir=REPO_DIR,
                labels={LABEL: task.instance_id},
            )
        except DockerException as e:
            raise EnvError(f"failed to start {task.image}: {e}") from e
        self._task = task

        base = shlex.quote(task.base_commit)
        res = self.exec(f"git checkout -q {base} && git rev-parse HEAD", timeout=60)
        if res.exit_code != 0 or res.stdout.strip() != task.base_commit:
            self.stop()
            raise EnvError(f"repo is not at base_commit {task.base_commit}: {res.stderr.strip()}")

    def stop(self) -> None:
        container, self._container = self._container, None
        if container is None:
            return
        try:
            container.remove(force=True)
        except NotFound:
            pass
        except DockerException as e:
            raise EnvError(f"failed to remove sandbox: {e}") from e

    def __enter__(self) -> "DockerEnvironment":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # --- the agent-facing operations -----------------------------------------------------

    def exec(self, cmd: str, timeout: int = 60) -> ExecResult:
        return self._run(cmd, timeout, self.limits.max_output_bytes)

    def read_file(self, path: str) -> str:
        res = self._run(f"cat -- {shlex.quote(path)}", 60, self.limits.max_file_bytes)
        if res.exit_code != 0:
            err = res.stderr.strip()
            if "No such file" in err:
                raise FileNotFoundError(path)
            if "Is a directory" in err:
                raise IsADirectoryError(path)
            raise OSError(f"cannot read {path}: {err}")
        if res.truncated:
            raise ValueError(f"{path} is larger than max_file_bytes={self.limits.max_file_bytes}")
        return res.stdout

    def write_file(self, path: str, content: str) -> None:
        if self._container is None:
            raise EnvError("sandbox not started")
        data = content.encode()
        if len(data) > self.limits.max_file_bytes:
            raise ValueError(f"content is larger than max_file_bytes={self.limits.max_file_bytes}")
        # Copy into the container under /tmp, then `cat` over the target: overwriting in place
        # keeps the target's mode/owner (a fresh copy would show up as a mode change in diffs).
        staging = f"/tmp/.swe-lite-write-{uuid.uuid4().hex}"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(staging.lstrip("/"))
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
        try:
            if not self._container.put_archive("/", buf.getvalue()):
                raise EnvError("put_archive failed")
        except DockerException as e:
            raise EnvError(f"cannot copy file into sandbox: {e}") from e
        target = shlex.quote(path)
        res = self._run(
            f'mkdir -p -- "$(dirname -- {target})" && cat -- {staging} > {target}; '
            f"status=$?; rm -f -- {staging}; exit $status",
            60,
            10_000,
        )
        if res.exit_code != 0:
            err = res.stderr.strip()
            if "Is a directory" in err:
                raise IsADirectoryError(path)
            raise OSError(f"cannot write {path}: {err}")

    def diff(self) -> str:
        if self._task is None:
            raise EnvError("sandbox not started")
        # `git add -A` first so files the agent CREATED are part of the patch too.
        base = shlex.quote(self._task.base_commit)
        res = self._run(
            f"git add -A && git diff --cached --binary {base}", 120, self.limits.max_diff_bytes
        )
        if res.exit_code != 0:
            raise EnvError(f"git diff failed: {res.stderr.strip()}")
        if res.truncated:
            raise ValueError(f"patch is larger than max_diff_bytes={self.limits.max_diff_bytes}")
        return res.stdout

    # --- internals -----------------------------------------------------------------------

    @property
    def client(self) -> docker.DockerClient:
        if self._client is None:
            self._client = docker.from_env()
        return self._client

    def _run(self, cmd: str, timeout: int, max_bytes: int) -> ExecResult:
        if self._container is None:
            raise EnvError("sandbox not started")
        timeout = max(1, min(timeout, self.limits.max_timeout_s))
        # `timeout` signals the whole process group, so pipelines and children die too.
        # The client's socket timeout does NOT bound a streamed exec, so this is the only
        # per-command deadline (verified: `setsid`/`&`/`nohup` escapes all return in time).
        argv = ["timeout", "-k", str(_KILL_GRACE_S), str(timeout), "bash", "-c", cmd]
        stdout, stderr = CappedBuffer(max_bytes), CappedBuffer(max_bytes)

        started = time.monotonic()
        try:
            api = self.client.api
            exec_id = api.exec_create(
                self._container.id, argv, workdir=REPO_DIR, environment=_EXEC_ENV
            )["Id"]
            # Stream instead of buffering: memory stays bounded however much is printed.
            chunks: Any = api.exec_start(exec_id, stream=True, demux=True)
            for out, err in chunks:
                if out:
                    stdout.write(out)
                if err:
                    stderr.write(err)
            exit_code: int = api.exec_inspect(exec_id)["ExitCode"]
        except (DockerException, requests.RequestException) as e:
            raise EnvError(f"exec failed: {e}") from e
        duration = time.monotonic() - started

        return ExecResult(
            stdout=stdout.text(),
            stderr=stderr.text(),
            exit_code=exit_code,
            truncated=stdout.truncated or stderr.truncated,
            # 137 is also an out-of-memory kill; only a timeout if the deadline was reached
            timed_out=exit_code in _TIMEOUT_EXIT_CODES and duration >= timeout,
            duration_s=round(duration, 3),
        )
