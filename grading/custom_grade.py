"""Custom grader for tasks the official SWE-bench harness doesn't grade (dummy + fresh tasks).

Mirrors the harness: fresh container from the task image -> apply the patch -> add the
hidden tests -> run fail_to_pass + pass_to_pass -> resolved iff every one passes.

Deliberately independent of env/: the grader must not share code (or a container) with
the sandbox the agent worked in.
"""

import io
import re
import tarfile

import docker
from pydantic import BaseModel

from tasks.models import Task

# Same convention as the SWE-bench harness: an expected failure counts as passing.
PASSING_STATUSES = frozenset({"PASSED", "XFAIL"})

# `pytest -rA` short-summary lines, e.g. "FAILED tests/test_x.py::test_y - AssertionError"
_SUMMARY_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)")

REPO_DIR = "/testbed"
PATCH_PATH = "/tmp/model.patch"


class GradeResult(BaseModel):
    instance_id: str
    resolved: bool
    patch_applied: bool
    fail_to_pass: dict[str, bool]  # node id -> passed
    pass_to_pass: dict[str, bool]
    log: str


def parse_pytest_report(output: str) -> dict[str, str]:
    """Map pytest node id -> status from `pytest -rA` output.

    Tests that never ran (collection error, missing file, timeout) are simply absent,
    which callers treat as not passing. Node ids containing spaces are not supported.
    """
    statuses: dict[str, str] = {}
    for line in output.splitlines():
        if m := _SUMMARY_LINE.match(line):
            statuses[m.group(2)] = m.group(1)
    return statuses


def _text(output: object) -> str:
    """exec_run output (bytes when not streaming) as text."""
    assert isinstance(output, bytes)
    return output.decode(errors="replace")


def _tar_files(files: dict[str, str]) -> bytes:
    """Build a tar archive of {absolute path: text} for Container.put_archive('/')."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name=path.lstrip("/"))
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class PytestRun(BaseModel):
    patch_applied: bool
    statuses: dict[str, str]  # pytest node id -> PASSED / FAILED / ERROR / ...
    log: str


def run_tests(
    task: Task,
    patch: str,
    test_ids: list[str] | None,
    *,
    test_timeout_s: int = 300,
    mem_limit: str = "1g",
    client: docker.DockerClient | None = None,
) -> PytestRun:
    """Fresh container at base: apply `patch`, add the hidden tests, run pytest.

    `test_ids=None` runs the whole suite (used to probe a fresh task at base).
    """
    client = client or docker.from_env()
    container = client.containers.run(
        task.image,
        command="sleep infinity",
        detach=True,
        network_disabled=True,
        mem_limit=mem_limit,
        working_dir=REPO_DIR,
    )
    log: list[str] = []
    try:
        if patch.strip():
            container.put_archive("/", _tar_files({PATCH_PATH: patch}))
            res = container.exec_run(["git", "apply", "--verbose", PATCH_PATH], workdir=REPO_DIR)
            log.append(f"$ git apply (exit {res.exit_code})\n{_text(res.output)}")
            if res.exit_code != 0:
                return PytestRun(patch_applied=False, statuses={}, log="\n".join(log))

        if task.hidden_test_files:
            container.put_archive(
                "/",
                _tar_files({f"{REPO_DIR}/{p}": c for p, c in task.hidden_test_files.items()}),
            )

        cmd = [
            "timeout", str(test_timeout_s),
            "python", "-m", "pytest", "-rA", "-p", "no:cacheprovider",
            "--continue-on-collection-errors",
            *(test_ids or []),
        ]  # fmt: skip
        res = container.exec_run(cmd, workdir=REPO_DIR)
        output = _text(res.output)
        log.append(f"$ pytest (exit {res.exit_code})\n{output}")
        return PytestRun(
            patch_applied=True, statuses=parse_pytest_report(output), log="\n".join(log)
        )
    finally:
        container.remove(force=True)


def grade(
    task: Task,
    patch: str,
    *,
    test_timeout_s: int = 300,
    mem_limit: str = "1g",
    client: docker.DockerClient | None = None,
) -> GradeResult:
    run = run_tests(
        task,
        patch,
        [*task.fail_to_pass, *task.pass_to_pass],
        test_timeout_s=test_timeout_s,
        mem_limit=mem_limit,
        client=client,
    )
    f2p = {t: run.statuses.get(t) in PASSING_STATUSES for t in task.fail_to_pass}
    p2p = {t: run.statuses.get(t) in PASSING_STATUSES for t in task.pass_to_pass}
    return GradeResult(
        instance_id=task.instance_id,
        resolved=run.patch_applied and all(f2p.values()) and all(p2p.values()),
        patch_applied=run.patch_applied,
        fail_to_pass=f2p,
        pass_to_pass=p2p,
        log=run.log,
    )
