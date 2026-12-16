"""Integration tests for DockerEnvironment (need Docker + images from build_dummy_images.py).

Run only these:  uv run pytest -m docker
Skip them:       uv run pytest -m "not docker"
"""

import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import docker
import pytest
from docker.errors import DockerException, ImageNotFound

from env.base import EnvError, SandboxLimits
from env.docker_env import LABEL, DockerEnvironment
from grading.custom_grade import grade
from tasks.dummy_loader import DUMMY_ROOT, load_dummy_task, load_gold_patch, task_dirs
from tasks.models import Task

pytestmark = pytest.mark.docker

PAGINATE = DUMMY_ROOT / "paginate_last_page"


def _changed_files(patch: str) -> list[str]:
    return re.findall(r"^diff --git a/(\S+) b/", patch, re.M)


@pytest.fixture(scope="module")
def client() -> docker.DockerClient:
    try:
        c = docker.from_env()
        c.ping()
    except DockerException:
        pytest.skip("Docker is not available")
    try:
        c.images.get(load_dummy_task(PAGINATE).image)
    except ImageNotFound:
        pytest.skip("dummy images not built: run scripts/build_dummy_images.py")
    return c


@pytest.fixture
def task() -> Task:
    return load_dummy_task(PAGINATE)


@pytest.fixture
def env(client: docker.DockerClient, task: Task) -> Iterator[DockerEnvironment]:
    with DockerEnvironment(client=client) as e:
        e.start(task)
        yield e


# --- lifecycle -------------------------------------------------------------------------


def test_starts_at_base_commit(env: DockerEnvironment, task: Task) -> None:
    res = env.exec("git rev-parse HEAD && git status --porcelain")
    assert res.stdout.split() == [task.base_commit]


def test_stop_removes_container_and_is_idempotent(client: docker.DockerClient, task: Task) -> None:
    env = DockerEnvironment(client=client)
    env.start(task)
    assert client.containers.list(filters={"label": f"{LABEL}={task.instance_id}"})
    env.stop()
    env.stop()
    assert not client.containers.list(all=True, filters={"label": f"{LABEL}={task.instance_id}"})
    with pytest.raises(EnvError):
        env.exec("true")


def test_wrong_base_commit_is_an_env_error(client: docker.DockerClient, task: Task) -> None:
    bad = task.model_copy(update={"base_commit": "0" * 40})
    with pytest.raises(EnvError), DockerEnvironment(client=client) as env:
        env.start(bad)


# --- exec --------------------------------------------------------------------------------


def test_exec_captures_stdout_stderr_and_exit_code(env: DockerEnvironment) -> None:
    res = env.exec("echo out; echo err >&2; exit 3")
    assert (res.stdout, res.stderr, res.exit_code) == ("out\n", "err\n", 3)
    assert not res.timed_out and not res.truncated


def test_exec_is_stateless(env: DockerEnvironment) -> None:
    env.exec("cd /tmp && export FOO=bar")
    assert env.exec("pwd; echo ${FOO:-unset}").stdout.split() == ["/testbed", "unset"]


def test_timeout_kills_command_and_its_pipeline(env: DockerEnvironment) -> None:
    res = env.exec("sleep 60 | cat", timeout=1)
    assert res.timed_out
    assert res.duration_s < 10


def test_output_is_capped_keeping_head_and_tail(env: DockerEnvironment) -> None:
    res = env.exec("echo START; yes filler | head -c 3000000; echo; echo END")
    assert res.truncated
    assert len(res.stdout) < env.limits.max_output_bytes + 200
    assert res.stdout.startswith("START")
    assert res.stdout.rstrip().endswith("END")


def test_no_network(env: DockerEnvironment) -> None:
    cmd = "import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)"
    res = env.exec(f"python -c {shlex.quote(cmd)}")
    assert res.exit_code != 0
    assert "unreachable" in res.stderr.lower()


def test_memory_limit(client: docker.DockerClient, task: Task) -> None:
    limits = SandboxLimits(mem_limit="128m")
    with DockerEnvironment(limits, client=client) as env:
        env.start(task)
        res = env.exec('python -c "x = bytearray(512 * 1024 * 1024)"', timeout=30)
    assert res.exit_code != 0
    assert not res.timed_out  # killed for memory, not time


# --- read_file / diff ---------------------------------------------------------------------


def test_read_file(env: DockerEnvironment) -> None:
    assert "def total_pages" in env.read_file("pager/paginate.py")
    assert "def total_pages" in env.read_file("/testbed/pager/paginate.py")
    with pytest.raises(FileNotFoundError):
        env.read_file("nope.py")
    with pytest.raises(IsADirectoryError):
        env.read_file("pager")


def test_diff_is_empty_at_start(env: DockerEnvironment) -> None:
    assert env.diff() == ""


def test_diff_includes_new_files_and_ignores_pycache(env: DockerEnvironment) -> None:
    env.exec("echo 'print(1)' > reproduce.py && python -m pytest -q -p no:cacheprovider")
    env.exec("mkdir -p pager/__pycache__ && touch pager/__pycache__/junk.pyc")
    assert _changed_files(env.diff()) == ["reproduce.py"]


# --- Milestone 1 "done when": a fix made through exec() yields a gradeable diff ----------


def test_manual_fix_via_exec_resolves(env: DockerEnvironment, task: Task) -> None:
    """Fix the bug the way an agent would (sed through exec), then grade env.diff()."""
    old = "max(1, n_items // per_page)"
    new = "max(1, -(-n_items // per_page))"
    res = env.exec(f"sed -i 's|{old}|{new}|' pager/paginate.py")
    assert res.exit_code == 0

    patch = env.diff()
    assert _changed_files(patch) == ["pager/paginate.py"]
    assert grade(task, patch).resolved


@pytest.mark.parametrize("task_dir", task_dirs(), ids=lambda p: Path(p).name)
def test_gold_fix_via_exec_round_trips(client: docker.DockerClient, task_dir: Path) -> None:
    """For every dummy task: apply the gold fix inside the sandbox, diff, grade -> resolved."""
    task = load_dummy_task(task_dir)
    gold = load_gold_patch(task_dir)
    with DockerEnvironment(client=client) as env:
        env.start(task)
        res = env.exec(
            f"cat > /tmp/fix.patch <<'__GOLD__'\n{gold}__GOLD__\ngit apply /tmp/fix.patch"
        )
        assert res.exit_code == 0, res.stderr
        patch = env.diff()
    assert sorted(_changed_files(patch)) == sorted(_changed_files(gold))
    assert grade(task, patch, client=client).resolved


# --- Milestone 5: write_file and the new tools in a real sandbox -------------------------


def test_write_file_creates_nested_and_preserves_mode(env: DockerEnvironment) -> None:
    env.write_file("pkg/new/deep.py", "x = 1\n")
    assert env.read_file("pkg/new/deep.py") == "x = 1\n"
    env.exec("printf '#!/bin/sh\\necho hi\\n' > run.sh && chmod 755 run.sh && git add run.sh")
    env.write_file("run.sh", "#!/bin/sh\necho bye\n")
    assert env.exec("stat -c %a run.sh").stdout.strip() == "755"
    assert "old mode" not in env.diff()  # content change only, no mode change


def _tool(name: str, lint: bool = False):
    from agent.config import ExperimentConfig
    from tools.registry import build_tools

    cfg = ExperimentConfig(name="t", model="m", tools=[name] if name != "bash" else ["bash"],
                           lint_after_edit=lint)  # fmt: skip
    return build_tools(cfg)[0]


def _call(env: DockerEnvironment, tool, **args: object) -> str:
    import asyncio

    from agent.budget import Budget
    from agent.ctx import Ctx

    return asyncio.run(tool.fn(tool.params.model_validate(args), Ctx(Budget(1.0), env)))


def test_edit_tool_with_lint_in_sandbox(env: DockerEnvironment, task: Task) -> None:
    edit = _tool("edit_file", lint=True)
    broken = _call(env, edit, path="pager/paginate.py",
                   old_str="    return max(1, n_items // per_page)",
                   new_str="    return max(1, n_items // per_page")  # fmt: skip
    assert broken.startswith("ERROR: edit not applied"), broken
    assert env.diff() == ""  # rejected edit left nothing behind

    fixed = _call(env, edit, path="pager/paginate.py",
                  old_str="    return max(1, n_items // per_page)",
                  new_str="    return max(1, -(-n_items // per_page))")  # fmt: skip
    assert fixed.startswith("Edited pager/paginate.py"), fixed
    assert grade(task, env.diff()).resolved


def test_run_tests_tool_in_sandbox(env: DockerEnvironment) -> None:
    out = _call(env, _tool("run_tests"), tests=["tests/test_paginate.py"])
    assert out.startswith("exit_code: 0\nsummary: 5 passed"), out
    env.exec("sed -i 's/return max(1, n_items \\/\\/ per_page)/return 0/' pager/paginate.py")
    out = _call(env, _tool("run_tests"), keyword="exact_multiple or empty")
    assert "failed" in out and "first failure:" in out, out


def test_find_symbol_tool_in_sandbox(env: DockerEnvironment) -> None:
    out = _call(env, _tool("find_symbol"), name="total_pages")
    assert "pager/paginate.py" in out and "def total_pages" in out, out
    assert "tests/test_paginate.py" in out
