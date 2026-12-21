"""Turn a user's folder + bug description (+ optional tests) into a fresh task.

    create_fresh_task(code_dir, issue, tests)   copy into tasks/fresh/<id>/ (dummy-task layout)
    prepare_fresh_task(task_dir)                build the image, probe the tests at base,
                                                write base_commit + fail_to_pass/pass_to_pass

The user's tests are HIDDEN from the agent: they go to hidden_tests/, never into the image,
and are copied in only to verify the fix (same rule as the benchmark tasks). Which tests
reproduce the bug is decided by running them at base, as SWE-bench does:

    fail_to_pass = hidden tests that FAIL at base (they reproduce the bug)
    pass_to_pass = every test that PASSES at base (must keep passing)

No hidden tests, or none failing at base -> the task is unverifiable (fail_to_pass empty):
the agent still solves it, but the result is recorded as not graded.
"""

import json
import re
import secrets
import shutil
from datetime import UTC, datetime
from pathlib import Path

import docker
from pydantic import BaseModel

from grading.custom_grade import PASSING_STATUSES, run_tests
from tasks.dummy_loader import load_dummy_task, read_spec
from tasks.images import build_base_image, build_task_image
from tasks.models import Task

FRESH_ROOT = Path(__file__).parent / "fresh"
IMAGE_REPO = "swe-lite-fresh"
HIDDEN_TESTS_DIR = "tests"  # where tests given from outside the code folder are placed
IGNORED_NAMES = frozenset(
    {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache",
     ".ruff_cache", ".tox", ".idea", ".vscode", ".DS_Store"}
)  # fmt: skip
IGNORED_SUFFIXES = (".pyc", ".pyo")
MAX_REPO_BYTES = 20_000_000


class IntakeError(ValueError):
    pass


class ProbeResult(BaseModel):
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    failing_visible: list[str]  # repo tests already failing at base: ignored when grading
    uncollected: list[str]  # hidden test files pytest could not even collect at base
    base_commit: str

    @property
    def verifiable(self) -> bool:
        return bool(self.fail_to_pass)


# --- ids --------------------------------------------------------------------------------


def slugify(text: str, max_len: int = 40) -> str:
    first = next((line for line in text.splitlines() if line.strip()), "")
    slug = re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_")
    return slug[:max_len].rstrip("_") or "task"


def new_instance_id(issue: str) -> str:
    return f"fresh__{slugify(issue)}-{secrets.token_hex(3)}"


def image_tag(instance_id: str) -> str:
    return f"{IMAGE_REPO}:{instance_id.split('__', 1)[-1]}"


# --- copying ----------------------------------------------------------------------------


def _ignored(rel: Path) -> bool:
    return bool(IGNORED_NAMES.intersection(rel.parts)) or rel.name.endswith(IGNORED_SUFFIXES)


def _files(root: Path) -> list[Path]:
    """Regular files under root (relative paths), minus caches/VCS dirs and symlinks."""
    if root.is_file():
        return [Path(root.name)]
    return [
        p.relative_to(root)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink() and not _ignored(p.relative_to(root))
    ]


def _hidden_layout(code_dir: Path, tests: Path) -> dict[Path, Path]:
    """Source file -> repo-relative path for the hidden tests.

    Tests inside the code folder keep their place (and are removed from the visible repo);
    tests from elsewhere go under tests/.
    """
    base = tests if tests.is_dir() else tests.parent
    layout = {}
    for rel in _files(tests):
        src = base / rel
        try:
            dest = src.resolve().relative_to(code_dir.resolve())
        except ValueError:
            dest = Path(HIDDEN_TESTS_DIR) / (rel if tests.is_dir() else tests.name)
        layout[src] = dest
    return layout


def _toml_value(value: object) -> str:
    return json.dumps(value)  # JSON strings / string arrays are valid TOML


def write_spec(task_dir: Path, **fields: object) -> None:
    lines = [f"{key} = {_toml_value(value)}" for key, value in fields.items()]
    (task_dir / "task.toml").write_text("\n".join(lines) + "\n")


def create_fresh_task(
    code_dir: Path, issue: str, tests: Path | None = None, root: Path = FRESH_ROOT
) -> Path:
    """Copy the user's input into a new task directory; return it. Filesystem only."""
    if not code_dir.is_dir():
        raise IntakeError(f"{code_dir} is not a directory")
    if not issue.strip():
        raise IntakeError("the bug description is empty")
    if tests is not None and not tests.exists():
        raise IntakeError(f"{tests} does not exist")

    hidden = _hidden_layout(code_dir, tests) if tests else {}
    hidden_sources = {src.resolve() for src in hidden}
    repo_files = [
        rel for rel in _files(code_dir) if (code_dir / rel).resolve() not in hidden_sources
    ]
    if not repo_files:
        raise IntakeError(f"{code_dir} has no files to work on")
    size = sum((code_dir / rel).stat().st_size for rel in repo_files)
    if size > MAX_REPO_BYTES:
        raise IntakeError(f"{code_dir} is {size / 1e6:.0f} MB; the limit is 20 MB")
    clashes = sorted(str(d) for d in hidden.values() if d in set(repo_files))
    if clashes:
        raise IntakeError(f"test files would overwrite repo files: {', '.join(clashes)}")
    for src in hidden:
        try:
            src.read_text()
        except UnicodeDecodeError as e:
            raise IntakeError(f"test file {src} is not UTF-8 text") from e

    instance_id = new_instance_id(issue)
    task_dir = root / instance_id.split("__", 1)[1]
    task_dir.mkdir(parents=True)
    for rel in repo_files:
        dest = task_dir / "repo" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(code_dir / rel, dest)
    for src, rel in hidden.items():
        dest = task_dir / "hidden_tests" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    (task_dir / "issue.md").write_text(issue.strip() + "\n")
    write_spec(
        task_dir,
        instance_id=instance_id,
        repo=f"fresh/{code_dir.resolve().name}",
        image=image_tag(instance_id),
        base_commit="",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        fail_to_pass=[],
        pass_to_pass=[],
    )
    return task_dir


# --- probing ----------------------------------------------------------------------------


def split_tests(
    statuses: dict[str, str], hidden_files: list[str]
) -> tuple[list[str], list[str], list[str], list[str]]:
    """(fail_to_pass, pass_to_pass, failing_visible, uncollected) from a run at base.

    Only real node ids (`file::test`) are used: a file-level ERROR means the file didn't
    even collect, and a file id can't be checked test by test after the fix.
    """
    hidden = set(hidden_files)
    f2p, p2p, failing_visible = [], [], []
    for node, status in sorted(statuses.items()):
        if "::" not in node:
            continue
        file = node.split("::", 1)[0]
        if status in PASSING_STATUSES:
            p2p.append(node)
        elif status in {"FAILED", "ERROR"}:
            (f2p if file in hidden else failing_visible).append(node)
    collected = {node.split("::", 1)[0] for node in statuses if "::" in node}
    uncollected = sorted(
        f for f in hidden if f.endswith(".py") and Path(f).name.startswith("test")
        and f not in collected
    )  # fmt: skip
    return f2p, p2p, failing_visible, uncollected


def prepare_fresh_task(task_dir: Path, client: docker.DockerClient | None = None) -> ProbeResult:
    """Build the image, run every test at base, and record the grading lists in task.toml."""
    client = client or docker.from_env()
    spec = read_spec(task_dir)
    build_base_image(client)
    commit = build_task_image(client, task_dir, spec.image)
    task = load_fresh_task(task_dir).model_copy(update={"base_commit": commit})

    run = run_tests(task, "", None, client=client)
    f2p, p2p, failing_visible, uncollected = split_tests(run.statuses, list(task.hidden_test_files))
    fields = spec.model_dump()
    fields.update(base_commit=commit, fail_to_pass=f2p, pass_to_pass=p2p)
    write_spec(task_dir, **fields)
    return ProbeResult(
        fail_to_pass=f2p,
        pass_to_pass=p2p,
        failing_visible=failing_visible,
        uncollected=uncollected,
        base_commit=commit,
    )


def load_fresh_task(task_dir: Path) -> Task:
    return load_dummy_task(task_dir, source="fresh")


def load_fresh_tasks(root: Path = FRESH_ROOT) -> list[Task]:
    """Every prepared fresh task (those with a base_commit), for replaying as an eval set."""
    dirs = sorted(p.parent for p in root.glob("*/task.toml"))
    return [load_fresh_task(d) for d in dirs if read_spec(d).base_commit]
