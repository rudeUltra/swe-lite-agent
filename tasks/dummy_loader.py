"""Load the hand-written dummy tasks in tasks/dummy/ (local dev, no SWE-bench images needed).

Layout of one task directory:

    <task_dir>/
      task.toml        instance_id, repo, image, base_commit, fail_to_pass, pass_to_pass
      issue.md         problem statement shown to the agent
      repo/            the project at its buggy state (baked into the image at /testbed)
      hidden_tests/    repo-relative test files added only at grading time
      gold.patch       reference fix, used to validate the task itself
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel

from tasks.models import Task

DUMMY_ROOT = Path(__file__).parent / "dummy"


class DummyTaskSpec(BaseModel):
    """Schema of task.toml."""

    instance_id: str
    repo: str
    image: str
    base_commit: str = ""  # filled in by scripts/build_dummy_images.py
    fail_to_pass: list[str]
    pass_to_pass: list[str]


def task_dirs(root: Path = DUMMY_ROOT) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/task.toml"))


def read_spec(task_dir: Path) -> DummyTaskSpec:
    with (task_dir / "task.toml").open("rb") as f:
        return DummyTaskSpec.model_validate(tomllib.load(f))


def _read_tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): p.read_text()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def load_dummy_task(task_dir: Path) -> Task:
    spec = read_spec(task_dir)
    return Task(
        instance_id=spec.instance_id,
        repo=spec.repo,
        base_commit=spec.base_commit,
        problem_statement=(task_dir / "issue.md").read_text(),
        image=spec.image,
        source="dummy",
        gold_patch=load_gold_patch(task_dir),
        fail_to_pass=spec.fail_to_pass,
        pass_to_pass=spec.pass_to_pass,
        hidden_test_files=_read_tree(task_dir / "hidden_tests"),
    )


def load_dummy_tasks(root: Path = DUMMY_ROOT) -> list[Task]:
    return [load_dummy_task(d) for d in task_dirs(root)]


def load_gold_patch(task_dir: Path) -> str:
    return (task_dir / "gold.patch").read_text()
