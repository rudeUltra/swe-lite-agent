"""Static checks on the dummy and sibling task fixtures (no Docker needed).

The behavioural check — fails at base, resolved by gold — is scripts/grade_gold_patches.py.
"""

import re

import pytest

from tasks.dummy_loader import (
    DUMMY_ROOT,
    SIBLINGS_ROOT,
    load_dummy_task,
    load_gold_patch,
    read_spec,
    task_dirs,
)

PREFIX = {DUMMY_ROOT: "dummy", SIBLINGS_ROOT: "sibling"}
DIRS = task_dirs(DUMMY_ROOT) + task_dirs(SIBLINGS_ROOT)
IDS = [f"{d.parent.name}/{d.name}" for d in DIRS]


def _file_of(node_id: str) -> str:
    return node_id.split("::", 1)[0]


def _name_of(node_id: str) -> str:
    return node_id.rsplit("::", 1)[-1]


def test_enough_tasks_with_unique_ids() -> None:
    tasks = [load_dummy_task(d) for d in DIRS]
    assert len(task_dirs(DUMMY_ROOT)) >= 5
    assert len({t.instance_id for t in tasks}) == len(tasks)
    assert len({t.image for t in tasks}) == len(tasks)


@pytest.mark.parametrize("task_dir", DIRS, ids=IDS)
def test_task_is_well_formed(task_dir) -> None:
    task = load_dummy_task(task_dir)
    repo = task_dir / "repo"
    assert task.instance_id == f"{PREFIX[task_dir.parent]}__{task_dir.name}"
    assert task.fail_to_pass, "every task needs at least one fail_to_pass test"
    assert not set(task.fail_to_pass) & set(task.pass_to_pass)

    for node in task.fail_to_pass + task.pass_to_pass:
        path = _file_of(node)
        in_repo = (repo / path).is_file()
        hidden = path in task.hidden_test_files
        assert in_repo != hidden, f"{node}: test file must be in exactly one of repo/, hidden/"
        source = task.hidden_test_files[path] if hidden else (repo / path).read_text()
        assert re.search(rf"^def {re.escape(_name_of(node))}\(", source, re.M), node

    for node in task.fail_to_pass:
        assert _file_of(node) in task.hidden_test_files, f"{node}: f2p tests must be hidden"


@pytest.mark.parametrize("task_dir", DIRS, ids=IDS)
def test_hidden_tests_do_not_leak(task_dir) -> None:
    task = load_dummy_task(task_dir)
    for path in task.hidden_test_files:
        assert not (task_dir / "repo" / path).exists(), f"hidden test {path} is in repo/"
        assert path.rsplit("/", 1)[-1] not in task.problem_statement
    for node in task.fail_to_pass:
        assert _name_of(node) not in task.problem_statement


@pytest.mark.parametrize("task_dir", DIRS, ids=IDS)
def test_gold_patch_touches_only_source(task_dir) -> None:
    task = load_dummy_task(task_dir)
    touched = re.findall(r"^diff --git a/(\S+) b/", load_gold_patch(task_dir), re.M)
    assert touched
    for path in touched:
        assert path not in task.hidden_test_files
        assert not path.startswith("tests/"), f"gold patch edits a test file: {path}"


def test_every_sibling_mirrors_a_dummy_task() -> None:
    dummy_ids = {load_dummy_task(d).instance_id for d in task_dirs(DUMMY_ROOT)}
    siblings = [read_spec(d) for d in task_dirs(SIBLINGS_ROOT)]
    assert len(siblings) == len(dummy_ids)
    assert {s.sibling_of for s in siblings} == dummy_ids  # one sibling per bug class
