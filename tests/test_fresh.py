"""User-given fresh tasks: intake, probe split, loading, grading skip, and (Docker) end to end."""

import os
import re
from collections.abc import Iterator
from pathlib import Path

import docker
import pytest
from docker.errors import DockerException

from grading.batch_grade import grade_run
from grading.custom_grade import GradeResult, grade
from runner.results import RESULTS_FILE, append_jsonl, load_rows
from tasks.dummy_loader import read_spec
from tasks.fresh_intake import (
    IntakeError,
    create_fresh_task,
    image_tag,
    load_fresh_task,
    load_fresh_tasks,
    new_instance_id,
    prepare_fresh_task,
    slugify,
    split_tests,
    write_spec,
)
from tests.test_summary_and_grading import row

BUGGY = """\
def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]
"""
VISIBLE_TEST = "from stats import median\n\n\ndef test_odd():\n    assert median([3, 1, 2]) == 2\n"
HIDDEN_TEST = (
    "from stats import median\n\n\ndef test_even():\n    assert median([4, 1, 3, 2]) == 2.5\n"
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    code = tmp_path / "stats_project"
    (code / "tests").mkdir(parents=True)
    (code / "stats.py").write_text(BUGGY)
    (code / "tests" / "test_odd.py").write_text(VISIBLE_TEST)
    (code / ".git").mkdir()
    (code / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (code / "__pycache__").mkdir()
    (code / "__pycache__" / "stats.cpython-312.pyc").write_bytes(b"\x00")
    return code


@pytest.fixture
def outside_test(tmp_path: Path) -> Path:
    path = tmp_path / "test_even.py"
    path.write_text(HIDDEN_TEST)
    return path


# --- ids --------------------------------------------------------------------------------


def test_ids_are_slugged_from_the_first_line() -> None:
    assert slugify("\n  Median is WRONG for even-length lists!\nmore") == (
        "median_is_wrong_for_even_length_lists"
    )
    assert slugify("???") == "task"
    assert len(slugify("x" * 100)) == 40
    iid = new_instance_id("Median bug")
    assert re.fullmatch(r"fresh__median_bug-[0-9a-f]{6}", iid)
    assert new_instance_id("Median bug") != iid
    assert image_tag(iid) == f"swe-lite-fresh:{iid.split('__')[1]}"


# --- intake -----------------------------------------------------------------------------


def test_intake_copies_code_and_hides_outside_tests(
    tmp_path: Path, project: Path, outside_test: Path
) -> None:
    task_dir = create_fresh_task(project, "Median is wrong\n", outside_test, root=tmp_path / "f")
    files = sorted(p.relative_to(task_dir).as_posix() for p in task_dir.rglob("*") if p.is_file())
    assert files == [
        "hidden_tests/tests/test_even.py",
        "issue.md",
        "repo/stats.py",
        "repo/tests/test_odd.py",
        "task.toml",
    ]  # .git and __pycache__ are not copied
    spec = read_spec(task_dir)
    assert spec.instance_id.startswith("fresh__median_is_wrong-")
    assert spec.image == image_tag(spec.instance_id)
    assert spec.base_commit == "" and spec.fail_to_pass == [] and spec.created_at

    task = load_fresh_task(task_dir)
    assert task.source == "fresh"
    assert task.problem_statement == "Median is wrong\n"
    assert task.hidden_test_files == {"tests/test_even.py": HIDDEN_TEST}
    assert task.gold_patch == ""


def test_tests_inside_the_code_folder_keep_their_place_but_are_hidden(
    tmp_path: Path, project: Path
) -> None:
    (project / "tests" / "test_even.py").write_text(HIDDEN_TEST)
    task_dir = create_fresh_task(
        project, "bug", project / "tests" / "test_even.py", root=tmp_path / "f"
    )
    assert (task_dir / "hidden_tests" / "tests" / "test_even.py").is_file()
    assert not (task_dir / "repo" / "tests" / "test_even.py").exists()  # agent can't see it
    assert (task_dir / "repo" / "tests" / "test_odd.py").is_file()


def test_a_tests_folder_is_copied_whole(tmp_path: Path, project: Path) -> None:
    suite = tmp_path / "suite"
    (suite / "unit").mkdir(parents=True)
    (suite / "unit" / "test_even.py").write_text(HIDDEN_TEST)
    (suite / "conftest.py").write_text("")
    task = load_fresh_task(create_fresh_task(project, "bug", suite, root=tmp_path / "f"))
    assert set(task.hidden_test_files) == {"tests/unit/test_even.py", "tests/conftest.py"}


def test_symlinks_are_not_followed(tmp_path: Path, project: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("host file")
    os.symlink(secret, project / "link.txt")
    task_dir = create_fresh_task(project, "bug", root=tmp_path / "f")
    assert not (task_dir / "repo" / "link.txt").exists()


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        (lambda p: None, "is not a directory"),
        (lambda p: p.mkdir(), "no files"),
    ],
)
def test_intake_rejects_bad_folders(tmp_path: Path, setup: object, message: str) -> None:
    code = tmp_path / "code"
    setup(code)  # type: ignore[operator]
    with pytest.raises(IntakeError, match=message):
        create_fresh_task(code, "bug", root=tmp_path / "f")


def test_intake_rejects_empty_issue_and_clashing_tests(tmp_path: Path, project: Path) -> None:
    with pytest.raises(IntakeError, match="empty"):
        create_fresh_task(project, "  \n", root=tmp_path / "f")
    clash = tmp_path / "test_odd.py"  # would land on repo/tests/test_odd.py
    clash.write_text(HIDDEN_TEST)
    with pytest.raises(IntakeError, match="overwrite"):
        create_fresh_task(project, "bug", clash, root=tmp_path / "f")
    assert not (tmp_path / "f").exists()  # nothing half-written


# --- probe split ------------------------------------------------------------------------


def test_split_tests_at_base() -> None:
    statuses = {
        "tests/test_even.py::test_even": "FAILED",  # hidden, fails: reproduces the bug
        "tests/test_even.py::test_empty": "PASSED",  # hidden, passes: must keep passing
        "tests/test_odd.py::test_odd": "PASSED",
        "tests/test_odd.py::test_flaky": "FAILED",  # visible and already failing: ignored
        "tests/test_odd.py::test_skip": "SKIPPED",
        "tests/test_broken.py": "ERROR",  # hidden file that doesn't collect
    }
    f2p, p2p, failing_visible, uncollected = split_tests(
        statuses, ["tests/test_even.py", "tests/test_broken.py", "tests/conftest.py"]
    )
    assert f2p == ["tests/test_even.py::test_even"]
    assert p2p == ["tests/test_even.py::test_empty", "tests/test_odd.py::test_odd"]
    assert failing_visible == ["tests/test_odd.py::test_flaky"]
    assert uncollected == ["tests/test_broken.py"]


def test_spec_round_trip_and_unprepared_tasks_are_not_loaded(tmp_path: Path) -> None:
    for name, commit in [("ready", "abc123"), ("pending", "")]:
        d = tmp_path / name
        (d / "repo").mkdir(parents=True)
        (d / "issue.md").write_text('Bug with "quotes" and \\ backslash\n')
        write_spec(
            d,
            instance_id=f"fresh__{name}",
            repo="fresh/x",
            image="img",
            base_commit=commit,
            fail_to_pass=["tests/t.py::test_a[x-1]"],
            pass_to_pass=[],
        )
    tasks = load_fresh_tasks(tmp_path)
    assert [t.instance_id for t in tasks] == ["fresh__ready"]
    assert tasks[0].fail_to_pass == ["tests/t.py::test_a[x-1]"]


# --- grading ----------------------------------------------------------------------------


def test_unverifiable_tasks_are_left_ungraded(tmp_path: Path) -> None:
    patch = tmp_path / "x.patch"
    patch.write_text("diff --git a/x b/x\n")
    append_jsonl(tmp_path / RESULTS_FILE, row("fresh__a", 0, patch_path=str(patch)))
    task_dir = tmp_path / "t"
    (task_dir / "repo").mkdir(parents=True)
    (task_dir / "issue.md").write_text("bug\n")
    write_spec(task_dir, instance_id="fresh__a", repo="r", image="i", base_commit="b",
               fail_to_pass=[], pass_to_pass=["t::p"])  # fmt: skip

    def never(t: object, p: str) -> GradeResult:
        raise AssertionError("an unverifiable task must not be graded")

    assert grade_run(tmp_path, {"fresh__a": load_fresh_task(task_dir)}, grade_fn=never) == []
    assert load_rows(tmp_path)[0].resolved is None


# --- Docker: intake -> image -> probe -> grade ------------------------------------------


@pytest.fixture
def client() -> Iterator[docker.DockerClient]:
    try:
        c = docker.from_env()
        c.ping()
    except DockerException:
        pytest.skip("Docker is not available")
    yield c


@pytest.mark.docker
def test_fresh_task_end_to_end_in_docker(
    tmp_path: Path, project: Path, outside_test: Path, client: docker.DockerClient
) -> None:
    task_dir = create_fresh_task(project, "Median is wrong", outside_test, root=tmp_path / "f")
    try:
        probe = prepare_fresh_task(task_dir, client)
        assert probe.fail_to_pass == ["tests/test_even.py::test_even"]
        assert probe.pass_to_pass == ["tests/test_odd.py::test_odd"]
        assert probe.verifiable and not probe.uncollected

        task = load_fresh_task(task_dir)
        assert task.base_commit == probe.base_commit
        # the hidden test is not in the image the agent works in
        out = client.containers.run(task.image, ["ls", "tests"], remove=True)
        assert isinstance(out, bytes) and out.decode().split() == ["test_odd.py"]

        assert not grade(task, "", client=client).resolved
        fix = (
            "diff --git a/stats.py b/stats.py\n--- a/stats.py\n+++ b/stats.py\n"
            "@@ -1,3 +1,6 @@\n def median(xs):\n     xs = sorted(xs)\n"
            "-    return xs[len(xs) // 2]\n"
            "+    n = len(xs)\n+    if n % 2:\n+        return xs[n // 2]\n"
            "+    return (xs[n // 2 - 1] + xs[n // 2]) / 2\n"
        )
        assert grade(task, fix, client=client).resolved
    finally:
        client.images.remove(read_spec(task_dir).image, force=True)
