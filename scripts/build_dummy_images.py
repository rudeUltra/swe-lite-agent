"""Build the Docker images for the dummy tasks and record each task's base_commit.

uv run python scripts/build_dummy_images.py            # build all
uv run python scripts/build_dummy_images.py --update   # also rewrite base_commit on mismatch
"""

import io
import re
import tarfile
from pathlib import Path
from typing import Annotated

import docker
import typer

from tasks.dummy_loader import DUMMY_ROOT, read_spec, task_dirs

DOCKER_DIR = Path(__file__).resolve().parent.parent / "dockerfiles"
BASE_TAG = "swe-lite-dummy-base:latest"
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def _build_context(task_dir: Path) -> io.BytesIO:
    """Tar of the task Dockerfile + repo/ only (hidden tests and gold patch stay out)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(DOCKER_DIR / "dummy-task.Dockerfile", arcname="Dockerfile")
        repo = task_dir / "repo"
        for path in sorted(repo.rglob("*")):
            if path.is_file() and not SKIP_PARTS.intersection(path.parts):
                tar.add(path, arcname=f"repo/{path.relative_to(repo).as_posix()}")
    buf.seek(0)
    return buf


def _set_base_commit(task_dir: Path, commit: str) -> None:
    toml_path = task_dir / "task.toml"
    text = toml_path.read_text()
    new, n = re.subn(r'(?m)^base_commit = ".*"$', f'base_commit = "{commit}"', text)
    if n != 1:
        raise typer.BadParameter(f"{toml_path}: expected exactly one base_commit line")
    toml_path.write_text(new)


def main(
    root: Path = DUMMY_ROOT,
    update: Annotated[bool, typer.Option(help="Overwrite a mismatched base_commit.")] = False,
) -> None:
    client = docker.from_env()
    typer.echo(f"building {BASE_TAG}")
    client.images.build(
        path=str(DOCKER_DIR), dockerfile="dummy-base.Dockerfile", tag=BASE_TAG, rm=True
    )

    mismatches = 0
    for task_dir in task_dirs(root):
        spec = read_spec(task_dir)
        client.images.build(
            fileobj=_build_context(task_dir),
            custom_context=True,
            tag=spec.image,
            buildargs={"BASE_IMAGE": BASE_TAG},
            rm=True,
        )
        out = client.containers.run(
            spec.image, ["git", "-C", "/testbed", "rev-parse", "HEAD"], remove=True
        )
        commit = out.decode().strip()

        if spec.base_commit == commit:
            status = "ok"
        elif not spec.base_commit or update:
            _set_base_commit(task_dir, commit)
            status = "base_commit written"
        else:
            status = f"MISMATCH (task.toml has {spec.base_commit[:12]}; rerun with --update)"
            mismatches += 1
        typer.echo(f"{spec.image:45} {commit[:12]}  {status}")

    raise typer.Exit(1 if mismatches else 0)


if __name__ == "__main__":
    typer.run(main)
