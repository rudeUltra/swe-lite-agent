"""Build a task's Docker image: its repo/ committed at /testbed on top of the shared base.

Used for both the hand-written dummy tasks (scripts/build_dummy_images.py) and user-given
fresh tasks (scripts/solve.py). Only repo/ goes into the build context: hidden tests and the
gold patch never enter the image.
"""

import io
import tarfile
from pathlib import Path

import docker

DOCKER_DIR = Path(__file__).resolve().parent.parent / "dockerfiles"
BASE_TAG = "swe-lite-dummy-base:latest"
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def build_context(task_dir: Path) -> io.BytesIO:
    """Tar of the task Dockerfile + repo/ only."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(DOCKER_DIR / "dummy-task.Dockerfile", arcname="Dockerfile")
        repo = task_dir / "repo"
        for path in sorted(repo.rglob("*")):
            if path.is_file() and not SKIP_PARTS.intersection(path.parts):
                tar.add(path, arcname=f"repo/{path.relative_to(repo).as_posix()}")
    buf.seek(0)
    return buf


def build_base_image(client: docker.DockerClient) -> None:
    client.images.build(
        path=str(DOCKER_DIR), dockerfile="dummy-base.Dockerfile", tag=BASE_TAG, rm=True
    )


def build_task_image(client: docker.DockerClient, task_dir: Path, tag: str) -> str:
    """Build the image for one task directory; return the base commit inside it."""
    client.images.build(
        fileobj=build_context(task_dir),
        custom_context=True,
        tag=tag,
        buildargs={"BASE_IMAGE": BASE_TAG},
        rm=True,
    )
    out = client.containers.run(tag, ["git", "-C", "/testbed", "rev-parse", "HEAD"], remove=True)
    assert isinstance(out, bytes)
    return out.decode().strip()
