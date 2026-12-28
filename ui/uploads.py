"""Files uploaded from the browser (folder picker / drag-and-drop) -> a local directory.

The browser sends relative paths (`webkitRelativePath`, e.g. "stats/tests/test_x.py") and
base64 content. Paths are untrusted: absolute paths, `..`, and empty parts are rejected so an
upload can never write outside its own temporary directory.
"""

import base64
import binascii
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

MAX_FILES = 2_000
MAX_BYTES = 20_000_000  # same limit as tasks/fresh_intake.py
SKIP_PARTS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"})


class UploadedFile(BaseModel):
    path: str  # relative, "/"-separated
    data: str  # base64


class UploadError(ValueError):
    pass


def safe_relative(path: str) -> PurePosixPath | None:
    """The path as a safe relative path, or None if it should be skipped (caches, VCS)."""
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or not p.parts or any(part in {"", ".", ".."} for part in p.parts):
        raise UploadError(f"unsafe path in upload: {path!r}")
    if SKIP_PARTS.intersection(p.parts):
        return None
    return p


def strip_common_root(paths: list[PurePosixPath]) -> list[PurePosixPath]:
    """A picked folder "stats" arrives as stats/a.py, stats/b.py: drop that shared top folder."""
    if len(paths) > 0 and all(len(p.parts) > 1 for p in paths):
        top = {p.parts[0] for p in paths}
        if len(top) == 1:
            return [PurePosixPath(*p.parts[1:]) for p in paths]
    return paths


def write_upload(files: list[UploadedFile], dest: Path) -> int:
    """Write the files under dest; return how many were written."""
    if len(files) > MAX_FILES:
        raise UploadError(f"too many files ({len(files)} > {MAX_FILES})")
    kept: list[tuple[PurePosixPath, bytes]] = []
    total = 0
    for f in files:
        rel = safe_relative(f.path)
        if rel is None:
            continue
        try:
            content = base64.b64decode(f.data, validate=True)
        except (binascii.Error, ValueError) as e:
            raise UploadError(f"{f.path}: not valid base64") from e
        total += len(content)
        if total > MAX_BYTES:
            raise UploadError("upload is larger than 20 MB")
        kept.append((rel, content))
    if not kept:
        raise UploadError("no files to upload")
    for rel, (_, content) in zip(strip_common_root([r for r, _ in kept]), kept, strict=True):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return len(kept)
