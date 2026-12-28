"""FastAPI app for the local UI: a JSON API over ui.backend + one static page.

Local-only by design (the server can read local folders and runs Docker):
  - binds to 127.0.0.1 (scripts/serve_ui.py),
  - rejects any Host header that isn't localhost (blocks DNS-rebinding attacks),
  - state-changing requests must be JSON from our own origin: a web page on another site
    can't send JSON cross-origin without a CORS preflight, which this app never allows.
"""

import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from runner.results import RunConfigMismatch
from tasks.fresh_intake import IntakeError
from ui.backend import TaskDetail, TaskSummary
from ui.uploads import UploadedFile, UploadError, write_upload

STATIC = Path(__file__).with_name("static")
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})


class BackendLike(Protocol):
    def configs(self) -> list[str]: ...
    def start(self, issue: str, config: str, code_dir: Path, tests: Path | None) -> str: ...
    async def review(self, thread_id: str, approved: bool, comments: str) -> None: ...
    async def resume(self, thread_id: str) -> None: ...
    async def list_tasks(self) -> list[TaskSummary]: ...
    async def get_task(self, thread_id: str) -> TaskDetail: ...
    async def trajectory_page(self, thread_id: str) -> str: ...
    async def shutdown(self) -> None: ...


class NewTask(BaseModel):
    issue: str = Field(min_length=1)
    config: str = "user"
    code_path: str | None = None
    code_files: list[UploadedFile] = []
    tests_path: str | None = None
    tests_files: list[UploadedFile] = []


class ReviewAnswer(BaseModel):
    approved: bool
    comments: str = ""


BackendFactory = Callable[[], Awaitable[tuple[BackendLike | None, str | None, Any]]]


def _local_path(raw: str, what: str) -> Path:
    path = Path(raw).expanduser()
    if not path.exists():
        raise HTTPException(400, f"{what}: {path} does not exist")
    return path


def create_app(open_backend: BackendFactory, results_dir: Path) -> FastAPI:
    """open_backend() -> (backend or None, error message, closer). Tests pass a fake."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        backend, error, closer = await open_backend()
        app.state.backend, app.state.backend_error = backend, error
        try:
            yield
        finally:
            if backend is not None:
                await backend.shutdown()
            if closer is not None:
                await closer()

    app = FastAPI(title="swe-lite", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def local_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if (request.url.hostname or "") not in LOCAL_HOSTS:
            return JSONResponse({"detail": "local access only"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
            if not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "JSON body required"}, status_code=415)
        return await call_next(request)

    def backend(request: Request) -> BackendLike:
        b = request.app.state.backend
        if b is None:
            raise HTTPException(503, request.app.state.backend_error or "backend unavailable")
        return b

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        b = request.app.state.backend
        return {
            "ok": b is not None,
            "error": request.app.state.backend_error,
            "configs": b.configs() if b is not None else [],
        }

    @app.get("/api/tasks")
    async def list_tasks(request: Request) -> list[TaskSummary]:
        return await backend(request).list_tasks()

    @app.get("/api/tasks/{thread_id}")
    async def get_task(thread_id: str, request: Request) -> TaskDetail:
        try:
            return await backend(request).get_task(thread_id)
        except KeyError as e:
            raise HTTPException(404, f"no task {thread_id}") from e

    @app.post("/api/tasks")
    async def new_task(body: NewTask, request: Request) -> dict[str, str]:
        b = backend(request)
        if bool(body.code_path) == bool(body.code_files):
            raise HTTPException(400, "give either a local code path or uploaded files")
        if body.tests_path and body.tests_files:
            raise HTTPException(400, "give either a tests path or uploaded tests, not both")
        with tempfile.TemporaryDirectory(prefix="swe-lite-upload-") as tmp:
            try:
                if body.code_files:
                    code = Path(tmp) / "code"
                    write_upload(body.code_files, code)
                else:
                    code = _local_path(body.code_path or "", "code")
                tests: Path | None = None
                if body.tests_files:
                    tests = Path(tmp) / "tests"
                    write_upload(body.tests_files, tests)
                elif body.tests_path:
                    tests = _local_path(body.tests_path, "tests")
                thread_id = b.start(body.issue, body.config, code, tests)  # copies the files
            except (UploadError, IntakeError, RunConfigMismatch, ValueError) as e:
                raise HTTPException(400, str(e)) from e
        return {"thread_id": thread_id}

    @app.post("/api/tasks/{thread_id}/review")
    async def review(thread_id: str, body: ReviewAnswer, request: Request) -> dict[str, bool]:
        try:
            await backend(request).review(thread_id, body.approved, body.comments)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.post("/api/tasks/{thread_id}/resume")
    async def resume(thread_id: str, request: Request) -> dict[str, bool]:
        try:
            await backend(request).resume(thread_id)
        except (ValueError, KeyError) as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.get("/api/tasks/{thread_id}/trajectory", include_in_schema=False)
    async def trajectory(thread_id: str, request: Request) -> RedirectResponse:
        page = await backend(request).trajectory_page(thread_id)
        return RedirectResponse(f"/results/{page}", status_code=303)

    results_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/results", StaticFiles(directory=results_dir), name="results")
    return app


async def open_live_backend(
    results_dir: Path, configs_dir: Path
) -> tuple[BackendLike | None, str | None, Any]:
    """Real backend: Postgres checkpointer + Backend. If Postgres is down, the page still
    loads and shows the error instead of the app failing to start."""
    from ui.backend import Backend
    from workflow.runtime import CheckpointUnavailable, open_checkpointer

    cm = open_checkpointer(None)
    try:
        saver = await cm.__aenter__()
    except CheckpointUnavailable as e:
        return None, str(e), None

    async def close() -> None:
        await cm.__aexit__(None, None, None)

    return Backend(saver, results_dir, configs_dir), None, close
