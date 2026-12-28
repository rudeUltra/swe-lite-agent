"""Local web UI: upload safety, local-only protections, API routes (fake backend), and the
real Backend driving the workflow end to end on Postgres with fake deps."""

import asyncio
import base64
import secrets
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ui.app import create_app
from ui.backend import TaskDetail, TaskSummary
from ui.uploads import UploadedFile, UploadError, safe_relative, strip_common_root, write_upload


def b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


# --- uploads ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", ["../evil.py", "/etc/passwd", "a/../../b", "", ".", "C:\\x\\..\\..\\y"]
)
def test_unsafe_upload_paths_are_refused(bad: str) -> None:
    with pytest.raises(UploadError):
        safe_relative(bad)


def test_harmless_paths_are_normalised() -> None:
    assert str(safe_relative("a//b")) == "a/b" and str(safe_relative("./x")) == "x"


def test_upload_strips_the_picked_folder_and_skips_caches(tmp_path: Path) -> None:
    files = [
        UploadedFile(path="stats/stats.py", data=b64("def median(): ...\n")),
        UploadedFile(path="stats/tests/test_stats.py", data=b64("def test(): ...\n")),
        UploadedFile(path="stats/.git/HEAD", data=b64("ref")),
        UploadedFile(path="stats/__pycache__/x.pyc", data=b64("x")),
    ]
    assert write_upload(files, tmp_path / "code") == 2
    written = sorted(p.relative_to(tmp_path / "code").as_posix()
                     for p in (tmp_path / "code").rglob("*") if p.is_file())  # fmt: skip
    assert written == ["stats.py", "tests/test_stats.py"]
    assert strip_common_root([Path("a.py"), Path("b/c.py")]) == [Path("a.py"), Path("b/c.py")]  # type: ignore[list-item]


def test_upload_limits_and_bad_base64(tmp_path: Path) -> None:
    with pytest.raises(UploadError, match="base64"):
        write_upload([UploadedFile(path="a.py", data="@@not base64@@")], tmp_path)
    with pytest.raises(UploadError, match="no files"):
        write_upload([UploadedFile(path=".git/HEAD", data=b64("x"))], tmp_path)
    big = base64.b64encode(b"x" * 21_000_000).decode()
    with pytest.raises(UploadError, match="20 MB"):
        write_upload([UploadedFile(path="big.bin", data=big)], tmp_path)


# --- API with a fake backend ------------------------------------------------------------


def detail(thread_id: str = "fresh__a", status: str = "needs_review") -> TaskDetail:
    return TaskDetail(
        thread_id=thread_id, title="median is wrong", status=status, current_node="human_review",  # type: ignore[arg-type]
        attempts=1, cost_usd=0.01, run_id="fresh-user", updated_at=None, issue="median is wrong",
        verifiable=False, timeline=[], patch="diff --git a/x b/x\n", explanation="What changed:",
        review=None, review_comments="", memory_note="", review_request={"patch": "p"},
        error=None, can_resume=False,
    )  # fmt: skip


class FakeBackend:
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.reviews: list[tuple[str, bool, str]] = []

    def configs(self) -> list[str]:
        return ["user", "dev"]

    def start(self, issue: str, config: str, code_dir: Path, tests: Path | None) -> str:
        files = sorted(
            p.relative_to(code_dir).as_posix() for p in code_dir.rglob("*") if p.is_file()
        )
        test_files = sorted(p.name for p in tests.rglob("*") if p.is_file()) if tests else []
        self.started.append({"issue": issue, "config": config, "files": files, "tests": test_files})
        return "fresh__new"

    async def review(self, thread_id: str, approved: bool, comments: str) -> None:
        if thread_id != "fresh__a":
            raise ValueError("this task is not waiting for a review")
        self.reviews.append((thread_id, approved, comments))

    async def resume(self, thread_id: str) -> None:
        raise ValueError("this task cannot be resumed")

    async def list_tasks(self) -> list[TaskSummary]:
        return [TaskSummary.model_validate(detail().model_dump())]

    async def get_task(self, thread_id: str) -> TaskDetail:
        if thread_id != "fresh__a":
            raise KeyError(thread_id)
        return detail()

    async def trajectory_page(self, thread_id: str) -> str:
        return "fresh-user/site/t/page.html"

    async def shutdown(self) -> None:
        pass


def client(tmp_path: Path, backend: Any = None, error: str | None = None,
           base: str = "http://127.0.0.1") -> TestClient:  # fmt: skip
    async def open_backend() -> tuple[Any, str | None, None]:
        return backend, error, None

    return TestClient(create_app(open_backend, tmp_path / "results"), base_url=base)


def test_page_health_and_task_routes(tmp_path: Path) -> None:
    fake = FakeBackend()
    with client(tmp_path, fake) as c:
        assert "<title>swe-lite</title>" in c.get("/").text
        assert c.get("/api/health").json() == {
            "ok": True,
            "error": None,
            "configs": ["user", "dev"],
        }
        assert c.get("/api/tasks").json()[0]["status"] == "needs_review"
        assert c.get("/api/tasks/fresh__a").json()["review_request"] == {"patch": "p"}
        assert c.get("/api/tasks/nope").status_code == 404
        r = c.post("/api/tasks/fresh__a/review", json={"approved": False, "comments": "more"})
        assert r.status_code == 200 and fake.reviews == [("fresh__a", False, "more")]
        assert c.post("/api/tasks/fresh__b/review", json={"approved": True}).status_code == 409
        assert c.post("/api/tasks/fresh__a/resume", json={}).status_code == 409
        r = c.get("/api/tasks/fresh__a/trajectory", follow_redirects=False)
        assert (
            r.status_code == 303 and r.headers["location"] == "/results/fresh-user/site/t/page.html"
        )


def test_new_task_from_upload_and_from_path(tmp_path: Path) -> None:
    fake = FakeBackend()
    with client(tmp_path, fake) as c:
        body = {
            "issue": "median is wrong",
            "config": "user",
            "code_files": [{"path": "stats/stats.py", "data": b64("x = 1\n")}],
            "tests_files": [{"path": "test_median.py", "data": b64("def test(): ...\n")}],
        }
        assert c.post("/api/tasks", json=body).json() == {"thread_id": "fresh__new"}
        assert fake.started[0]["files"] == ["stats.py"] and fake.started[0]["tests"] == [
            "test_median.py"
        ]

        code = tmp_path / "proj"
        code.mkdir()
        (code / "a.py").write_text("x = 1\n")
        r = c.post("/api/tasks", json={"issue": "bug", "code_path": str(code)})
        assert r.status_code == 200 and fake.started[1]["files"] == ["a.py"]

        assert (
            c.post("/api/tasks", json={"issue": "bug", "code_path": "/no/such"}).status_code == 400
        )
        both = {"issue": "bug", "code_path": str(code), "code_files": body["code_files"]}
        assert c.post("/api/tasks", json=both).status_code == 400
        bad = {"issue": "bug", "code_files": [{"path": "../x.py", "data": b64("x")}]}
        assert "unsafe path" in c.post("/api/tasks", json=bad).json()["detail"]


def test_local_only_protections(tmp_path: Path) -> None:
    with client(tmp_path, FakeBackend(), base="http://evil.example") as c:
        assert c.get("/api/health").status_code == 403  # DNS rebinding: foreign Host header
    with client(tmp_path, FakeBackend()) as c:
        r = c.post("/api/tasks/fresh__a/review", content="approved=1",
                   headers={"content-type": "application/x-www-form-urlencoded"})  # fmt: skip
        assert r.status_code == 415  # a cross-site <form> can only send this kind of body
        r = c.post("/api/tasks/fresh__a/review", json={"approved": True},
                   headers={"origin": "https://evil.example"})  # fmt: skip
        assert r.status_code == 403


def test_database_down_still_serves_the_page(tmp_path: Path) -> None:
    with client(tmp_path, None, error="cannot reach the workflow database") as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/health").json()["ok"] is False
        r = c.get("/api/tasks")
        assert r.status_code == 503 and "cannot reach" in r.json()["detail"]


# --- the real Backend on Postgres, with fake workflow deps ---------------------------------


@pytest.mark.postgres
def test_backend_runs_a_task_to_review_and_approval(tmp_path: Path) -> None:
    psycopg = pytest.importorskip("psycopg")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from rag.store import DEFAULT_DB_URL
    from tests.test_workflow import FakeDeps
    from ui.backend import Backend

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "user.yaml").write_text("name: user\nmodel: m\n")
    code = tmp_path / "code"
    code.mkdir()
    (code / "greet.py").write_text("def greet(n): return 'Hi ' + n\n")

    async def wait_until_idle(backend: Backend, tid: str) -> TaskDetail:
        for _ in range(200):
            d = await backend.get_task(tid)
            if d.status != "running":
                return d
            await asyncio.sleep(0.05)
        raise AssertionError("workflow did not finish")

    async def go() -> None:
        try:
            cm = AsyncPostgresSaver.from_conn_string(DEFAULT_DB_URL)
            saver = await cm.__aenter__()
        except psycopg.OperationalError:
            pytest.skip("workflow database not running (docker compose up -d)")
        await saver.setup()
        backend = Backend(saver, tmp_path / "results", configs, fresh_root=tmp_path / "fresh")
        deps = FakeDeps(verifiable=False)
        backend._deps = lambda cfg, run_dir: deps  # type: ignore[method-assign]
        tid = ""
        try:
            tid = backend.start(f"greet is rude {secrets.token_hex(2)}", "user", code, None)
            first = await backend.get_task(tid)  # before any checkpoint exists
            assert first.status == "running" and first.title.startswith("greet is rude")
            d = await wait_until_idle(backend, tid)
            assert d.status == "needs_review" and d.review_request is not None
            assert tid in [t.thread_id for t in await backend.list_tasks()]
            with pytest.raises(ValueError):
                await backend.resume(tid)  # paused for review: not resumable
            await backend.review(tid, approved=True, comments="")
            d = await wait_until_idle(backend, tid)
            assert d.status == "approved" and d.review == "approved"
            assert [i.node for i in d.timeline][-3:] == ["explain", "human_review", "remember"]
        finally:
            await backend.shutdown()
            if tid:
                await saver.adelete_thread(tid)
            await cm.__aexit__(None, None, None)

    asyncio.run(go())
