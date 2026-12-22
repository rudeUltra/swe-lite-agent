"""MemoryStore against a real Postgres + pgvector (docker compose up -d).

Each test gets its own throw-away table. The leakage tests are the important ones: they prove
a task can never retrieve its own fix, a later fix, an unverified fix, or vectors from
another embedding model, even when that memory is the best possible match.

Run only these:  uv run pytest -m postgres
"""

import asyncio
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest

from rag.embed import HashingEmbedder
from rag.memory import MemoryProvider, remember
from rag.store import DEFAULT_DB_URL, Memory, MemoryStore, MemoryUnavailable, SearchFilter
from tests.fakes import FakeLLM, make_task, reply

pytestmark = pytest.mark.postgres

EMB = HashingEmbedder(dim=64)
T0 = datetime(2026, 1, 1, tzinfo=UTC)

PAGINATE = "Last page of results is missing when the item count isn't a multiple of per_page"
BOOL_ENV = "APP_DEBUG=false still turns debug mode on: boolean override parsing"
CACHE = "TTLCache overwriting a key does not reset its expiry time"


@pytest.fixture
def store() -> Iterator[MemoryStore]:
    s = MemoryStore(DEFAULT_DB_URL, EMB.dim, table=f"memories_test_{secrets.token_hex(4)}")
    try:
        s.connect()
    except MemoryUnavailable:
        pytest.skip("memory database not running (docker compose up -d)")
    yield s
    s.drop()
    s.close()


def add(
    store: MemoryStore,
    instance_id: str,
    text: str,
    *,
    created_at: datetime = T0,
    resolved: bool | None = True,
    review: str | None = None,
    model: str = EMB.model,
    trial: int = 0,
) -> bool:
    memory = Memory(
        instance_id=instance_id,
        source="dummy",
        run_id="run",
        trial=trial,
        repo="dummy/x",
        problem_statement=text,
        patch="diff --git a/x.py b/x.py\n",
        summary=f"Bug: {text}\nRoot cause: r\nFix: f",
        files_changed=["x.py"],
        resolved=resolved,
        review=review,
        steps=7,
        cost_usd=0.01,
        trajectory_path="t.jsonl",
        embedding_model=model,
        created_at=created_at,
    )
    [vector] = EMB.embed([f"{text}\n{memory.summary}"])
    return store.add(memory, vector)


def search(store: MemoryStore, query: str, k: int = 3, **flt: object) -> list[str]:
    [vector] = EMB.embed([query])
    f = SearchFilter.model_validate({"embedding_model": EMB.model, **flt})
    return [h.instance_id for h in store.search(query, vector, f, k)]


@pytest.fixture
def seeded(store: MemoryStore) -> MemoryStore:
    add(store, "dummy__paginate", PAGINATE)
    add(store, "dummy__env_bool", BOOL_ENV)
    add(store, "dummy__ttl_cache", CACHE)
    return store


# --- search ----------------------------------------------------------------------------


def test_finds_the_similar_bug_first(seeded: MemoryStore) -> None:
    query = "split_into_batches drops the last items when the count isn't a multiple of size"
    assert search(seeded, query)[0] == "dummy__paginate"
    [vector] = EMB.embed([query])
    [top] = seeded.search(query, vector, SearchFilter(embedding_model=EMB.model), k=1)
    assert top.vector_rank == 1 and top.text_rank == 1  # both retrievers agree
    assert top.summary.startswith("Bug: ")


def test_k_limits_results_and_one_hit_per_task(store: MemoryStore) -> None:
    for trial in range(3):  # the same fix remembered from 3 trials
        add(store, "dummy__paginate", PAGINATE, trial=trial)
    add(store, "dummy__env_bool", BOOL_ENV)
    assert search(store, PAGINATE, k=5) == ["dummy__paginate", "dummy__env_bool"]
    assert search(store, PAGINATE, k=1) == ["dummy__paginate"]


def test_add_is_idempotent(store: MemoryStore) -> None:
    assert add(store, "dummy__paginate", PAGINATE)
    assert not add(store, "dummy__paginate", PAGINATE)  # same run/task/trial/attempt
    assert store.exists("run", "dummy__paginate", 0) and not store.exists("run", "other", 0)
    assert store.count() == 1


# --- leakage ---------------------------------------------------------------------------


def test_never_returns_the_tasks_own_fix(seeded: MemoryStore) -> None:
    # The query IS the stored issue: the best possible match, and still not returned.
    found = search(seeded, PAGINATE, exclude_instance_id="dummy__paginate")
    assert "dummy__paginate" not in found
    assert set(found) == {"dummy__env_bool", "dummy__ttl_cache"}


def test_never_returns_fixes_created_after_the_cutoff(store: MemoryStore) -> None:
    add(store, "dummy__old", PAGINATE, created_at=T0)
    add(store, "dummy__new", PAGINATE + " again", created_at=T0 + timedelta(days=2))
    cutoff = T0 + timedelta(days=1)
    assert search(store, PAGINATE, created_before=cutoff) == ["dummy__old"]
    assert search(store, PAGINATE, created_before=T0) == []  # strictly before


def test_only_verified_fixes_are_returned(store: MemoryStore) -> None:
    add(store, "dummy__resolved", PAGINATE, resolved=True)
    add(store, "dummy__failed", PAGINATE, resolved=False)
    add(store, "dummy__unverified", PAGINATE, resolved=None)
    add(store, "dummy__approved", PAGINATE, resolved=None, review="approved")
    add(store, "dummy__rejected", PAGINATE, resolved=None, review="rejected")
    assert set(search(store, PAGINATE, k=10)) == {"dummy__resolved", "dummy__approved"}


def test_vectors_from_another_embedding_model_never_mix(store: MemoryStore) -> None:
    add(store, "dummy__other_model", PAGINATE, model="some-other-embedder")
    assert search(store, PAGINATE) == []


def test_provider_applies_the_task_filter(seeded: MemoryStore) -> None:
    task = make_task().model_copy(update={"instance_id": "dummy__paginate"})
    view = MemoryProvider(seeded, EMB, k=3, created_before=T0 + timedelta(days=1)).for_task(task)
    assert view.filter.exclude_instance_id == "dummy__paginate"
    cards = view.search_cards(PAGINATE, 3)
    assert cards.startswith("[1] past bug") and "Last page" not in cards


# --- schema + remember -----------------------------------------------------------------


def test_dimension_mismatch_is_refused(store: MemoryStore) -> None:
    with pytest.raises(MemoryUnavailable, match="vector\\(64\\)"):
        MemoryStore(DEFAULT_DB_URL, 32, table=store.table).connect()


def test_remember_summarizes_embeds_and_stores(store: MemoryStore) -> None:
    llm = FakeLLM([reply("Bug: last page lost\nRoot cause: floor division\nFix: ceil")])
    patch = "diff --git a/pager/paginate.py b/pager/paginate.py\n-a\n+b\n"
    memory, cost = asyncio.run(
        remember(store, EMB, llm, task=make_task(), run_id="r1", trial=2, patch=patch,
                 resolved=True, steps=11, cost_usd=0.02, trajectory_path="t.jsonl")
    )  # fmt: skip
    assert cost == 0.001
    assert memory.files_changed == ["pager/paginate.py"]
    assert store.exists("r1", "fake__task", 2)
    assert search(store, "pagination last page lost") == ["fake__task"]
