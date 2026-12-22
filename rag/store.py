"""MemoryStore: the `memories` table in Postgres + pgvector (write, hybrid search).

Leakage rules live in SearchFilter and are applied INSIDE the SQL of both retrievers,
so a forbidden memory is never even a candidate:
  - never the task's own memories (same instance_id, any run),
  - only memories created before a cutoff (an eval run sees memory as of its start),
  - only fixes that were verified: resolved by tests, or approved by a human,
  - only vectors from the same embedding model (different models = different spaces).
"""

import re
import threading
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from agent.config import MemoryConfig, resolve_setting
from rag.hybrid import rrf_merge, text_query, vector_literal

DEFAULT_DB_URL = "postgresql://swe_lite:swe_lite@localhost:5433/swe_lite"  # docker-compose.yml
SCHEMA = Path(__file__).with_name("schema.sql")
CANDIDATES = 20  # per retriever, before fusion
_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")


class MemoryUnavailable(RuntimeError):
    pass


class Memory(BaseModel):
    """One remembered fix (a row without id / embedding / tsv)."""

    instance_id: str
    source: str
    run_id: str
    trial: int = 0
    attempt: int = 0
    repo: str
    problem_statement: str
    patch: str
    summary: str
    files_changed: list[str]
    resolved: bool | None
    review: str | None = None
    steps: int
    cost_usd: float
    trajectory_path: str
    embedding_model: str
    created_at: datetime | None = None  # None = now()


class SearchFilter(BaseModel):
    embedding_model: str
    exclude_instance_id: str | None = None
    created_before: datetime | None = None


class MemoryHit(BaseModel):
    id: int
    instance_id: str
    problem_statement: str
    summary: str
    files_changed: list[str]
    steps: int
    score: float  # RRF score
    vector_rank: int | None  # 1-based rank in each retriever (None = not retrieved by it)
    text_rank: int | None


class MemoryStore:
    def __init__(self, url: str, dim: int, *, table: str = "memories") -> None:
        if not _TABLE_NAME.match(table):
            raise ValueError(f"invalid table name {table!r}")
        self.url = url
        self.dim = dim
        self.table = table
        self._conn: psycopg.Connection | None = None
        self._lock = threading.Lock()  # one connection shared by worker threads

    @classmethod
    def from_config(cls, memory: MemoryConfig) -> "MemoryStore":
        return cls(resolve_setting(memory.db_url_env, DEFAULT_DB_URL), memory.embedding_dim)

    # --- connection + schema ---------------------------------------------------------

    def connect(self) -> "MemoryStore":
        """Connect and create the table if needed. Idempotent."""
        if self._conn is None:
            try:
                self._conn = psycopg.connect(self.url, autocommit=True, connect_timeout=5)
            except psycopg.OperationalError as e:
                raise MemoryUnavailable(
                    f"cannot reach the memory database ({e.__class__.__name__}). "
                    "Start it with: docker compose up -d"
                ) from e
            self._init_schema()
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _init_schema(self) -> None:
        sql = SCHEMA.read_text().replace("__TABLE__", self.table).replace("__DIM__", str(self.dim))
        with self._lock, self._db().cursor() as cur:
            cur.execute(sql)  # type: ignore[arg-type]  # trusted: our file + validated table
            cur.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (self.table,),
            )
            row = cur.fetchone()
        if row is None or row[0] != f"vector({self.dim})":
            raise MemoryUnavailable(
                f"table {self.table} stores {row[0] if row else '?'}, but the config says "
                f"vector({self.dim}): use a matching embedding_dim or a new table"
            )

    def _db(self) -> psycopg.Connection:
        if self._conn is None:
            raise MemoryUnavailable("MemoryStore is not connected: call connect() first")
        return self._conn

    # --- write -----------------------------------------------------------------------

    def add(self, memory: Memory, embedding: list[float]) -> bool:
        """Insert; False if this (run_id, instance_id, trial, attempt) is already stored."""
        if len(embedding) != self.dim:
            raise ValueError(f"embedding has {len(embedding)} dims, table has {self.dim}")
        fields = memory.model_dump(exclude={"created_at"})
        columns = [*fields, "embedding"] + (["created_at"] if memory.created_at else [])
        values = [*fields.values(), vector_literal(embedding)]
        if memory.created_at:
            values.append(memory.created_at)
        placeholders = ["%s"] * len(fields) + ["%s::vector"] + (["%s"] if memory.created_at else [])
        sql = (
            f"INSERT INTO {self.table} ({', '.join(columns)}) VALUES ({', '.join(placeholders)}) "
            "ON CONFLICT (run_id, instance_id, trial, attempt) DO NOTHING"
        )
        with self._lock, self._db().cursor() as cur:
            cur.execute(sql, values)  # type: ignore[arg-type]
            return cur.rowcount == 1

    def exists(self, run_id: str, instance_id: str, trial: int, attempt: int = 0) -> bool:
        with self._lock, self._db().cursor() as cur:
            cur.execute(
                f"SELECT 1 FROM {self.table} WHERE run_id = %s AND instance_id = %s "  # type: ignore[arg-type]
                "AND trial = %s AND attempt = %s",
                (run_id, instance_id, trial, attempt),
            )
            return cur.fetchone() is not None

    def count(self) -> int:
        with self._lock, self._db().cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table}")  # type: ignore[arg-type]
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def drop(self) -> None:
        """Delete the whole table (tests)."""
        with self._lock, self._db().cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.table}")  # type: ignore[arg-type]

    # --- search ----------------------------------------------------------------------

    def search(
        self,
        query: str,
        query_embedding: list[float],
        flt: SearchFilter,
        k: int,
        candidates: int = CANDIDATES,
    ) -> list[MemoryHit]:
        """Hybrid search: top `candidates` by vector AND by text, fused with RRF, one hit per
        source task (several trials of the same task would otherwise fill every slot)."""
        where = (
            "embedding_model = %(model)s "
            "AND (resolved IS TRUE OR review = 'approved') "
            "AND (%(exclude)s::text IS NULL OR instance_id <> %(exclude)s::text) "
            "AND (%(before)s::timestamptz IS NULL OR created_at < %(before)s::timestamptz)"
        )
        params: dict[str, object] = {
            "model": flt.embedding_model,
            "exclude": flt.exclude_instance_id,
            "before": flt.created_before,
            "vec": vector_literal(query_embedding),
            "n": candidates,
        }
        with self._lock, self._db().cursor() as cur:
            cur.execute(
                f"SELECT id, instance_id FROM {self.table} WHERE {where} "  # type: ignore[arg-type]
                "ORDER BY embedding <=> %(vec)s::vector LIMIT %(n)s",
                params,
            )
            by_vector = cur.fetchall()
            by_text: list[tuple[int, str]] = []
            if tsq := text_query(query):
                cur.execute(
                    f"SELECT id, instance_id FROM {self.table}, "  # type: ignore[arg-type]
                    f"to_tsquery('english', %(tsq)s) q WHERE {where} AND tsv @@ q "
                    "ORDER BY ts_rank_cd(tsv, q) DESC, id LIMIT %(n)s",
                    {**params, "tsq": tsq},
                )
                by_text = cur.fetchall()

        instance_of = dict(by_vector) | dict(by_text)
        vector_rank = {mid: r for r, (mid, _) in enumerate(by_vector, 1)}
        text_rank = {mid: r for r, (mid, _) in enumerate(by_text, 1)}
        chosen: list[tuple[int, float]] = []
        seen_tasks: set[str] = set()
        for mid, score in rrf_merge([[m for m, _ in by_vector], [m for m, _ in by_text]]):
            if instance_of[mid] in seen_tasks:
                continue
            seen_tasks.add(instance_of[mid])
            chosen.append((mid, score))
            if len(chosen) == k:
                break
        if not chosen:
            return []

        with self._lock, self._db().cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"SELECT id, instance_id, problem_statement, summary, files_changed, steps "  # type: ignore[arg-type]
                f"FROM {self.table} WHERE id = ANY(%s)",
                ([mid for mid, _ in chosen],),
            )
            rows = {r["id"]: r for r in cur.fetchall()}
        return [
            MemoryHit(
                **rows[mid],
                score=score,
                vector_rank=vector_rank.get(mid),
                text_rank=text_rank.get(mid),
            )
            for mid, score in chosen
        ]
