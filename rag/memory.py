"""Memory for the agent: what it reads (cards) and how a verified fix gets remembered.

MemoryProvider   one per run: store + embedder + the run's cutoff time
  .for_task(t)   -> MemoryView bound to that task's leakage filter
MemoryView       .search(query, k) / .search_cards(query, k)   (agent.ctx.MemorySearch)
remember(...)    summarize the diff -> embed -> insert
"""

from datetime import datetime

from agent.config import ExperimentConfig, MemoryConfig, resolve_api_key
from agent.llm import LLMClient
from analysis.failure_tags import changed_files
from rag.embed import Embedder, LiteLLMEmbedder
from rag.store import Memory, MemoryHit, MemoryStore, SearchFilter
from rag.summarize import summarize_fix
from tasks.models import Task

SECTION_INTRO = (
    "These bugs were solved before, in OTHER code bases. They may show a useful pattern, but "
    "this repository is different: locate and verify everything here yourself."
)


def make_embedder(memory: MemoryConfig, api_key_env: str) -> LiteLLMEmbedder:
    return LiteLLMEmbedder(
        memory.embedding_model, memory.embedding_dim, resolve_api_key(api_key_env)
    )


def issue_title(problem_statement: str) -> str:
    return next((line.strip() for line in problem_statement.splitlines() if line.strip()), "")


def format_card(n: int, hit: MemoryHit) -> str:
    body = "\n".join(f"    {line}" for line in hit.summary.splitlines())
    files = ", ".join(hit.files_changed) or "-"
    return (
        f'[{n}] past bug: "{issue_title(hit.problem_statement)}" (solved in {hit.steps} steps)\n'
        f"{body}\n    Files: {files}"
    )


def format_cards(hits: list[MemoryHit]) -> str:
    if not hits:
        return "No similar past bugs found."
    return "\n\n".join(format_card(n, hit) for n, hit in enumerate(hits, 1))


def similar_bugs_section(hits: list[MemoryHit]) -> str | None:
    """The block added to the first message (retrieval: prompt); None when nothing matched."""
    if not hits:
        return None
    return f"<similar_past_bugs>\n{SECTION_INTRO}\n\n{format_cards(hits)}\n</similar_past_bugs>"


class MemoryView:
    """Memory as one task may see it (leakage filter applied)."""

    def __init__(self, store: MemoryStore, embedder: Embedder, flt: SearchFilter) -> None:
        self._store = store
        self._embedder = embedder
        self.filter = flt

    def search(self, query: str, k: int) -> list[MemoryHit]:
        [vector] = self._embedder.embed([query])
        return self._store.search(query, vector, self.filter, k)

    def search_cards(self, query: str, k: int) -> str:
        return format_cards(self.search(query, k))


class MemoryProvider:
    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        *,
        k: int,
        created_before: datetime | None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.k = k
        self.created_before = created_before

    def for_task(self, task: Task) -> MemoryView:
        return MemoryView(
            self.store,
            self.embedder,
            SearchFilter(
                embedding_model=self.embedder.model,
                exclude_instance_id=task.instance_id,
                created_before=self.created_before,
            ),
        )


def open_memory(config: ExperimentConfig, created_before: datetime | None) -> MemoryProvider:
    """Connect to the memory database named by the config (raises MemoryUnavailable)."""
    if config.memory is None:
        raise ValueError(f"config {config.name} has no `memory:` section")
    store = MemoryStore.from_config(config.memory).connect()
    return MemoryProvider(
        store,
        make_embedder(config.memory, config.api_key_env),
        k=config.memory.k,
        created_before=created_before,
    )


async def remember(
    store: MemoryStore,
    embedder: Embedder,
    llm: LLMClient,
    *,
    task: Task,
    run_id: str,
    trial: int,
    patch: str,
    resolved: bool | None,
    steps: int,
    cost_usd: float,
    trajectory_path: str,
    attempt: int = 0,
    review: str | None = None,
) -> tuple[Memory, float]:
    """Summarize + embed + store one fix. Returns (memory, LLM cost of remembering)."""
    summary = await summarize_fix(llm, task.problem_statement, patch)
    [vector] = embedder.embed([f"{task.problem_statement}\n\n{summary.text}"])
    memory = Memory(
        instance_id=task.instance_id,
        source=task.source,
        run_id=run_id,
        trial=trial,
        attempt=attempt,
        repo=task.repo,
        problem_statement=task.problem_statement,
        patch=patch,
        summary=summary.text,
        files_changed=changed_files(patch),
        resolved=resolved,
        review=review,
        steps=steps,
        cost_usd=cost_usd,
        trajectory_path=trajectory_path,
        embedding_model=embedder.model,
    )
    store.add(memory, vector)
    return memory, summary.cost_usd
