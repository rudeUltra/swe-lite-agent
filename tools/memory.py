"""search_memory: look up similar bugs solved before (retrieval: tool, Milestone 7).

Runs worker-side (the database is not reachable from the network-less sandbox). The search
is already restricted to what this task may see: never its own fix, nothing newer than the
run's start, only verified fixes (see rag/store.py).
"""

import asyncio

from pydantic import BaseModel, Field

from agent.ctx import Ctx
from tools.base import Tool

DESCRIPTION = (
    "Search a memory of bugs that were solved before in OTHER code bases. Returns short notes "
    "(bug, root cause, fix, files). Useful when the issue looks like a common bug pattern. "
    "Past fixes are hints, not answers: the code here is different, so verify in this repo."
)


class SearchMemoryParams(BaseModel):
    query: str = Field(description="What to look for: the symptom or the suspected cause.")
    k: int = Field(default=3, ge=1, le=5, description="Number of past bugs to return (1-5).")


def make_search_memory_tool() -> Tool:
    async def run(args: SearchMemoryParams, ctx: Ctx) -> str:
        if ctx.memory is None:
            return "ERROR: memory is not available in this run."
        if not args.query.strip():
            return "ERROR: empty query"
        return await asyncio.to_thread(ctx.memory.search_cards, args.query, args.k)

    return Tool(
        name="search_memory",
        description=DESCRIPTION,
        params=SearchMemoryParams,
        fn=run,
        read_only=True,
    )
