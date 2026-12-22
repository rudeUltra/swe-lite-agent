"""Memory (RAG) pieces that need no database: fusion, queries, cards, summary, tool, wiring."""

import asyncio
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.budget import Budget
from agent.config import ExperimentConfig
from agent.ctx import Ctx
from agent.loop import run_agent
from agent.prompts import render_issue_prompt
from agent.trajectory import describe_tool_call, read_trajectory
from rag.embed import HashingEmbedder
from rag.hybrid import rrf_merge, text_query, vector_literal
from rag.memory import format_card, similar_bugs_section
from rag.store import MemoryHit
from rag.summarize import clean_summary, summarize_fix
from runner.results import MEMORY_CUTOFF_FILE, memory_cutoff
from runner.solve import solve_task
from tests.fakes import FakeEnv, FakeLLM, make_task, reply
from tools.memory import SearchMemoryParams, make_search_memory_tool
from tools.registry import build_tools

MEMORY = {"embedding_model": "fake-embed", "embedding_dim": 8}


def hit(instance_id: str = "dummy__paginate_last_page", **kw: object) -> MemoryHit:
    fields: dict[str, object] = {
        "id": 1,
        "instance_id": instance_id,
        "problem_statement": "Last page is missing\n\nWith 25 items ...",
        "summary": "Bug: last page missing\nRoot cause: floor division\nFix: ceil in paginate.py",
        "files_changed": ["pager/paginate.py"],
        "steps": 9,
        "score": 0.03,
        "vector_rank": 1,
        "text_rank": 2,
    }
    fields.update(kw)
    return MemoryHit.model_validate(fields)


class FakeMemory:
    def __init__(self) -> None:
        self.queries: list[tuple[str, int]] = []

    def search_cards(self, query: str, k: int) -> str:
        self.queries.append((query, k))
        return format_card(1, hit())


# --- reciprocal rank fusion -------------------------------------------------------------


def test_rrf_prefers_items_found_by_both_retrievers() -> None:
    merged = rrf_merge([["a", "b", "c"], ["b", "d"]])
    assert [item for item, _ in merged] == ["b", "a", "d", "c"]
    scores = dict(merged)
    assert math.isclose(scores["b"], 1 / 62 + 1 / 61)
    assert math.isclose(scores["d"], 1 / 62)


def test_rrf_rank_two_in_both_beats_rank_one_in_one() -> None:
    merged = rrf_merge([["x", "both"], ["y", "both"], ["z", "both"]])
    assert merged[0][0] == "both"


def test_rrf_ties_are_deterministic_and_empty_is_fine() -> None:
    assert [i for i, _ in rrf_merge([["a"], ["b"]])] == ["a", "b"]
    assert rrf_merge([[], []]) == []


# --- full-text query --------------------------------------------------------------------


def test_text_query_is_an_or_of_distinct_words() -> None:
    q = text_query("Stock can go negative; InsufficientStock is never raised! Stock again")
    assert q == "stock | can | negative | insufficientstock | never | raised | again"


def test_text_query_strips_syntax_and_handles_empty() -> None:
    assert text_query("a & b | !c ( ) <-> ':*'") is None
    assert text_query("parse_date(x)") == "parse | date"
    assert text_query("word " * 3 + " ".join(f"w{i:03d}" for i in range(100))) == " | ".join(
        ["word"] + [f"w{i:03d}" for i in range(39)]
    )


def test_vector_literal() -> None:
    assert vector_literal([1, 0.5, -2e-3]) == "[1.0,0.5,-0.002]"


def test_hashing_embedder_is_normalised_and_meaningful() -> None:
    emb = HashingEmbedder(dim=64)
    a, b, c = emb.embed(["last page missing", "missing last page items", "boolean env var"])
    assert math.isclose(sum(x * x for x in a), 1.0)
    cos = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert cos(a, b) > cos(a, c)
    assert emb.embed(["last page missing"]) == [a]  # deterministic


# --- cards and prompt -------------------------------------------------------------------


def test_card_shows_title_summary_and_files() -> None:
    card = format_card(2, hit())
    assert card.splitlines()[0] == '[2] past bug: "Last page is missing" (solved in 9 steps)'
    assert "    Root cause: floor division" in card
    assert card.endswith("    Files: pager/paginate.py")


def test_prompt_section_only_when_something_matched() -> None:
    assert similar_bugs_section([]) is None
    section = similar_bugs_section([hit(), hit("dummy__x", id=2)])
    assert section is not None
    assert section.startswith("<similar_past_bugs>") and section.endswith("</similar_past_bugs>")
    assert "[1] past bug" in section and "[2] past bug" in section
    prompt = render_issue_prompt(make_task(), section)
    assert prompt.index("</issue>") < prompt.index("<similar_past_bugs>")
    assert render_issue_prompt(make_task()) == render_issue_prompt(make_task(), None)


def test_extra_context_reaches_the_first_message(tmp_path: Path) -> None:
    llm = FakeLLM([reply("DONE")])
    asyncio.run(
        run_agent(make_task(), FakeEnv(), llm, [], budget=Budget(1), max_steps=3,
                  trajectory_path=tmp_path / "t.jsonl", extra_context="<similar_past_bugs>X")
    )  # fmt: skip
    assert llm.seen[0][1]["content"].endswith("</issue>\n\n<similar_past_bugs>X")


# --- summary ----------------------------------------------------------------------------


def test_summary_keeps_only_the_three_lines() -> None:
    text = "Sure! Here is the note:\nBug: a\n\nRoot cause: b\nFix: c\nHope this helps."
    assert clean_summary(text) == "Bug: a\nRoot cause: b\nFix: c"
    assert clean_summary("free text only") == "free text only"
    assert clean_summary(None) == ""


def test_summarize_fix_sends_issue_and_diff_without_tools() -> None:
    llm = FakeLLM([reply("Bug: x\nRoot cause: y\nFix: z", cost=0.002)])
    summary = asyncio.run(summarize_fix(llm, "The issue", "diff --git a/f.py b/f.py\n+fixed"))
    assert summary.text == "Bug: x\nRoot cause: y\nFix: z"
    assert summary.cost_usd == 0.002
    sent = llm.seen[0][1]["content"]
    assert "<issue>\nThe issue\n</issue>" in sent and "+fixed" in sent
    with pytest.raises(ValueError):
        asyncio.run(summarize_fix(FakeLLM([reply("   ")]), "i", "d"))


# --- search_memory tool + config ----------------------------------------------------------


def test_search_memory_tool() -> None:
    tool = make_search_memory_tool()
    assert tool.read_only
    no_memory = Ctx(budget=Budget(1), env=FakeEnv())
    out = asyncio.run(tool.fn(SearchMemoryParams(query="x"), no_memory))
    assert out.startswith("ERROR: memory is not available")

    memory = FakeMemory()
    ctx = Ctx(budget=Budget(1), env=FakeEnv(), memory=memory)
    out = asyncio.run(tool.fn(SearchMemoryParams(query="last page", k=2), ctx))
    assert memory.queries == [("last page", 2)]
    assert out.startswith("[1] past bug")
    assert ctx.child("sub").memory is memory
    with pytest.raises(ValidationError):
        SearchMemoryParams(query="x", k=9)


def test_agent_can_call_search_memory(tmp_path: Path) -> None:
    memory = FakeMemory()
    llm = FakeLLM([reply(calls=[("search_memory", {"query": "page missing"})]), reply("DONE")])
    path = tmp_path / "t.jsonl"
    asyncio.run(
        run_agent(make_task(), FakeEnv(), llm, [make_search_memory_tool()], budget=Budget(1),
                  max_steps=3, trajectory_path=path, memory=memory)
    )  # fmt: skip
    assert memory.queries == [("page missing", 3)]
    call = next(e for e in read_trajectory(path) if e["type"] == "tool_call")
    assert call["output"].startswith("[1] past bug")
    assert describe_tool_call("search_memory", call["arguments"]) == "search_memory 'page missing'"


def test_retrieval_needs_a_memory_section_and_tool_mode_adds_the_tool() -> None:
    with pytest.raises(ValidationError, match="needs a `memory:` section"):
        ExperimentConfig(name="x", model="m", retrieval="prompt")
    tool_cfg = ExperimentConfig(name="x", model="m", retrieval="tool", memory=MEMORY)  # type: ignore[arg-type]
    assert [t.name for t in build_tools(tool_cfg)] == ["bash", "search_memory"]
    prompt_cfg = tool_cfg.model_copy(update={"retrieval": "prompt"})
    assert [t.name for t in build_tools(prompt_cfg)] == ["bash"]
    with pytest.raises(ValueError, match="unknown tools"):  # switched on by retrieval only
        build_tools(ExperimentConfig(name="x", model="m", tools=["bash", "search_memory"]))


def test_solve_task_refuses_retrieval_without_a_provider(tmp_path: Path) -> None:
    cfg = ExperimentConfig(name="x", model="m", retrieval="prompt", memory=MEMORY)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs a MemoryProvider"):
        asyncio.run(solve_task(make_task(), cfg, tmp_path / "t.jsonl", llm=FakeLLM([])))


def test_memory_cutoff_is_fixed_at_first_use(tmp_path: Path) -> None:
    first = memory_cutoff(tmp_path / "run")
    assert (tmp_path / "run" / MEMORY_CUTOFF_FILE).is_file()
    assert memory_cutoff(tmp_path / "run") == first  # a resumed run keeps its cutoff
    assert first.tzinfo is not None
