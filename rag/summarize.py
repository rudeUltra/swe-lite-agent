"""LLM-written note about a fix: what the bug was, why, and what changed.

Raw diffs embed and read poorly; a 3-line note is what both the search index and the agent
reading a memory card need. The note is written from the ACTUAL diff, never from the agent's
own final message: agents sometimes claim fixes they never made (baseline gave_up failures).
explain_fix (below) writes the longer note a human reviewer sees in Milestone 8.
"""

from pydantic import BaseModel

from agent.llm import LLMClient

MAX_ISSUE_CHARS = 4_000
MAX_DIFF_CHARS = 12_000

SYSTEM = """\
You write short engineering notes for a searchable memory of past bug fixes.
Base the note ONLY on the diff: if the diff does not show something, do not claim it.
Reply with exactly these three lines and nothing else:
Bug: <the symptom, one line>
Root cause: <why it happened, one line>
Fix: <what changed and in which file(s), one or two sentences>"""


class FixSummary(BaseModel):
    text: str
    cost_usd: float


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit} chars cut)"


def summary_messages(issue: str, patch: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"<issue>\n{_clip(issue.strip(), MAX_ISSUE_CHARS)}\n</issue>\n\n"
                f"<diff>\n{_clip(patch, MAX_DIFF_CHARS)}\n</diff>"
            ),
        },
    ]


def clean_summary(content: str | None) -> str:
    """Keep the Bug / Root cause / Fix lines if present; otherwise the stripped reply."""
    lines = [line.strip() for line in (content or "").strip().splitlines() if line.strip()]
    wanted = [line for line in lines if line.split(":", 1)[0] in {"Bug", "Root cause", "Fix"}]
    return "\n".join(wanted or lines)


async def summarize_fix(llm: LLMClient, issue: str, patch: str) -> FixSummary:
    response = await llm.complete(summary_messages(issue, patch), tools=[])
    text = clean_summary(response.content)
    if not text:
        raise ValueError("the summarizer returned an empty note")
    return FixSummary(text=text, cost_usd=response.cost_usd)


EXPLAIN_SYSTEM = """\
You explain a code change to a human reviewer who must decide whether to accept it.
{tests_line}
Base everything ONLY on the issue and the diff: never claim something the diff doesn't show.
Use exactly these four headings, each followed by 1-3 short bullet points:
What was wrong:
What changed:
What could not be checked:
Risks:"""


NO_TESTS = "No automated test could verify this change, so be honest and specific."
TESTS_PASSED = "The provided tests pass with this change; point out what they may not cover."


def explain_messages(issue: str, patch: str, tests_passed: bool) -> list[dict[str, str]]:
    system = EXPLAIN_SYSTEM.format(tests_line=TESTS_PASSED if tests_passed else NO_TESTS)
    return [{"role": "system", "content": system}, summary_messages(issue, patch)[1]]


async def explain_fix(
    llm: LLMClient, issue: str, patch: str, *, tests_passed: bool = False
) -> FixSummary:
    """A reviewer-facing explanation of a fix (Milestone 8 human review), from the actual diff."""
    if not patch.strip():
        return FixSummary(text="The agent made no changes.", cost_usd=0.0)
    response = await llm.complete(explain_messages(issue, patch, tests_passed), tools=[])
    text = (response.content or "").strip()
    if not text:
        raise ValueError("the explainer returned nothing")
    return FixSummary(text=text, cost_usd=response.cost_usd)
