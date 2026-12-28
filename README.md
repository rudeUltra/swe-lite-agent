# swe-lite-agent

**A minimal, measured coding agent.** Give it a folder of code and a bug report. It fixes the bug inside an isolated Docker sandbox, proves the fix against tests it never sees, remembers how it solved it, and asks a human when no test can tell.

![Reviewing a fix: the AI's explanation, written from the actual diff, next to the diff itself](docs/screenshots/review.png)
<sub>The review screen. When no test can check a fix, the workflow pauses. An explanation written from the **actual diff** (not from the agent's own claims) sits next to the change. Approve it, or reject it with comments that go back to the agent.</sub>

---

## What's inside

| | |
|---|---|
| **Agent core** | A plain tool-calling loop (no agent framework) through [LiteLLM](https://github.com/BerriAI/litellm). Stops on an explicit `DONE`, `max_steps`, or a budget. Every prompt, tool call, output, token and cent is logged to a trajectory. |
| **Sandbox** | One Docker container per attempt. No network, CPU/memory/time limits, output caps, and a `timeout` that kills the whole process group. Agent commands **never** run on the host. |
| **Tools** | `bash`, search-and-replace `edit_file` (optionally rejecting edits that introduce a syntax error), `run_tests`, and AST-based `find_symbol`. Each was added as its own experiment. |
| **Grading** | A fresh container applies the patch, adds the **hidden** tests, and runs them: `FAIL_TO_PASS` must pass and `PASS_TO_PASS` must keep passing (SWE-bench semantics). |
| **Evaluation harness** | Parallel, resumable batch runs with k trials. Infrastructure failures are retried; agent failures never are. Results are reported as mean ± std across trials, failures are tagged with a fixed taxonomy, and there's a static HTML trajectory viewer. |
| **Memory (RAG)** | Fixes that passed their tests are stored in Postgres + **pgvector**. Retrieval is hybrid: vector + full-text search fused with reciprocal rank fusion. Leakage rules are enforced in SQL and covered by tests. |
| **Workflow** | A **LangGraph** state machine *around* the unchanged agent: retries driven by the failing test output, human review when nothing can verify the fix, and Postgres checkpoints so a crash resumes from the last finished step. |
| **Local UI** | Submit bugs (drop a folder), watch progress live, review fixes, browse history. FastAPI + one HTML page, local-only by design. |

## How it works

```
             your code + bug report (+ optional tests, kept hidden from the agent)
                                   │
                                   ▼
  ┌───────────────────────── LangGraph workflow (checkpointed in Postgres) ─────────────────────────┐
  │                                                                                                  │
  │  prepare ──► solve ──► verify ── tests pass ─────────────────────────────────────► remember     │
  │  (image,      ▲          ├── tests fail, attempts left ──┐  failing-test output = feedback       │
  │   probe)      │          ├── tests fail, none left ──────┼────────────────────────► give up      │
  │               │          └── no tests ──► explain ──► human review ── approve ───► remember     │
  │               └──────────── retry, from the previous patch ─────────┘ reject + comments          │
  └──────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ solve
                     ▼
     ┌──────── agent loop ────────┐   tool call   ┌──────── Docker sandbox ────────┐
     │ LLM picks the next action  │ ────────────► │ repo at /testbed, no network,   │
     │ + similar past fixes       │ ◄──────────── │ resource + time limits          │
     └────────────────────────────┘ output (cut)  └────────────────────────────────┘
                     │ patch (git diff)
                     ▼
     grader: fresh container + patch + hidden tests ──► results/<run>/ (rows, grades, trajectories)
```

The same agent core runs in two modes:
- **Benchmark mode** (`scripts/run_experiment.py`): the plain loop only. No retries, no human review, so scores stay comparable across experiments.
- **Real-use mode** (`scripts/solve.py`, the UI): the LangGraph workflow above. Its results are stored in exactly the same run format, so the same reports and viewer work on them.

## Screenshots

| A fix that needed a retry | Submitting a bug |
|---|---|
| ![Task page: tests failed on attempt 1, passed on attempt 2; the fix was remembered](docs/screenshots/task.png) | ![New bug form: drop a code folder, optional hidden tests](docs/screenshots/new-bug.png) |

![History of every task with status, attempts and cost](docs/screenshots/history.png)

## Quickstart

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and an LLM API key (the default configs use Gemini through LiteLLM; any LiteLLM model id works).

```bash
git clone https://github.com/rudeUltra/swe-lite-agent && cd swe-lite-agent
uv sync
echo 'LLM_API_KEY=your-key-here' > .env        # read by the agent; .env is gitignored
docker compose up -d                           # Postgres + pgvector: memory + workflow checkpoints
```

**Use the UI**
```bash
uv run python scripts/serve_ui.py              # http://127.0.0.1:8765
```

**Or the CLI**
```bash
uv run python scripts/solve.py --config configs/user.yaml \
    --code ./my_project --issue "median() is wrong for even-length lists" --tests ./test_median.py
uv run python scripts/review.py list           # fixes waiting for a human (approve / reject)
uv run python scripts/solve.py --resume <id>   # continue after a crash
```

**Run the evaluation harness** on the bundled tasks
```bash
uv run python scripts/build_dummy_images.py
uv run python scripts/grade_gold_patches.py    # every task fails at base and passes with its reference fix
uv run python scripts/run_experiment.py --config configs/baseline.yaml
uv run python scripts/compare_runs.py baseline-<date> plus_done_guard-<date>
```

**Tests**: `uv run pytest`. 262 tests; the ones that need Docker or Postgres skip when those aren't available. The agent loop is tested against a scripted fake LLM, so tests make no API calls.

## Measuring changes, one at a time

Harness changes are a **ladder** of configs. Each one names its parent and changes exactly one measured setting, and a test enforces that:

```
baseline → plus_done_guard → plus_edit → plus_lint → plus_run_tests → plus_find_symbol
memory_none → memory_prompt | memory_tool
```

`compare_runs.py` prints the results table: the change from the parent, resolve rate ± std, Δ vs parent, per-task wins and losses, cost and steps, and failures by category. Failures are tagged with ordered rules (`env_error → out_of_budget → out_of_steps → gave_up → bad_edit → broke_other_tests → wrong_location → wrong_fix`), with manual overrides kept next to the rule's answer.

**Results.** Not published yet. Benchmark runs on SWE-bench Verified are pending. The numbers from the small, hand-written development tasks in `tasks/` are for debugging the harness only, and are deliberately not reported here.

## Design decisions worth knowing

- **A plain loop, not a framework.** The task is linear, and full control over sandbox calls, truncation and logging matters more than abstractions. LangGraph is used only *around* the agent, for retries, pauses and persistence.
- **Stateless `exec`.** Each command is its own `docker exec` in `/testbed`. A hung command can't poison later ones; the cost is that the model writes `cd dir && cmd`.
- **Hidden tests decide.** Tests for a user task are copied in only at grading. Which tests count is decided by running them before the fix (failing → must pass, passing → must keep passing), the same way SWE-bench validates tasks.
- **Notes are written from the diff, not from the agent's claims.** Agents sometimes report fixes they never made. Memory notes and reviewer explanations are generated from `git diff` alone.
- **Hybrid retrieval with rank fusion.** Embeddings catch paraphrases ("drops the last items" ≈ "last page missing"); full-text search catches exact identifiers. Fusing *ranks* (RRF, k=60) needs no score calibration. Results are deduplicated per source task.
- **Leakage rules live inside the SQL.** A task can never retrieve its own fix, anything created after its run's fixed cutoff, an unverified fix, or vectors from another embedding model. Each rule is tested by querying with the exact stored text, the strongest possible match.
- **Human approval is not a test pass.** Approved-without-tests fixes are stored as `resolved = null, review = approved` and reported separately.
- **Every retry starts in a fresh sandbox with the previous patch applied.** No live container has to survive a crash, and the workflow state holds only text.
- **`interrupt()` re-runs its node on resume.** So nothing with side effects comes before it: the paid explanation call lives in its own node.

## Ground rules

1. **One change per experiment.** Never change two things (tool + prompt, model + tool) in one run.
2. **Log everything.** Trajectories are both the debugging tool and the write-up material.
3. **Agent commands never run on the host**, only through the sandbox `Environment`.
4. **Hidden tests stay hidden.** They are used for grading only, never in prompts (tested).
5. **Budgets are always on**: `max_steps` and `max_cost_usd` for every run.
6. **Report variance.** Use ≥ 3 trials for any number that is reported.

## Security

- **Sandbox**: no network; CPU, memory and process-count limits; a per-command deadline (`timeout -k`, which kills the process group), output caps, and a maximum container lifetime.
- **Secrets**: the API key is read from the environment or a gitignored `.env`, passed to LiteLLM explicitly, and never logged.
- **Local UI**: binds to `127.0.0.1` only and rejects non-localhost `Host` headers (DNS rebinding). State-changing requests must be JSON from a localhost `Origin`, so another website can't drive it. Uploaded paths are sanitised (no absolute paths, no `..`), uploads are size-capped, symlinks are never followed, and all model output is HTML-escaped.
- **Database**: the `docker-compose.yml` credentials are local development defaults, and the port is bound to `127.0.0.1`. Override them with `MEMORY_DB_URL` for anything else.
- **Grading isolation**: the grader never reuses the agent's container. It starts from the clean image every time.

## Project layout

```
agent/        loop, LLM client (retries, rate limiter), prompts, budget, truncation, trajectory, config
env/          Environment protocol + DockerEnvironment (limits, capped streaming output)
tools/        bash, edit_file (+ lint), run_tests, find_symbol (AST; runs inside the sandbox), search_memory
tasks/        Task model, loaders, image builder, user-task intake; dummy/ + siblings/ bundled tasks
runner/       solve one task, parallel resumable batches, append-only results store
grading/      custom grader (fresh container + hidden tests), batch grading
analysis/     summaries, failure taxonomy, results table, static HTML viewer
rag/          pgvector schema, hybrid search + RRF, embeddings, diff-grounded summaries
workflow/     LangGraph graph, real node implementations, checkpointer runtime, CLI output
ui/           FastAPI app, backend, safe uploads, single-page frontend
scripts/      run_experiment, compare_runs, solve, review, serve_ui, remember_run, ...
configs/      one YAML per experiment / mode
```

## Tech stack

Python 3.12 · uv · LiteLLM · Docker SDK · Pydantic · LangGraph + langgraph-checkpoint-postgres · Postgres 16 + pgvector · psycopg 3 · FastAPI + uvicorn · Typer · Jinja2 · pytest · ruff · pyright

## Status

- ✅ Sandbox, agent, batch runner, grader, failure analysis and viewer
- ✅ Tool ladder (implemented; experiment runs pending)
- ✅ User tasks: bring your own code and tests
- ✅ Memory with leakage-safe hybrid retrieval
- ✅ LangGraph workflow: retries, human review, crash-safe resume
- ✅ Local UI
- ⏳ SWE-bench Verified runs and published results
