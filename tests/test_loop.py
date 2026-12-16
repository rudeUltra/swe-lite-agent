"""The agent loop, driven by a scripted fake LLM (no API calls, no Docker)."""

import asyncio
import json
from pathlib import Path

from agent.budget import Budget
from agent.llm import LLMUnavailable
from agent.loop import AgentResult, run_agent
from agent.prompts import DONE_GUARD_NUDGE, no_tool_call_nudge
from agent.trajectory import read_trajectory
from tests.fakes import FakeEnv, FakeLLM, make_task, ok, reply
from tools.bash import make_bash_tool


def _run(
    tmp_path: Path,
    script: list,
    env: FakeEnv | None = None,
    max_steps: int = 10,
    max_cost: float = 1.0,
    done_guard: bool = False,
) -> tuple[AgentResult, FakeLLM, FakeEnv, list[dict]]:
    llm, env = FakeLLM(script), env or FakeEnv(patch="diff --git a/x.py b/x.py\n")
    path = tmp_path / "traj.jsonl"
    result = asyncio.run(
        run_agent(
            make_task(),
            env,
            llm,
            [make_bash_tool()],
            budget=Budget(max_cost),
            max_steps=max_steps,
            trajectory_path=path,
            done_guard=done_guard,
        )
    )
    return result, llm, env, read_trajectory(path)


def test_runs_tools_then_stops_on_done(tmp_path: Path) -> None:
    script = [
        reply(calls=[("bash", {"command": "grep -rn bug ."})]),
        reply("Looking at it.", calls=[("bash", {"command": "sed -i s/a/b/ x.py"})]),
        reply("Fixed the bug in x.py.\nDONE"),
    ]
    result, llm, env, _traj = _run(tmp_path, script)

    assert result.exit_reason == "done"
    assert result.steps == 3
    assert [c for c, _ in env.commands] == ["grep -rn bug .", "sed -i s/a/b/ x.py"]
    assert result.patch == "diff --git a/x.py b/x.py\n"
    assert result.cost_usd == 0.003
    assert (result.input_tokens, result.output_tokens) == (300, 30)
    # the tool output was fed back to the model on the next call
    last_tool_msg = llm.seen[1][-1]
    assert last_tool_msg["role"] == "tool"
    assert last_tool_msg["tool_call_id"] == "call_0"
    assert "ran: grep -rn bug ." in last_tool_msg["content"]


def test_trajectory_records_every_event(tmp_path: Path) -> None:
    script = [reply(calls=[("bash", {"command": "ls"})]), reply("DONE")]
    _, _, _, traj = _run(tmp_path, script)

    kinds = ["run_start", "llm_call", "tool_call", "llm_call", "run_end"]
    assert [e["type"] for e in traj] == kinds
    assert traj[0]["messages"][1]["content"].endswith("Something is broken.\n</issue>")
    assert traj[2]["tool"] == "bash"
    assert json.loads(traj[2]["arguments"]) == {"command": "ls"}
    assert traj[-1]["exit_reason"] == "done"
    assert traj[-1]["patch"].startswith("diff --git")


def test_hidden_test_data_never_reaches_the_model(tmp_path: Path) -> None:
    _, llm, _, _ = _run(tmp_path, [reply("DONE")])
    sent = json.dumps(llm.seen)
    task = make_task()
    for secret in [*task.fail_to_pass, *task.pass_to_pass, *task.hidden_test_files]:
        assert secret not in sent
    assert "test_hidden_behaviour" not in sent


def test_reply_without_tool_call_or_done_is_nudged(tmp_path: Path) -> None:
    script = [reply("I think the bug is in x.py."), reply("Fixed.\n**DONE**")]
    result, llm, _, traj = _run(tmp_path, script)

    assert result.exit_reason == "done"
    assert result.steps == 2
    assert llm.seen[1][-1] == {"role": "user", "content": no_tool_call_nudge(["bash"])}
    assert any(e["type"] == "note" for e in traj)


def test_done_inside_a_tool_call_turn_does_not_stop(tmp_path: Path) -> None:
    script = [reply("DONE", calls=[("bash", {"command": "ls"})]), reply("DONE")]
    result, _, env, _ = _run(tmp_path, script)
    assert result.steps == 2
    assert env.commands == [("ls", 60)]


def test_stops_at_max_steps(tmp_path: Path) -> None:
    script = [reply(calls=[("bash", {"command": "ls"})]) for _ in range(5)]
    result, _, env, _ = _run(tmp_path, script, max_steps=3)
    assert result.exit_reason == "max_steps"
    assert result.steps == 3
    assert len(env.commands) == 3


def test_stops_when_budget_exceeded(tmp_path: Path) -> None:
    script = [reply(calls=[("bash", {"command": "ls"})], cost=0.4) for _ in range(5)]
    result, _, env, traj = _run(tmp_path, script, max_cost=1.0)
    assert result.exit_reason == "budget"
    assert result.steps == 3  # 0.4 + 0.4 + 0.4 > 1.0 on the third call
    assert len(env.commands) == 2  # the over-budget turn's tool call is not executed
    assert traj[-1]["exit_reason"] == "budget"
    assert result.patch  # the patch so far is still collected


def test_tool_errors_are_returned_to_the_model(tmp_path: Path) -> None:
    script = [
        reply(calls=[("python", {"code": "1"})]),  # unknown tool
        reply(calls=[("bash", {"cmd": "ls"})]),  # wrong argument name
        reply(calls=[("bash", "{not json")]),  # malformed JSON
        reply("DONE"),
    ]
    result, _llm, env, traj = _run(tmp_path, script)

    assert result.exit_reason == "done"
    assert env.commands == []
    outputs = [e["output"] for e in traj if e["type"] == "tool_call"]
    assert outputs[0].startswith("ERROR: unknown tool 'python'")
    assert outputs[1].startswith("ERROR: invalid arguments for bash: command: Field required")
    assert outputs[2].startswith("ERROR: invalid arguments for bash")
    assert all(e["is_error"] for e in traj if e["type"] == "tool_call")


def test_multiple_tool_calls_in_one_turn_run_in_order(tmp_path: Path) -> None:
    script = [
        reply(calls=[("bash", {"command": "first"}), ("bash", {"command": "second"})]),
        reply("DONE"),
    ]
    _, llm, env, _ = _run(tmp_path, script)
    assert [c for c, _ in env.commands] == ["first", "second"]
    assert [m["tool_call_id"] for m in llm.seen[1][-2:]] == ["call_0", "call_1"]


def test_env_error_ends_run_as_error(tmp_path: Path) -> None:
    env = FakeEnv(fail_on="ls")
    result, _, _, traj = _run(tmp_path, [reply(calls=[("bash", {"command": "ls"})])], env=env)
    assert result.exit_reason == "error"
    assert result.error is not None and "EnvError" in result.error
    assert result.infra_error  # sandbox died: the runner will retry this
    assert traj[-1]["type"] == "run_end"


def test_llm_unavailable_is_an_infra_error(tmp_path: Path) -> None:
    script = [reply(calls=[("bash", {"command": "ls"})]), LLMUnavailable("503 after 6 tries")]
    result, _, _, _ = _run(tmp_path, script)
    assert result.exit_reason == "error"
    assert result.infra_error
    assert result.steps == 2


def test_other_llm_exception_is_not_an_infra_error(tmp_path: Path) -> None:
    result, _, _, traj = _run(tmp_path, [])  # FakeLLM raises: script exhausted
    assert result.exit_reason == "error"
    assert result.error is not None and "script exhausted" in result.error
    assert not result.infra_error  # e.g. context too long: counts against the run
    assert traj[-1]["exit_reason"] == "error"


def test_successful_run_is_not_an_infra_error(tmp_path: Path) -> None:
    result, _, _, _ = _run(tmp_path, [reply("DONE")])
    assert not result.infra_error


def test_custom_timeout_is_passed_to_sandbox(tmp_path: Path) -> None:
    env = FakeEnv(outputs={"pytest": ok("1 passed")})
    script = [reply(calls=[("bash", {"command": "pytest", "timeout": 300})]), reply("DONE")]
    _, _, env, _ = _run(tmp_path, script, env=env)
    assert env.commands == [("pytest", 300)]


# --- done_guard (Milestone 5, experiment 0) ---------------------------------------------


def test_done_guard_refuses_done_with_empty_patch(tmp_path: Path) -> None:
    fix = "sed -i s/a/b/ x.py"
    env = FakeEnv(patch="", patch_after={fix: "diff --git a/x.py b/x.py\n"})
    script = [
        reply("I updated x.py.\nDONE"),  # hallucinated fix: nothing changed yet
        reply(calls=[("bash", {"command": fix})]),
        reply("Fixed x.py.\nDONE"),
    ]
    result, llm, _, traj = _run(tmp_path, script, env=env, done_guard=True)
    assert result.exit_reason == "done"
    assert result.steps == 3
    assert result.patch.startswith("diff --git")
    assert llm.seen[1][-1] == {"role": "user", "content": DONE_GUARD_NUDGE}
    notes = [e["text"] for e in traj if e["type"] == "note"]
    assert notes == ["done_guard: DONE with an empty patch refused (1/2)"]


def test_done_guard_gives_up_after_max_rejections(tmp_path: Path) -> None:
    script = [reply("DONE"), reply("No change needed.\nDONE"), reply("Still none.\nDONE")]
    result, _, _, traj = _run(tmp_path, script, env=FakeEnv(patch=""), done_guard=True)
    assert result.exit_reason == "done"
    assert result.steps == 3  # refused twice, accepted the third time
    assert sum(e["type"] == "note" for e in traj) == 2


def test_done_guard_off_accepts_empty_done(tmp_path: Path) -> None:
    result, _, _, _ = _run(tmp_path, [reply("DONE")], env=FakeEnv(patch=""))
    assert result.exit_reason == "done"
    assert result.steps == 1


def test_done_guard_does_not_interfere_with_real_patches(tmp_path: Path) -> None:
    result, _, _, traj = _run(tmp_path, [reply("DONE")], done_guard=True)  # patch exists
    assert result.steps == 1
    assert not any(e["type"] == "note" for e in traj)
