"""Regressions at real persistence, context, model and observation boundaries."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import pytest
from nano_agent.compaction import compact
from nano_agent.loop import Agent, Config, MockModel
from nano_agent.protocol import ContextBudgetError
from nano_agent.session import Session
from nano_agent.trace import inspect_request, replay


def call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }]}


def test_compact_preserves_entire_current_task_and_latest_validation(tmp_path):
    session = Session(None, "STATIC PREFIX 中文", [], tmp_path)
    session.add({"role": "user", "content": "old task"})
    session.add({"role": "assistant", "content": "old observations " * 5000})
    task = "Requirements:\n" + "keep this requirement; " * 120 + "\nFINAL_REQUIREMENT"
    session.start_turn(task)
    session.emit("hook_block", reason="LATEST_VALIDATION", projects_message=True)
    prefix = session.messages[0]["content"].encode()
    assert compact(session, 4500)
    assert {"role": "user", "content": task} in session.messages
    assert any("LATEST_VALIDATION" in m["content"] for m in session.messages)
    assert session.messages[0]["content"].encode() == prefix


def test_compact_refuses_to_discard_current_task_when_it_cannot_fit(tmp_path):
    session = Session(None, "STATIC", [], tmp_path)
    session.start_turn("requirement; " * 1000 + "FINAL_REQUIREMENT")
    before = copy.deepcopy(session.messages)
    with pytest.raises(ContextBudgetError, match="No task requirements were discarded"):
        compact(session, 3000)
    assert session.messages == before


def test_compact_does_not_move_previous_turn_answer_after_new_task(tmp_path):
    session = Session(None, "STATIC", [], tmp_path)
    session.start_turn("old task")
    session.add({"role": "assistant", "content": "large old answer" * 1000})
    session.add({"role": "assistant", "content": "OLD_TURN_FINAL_ANSWER"})
    session.start_turn("NEW_TASK")
    compact(session, 2000)
    assert not any(m.get("content") == "OLD_TURN_FINAL_ANSWER" for m in session.messages)
    assert {"role": "user", "content": "NEW_TASK"} in session.messages


def test_agent_reports_task_context_limit_before_querying_model(tmp_path):
    model = MockModel()
    agent = Agent(tmp_path, model, config=Config(context_limit=8000), hooks_config={})
    result = agent.run("requirement; " * 1000 + "FINAL_REQUIREMENT")
    assert result["status"] == "context_limit"
    assert not model.requests
    assert agent.session.task.prompt.endswith("FINAL_REQUIREMENT")


def test_atomic_turn_input_and_block_survive_replay(tmp_path):
    path = tmp_path / "s.jsonl"
    session = Session(path, "STATIC", [], tmp_path)
    session.start_turn("FULL_TASK")
    session.emit("hook_block", reason="REPAIR_THIS", projects_message=True)
    original = path.read_bytes()
    restored = Session(path, "ignored", [], tmp_path)
    assert restored.messages == session.messages
    assert restored.task.prompt == "FULL_TASK" and restored.task.stop_blocks == 1
    assert sum(m["content"] == "FULL_TASK" for m in restored.messages) == 1
    assert path.read_bytes() == original


def test_legacy_crash_between_turn_start_and_user_message_is_repaired(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.emit("turn_start", prompt="CRITICAL_USER_TASK")
    path, original = first.session.path, first.session.path.read_bytes()
    model = MockModel(["done"])
    second = Agent(tmp_path, model, session_path=path, hooks_config={})
    assert second.run()["status"] == "success"
    assert {"role": "user", "content": "CRITICAL_USER_TASK"} in model.requests[0]["messages"]
    assert path.read_bytes().startswith(original)
    third = Agent(tmp_path, MockModel(), session_path=path, hooks_config={})
    assert sum(m["content"] == "CRITICAL_USER_TASK" for m in third.session.messages) == 1


def test_legacy_committed_tool_result_is_recovered_without_reexecution(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn("write once")
    first.session.add(call("write_file", path="x", content="original"))
    first.session.emit("tool_call", id="call_1", tool="write_file", arguments='{}')
    (tmp_path / "x").write_text("actual side effect")
    first.session.emit("tool_result", id="call_1", tool="write_file", result="COMMITTED_RESULT")
    model = MockModel(["done"])
    second = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    assert second.run()["status"] == "success"
    assert model.requests[0]["messages"][-1]["content"] == "COMMITTED_RESULT"
    assert (tmp_path / "x").read_text() == "actual side effect"


def test_legacy_stop_feedback_gap_is_repaired_once(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.emit("turn_start", prompt="task")
    first.session.add({"role": "user", "content": "task"})
    first.session.emit("hook_block", reason="FIX_THIS")
    model = MockModel(["done"])
    second = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    second.run()
    assert {"role": "user", "content": "Stop Hook BLOCK: FIX_THIS"} in model.requests[0]["messages"]
    third = Agent(tmp_path, MockModel(), session_path=first.session.path, hooks_config={})
    assert sum(m.get("content") == "Stop Hook BLOCK: FIX_THIS" for m in third.session.messages) == 1


def test_finished_legacy_session_resume_is_readonly_and_does_not_query_model(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.emit("turn_start", prompt="task without original user message")
    first.session.emit("turn_end", status="success", answer="legacy answer", metrics=[])
    original = first.session.path.read_bytes()
    model = MockModel()
    second = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    assert second.run()["answer"] == "legacy answer"
    assert not model.requests and first.session.path.read_bytes() == original


@pytest.mark.parametrize("reason", ["length", "content_filter", None, "hard_output_limit", "stop"])
def test_incomplete_or_inconsistent_model_finish_never_executes_partial_tools(tmp_path, reason):
    request = call("write_file", path="must_not_exist", content="partial effect")
    request["_finish_reason"] = reason
    model = MockModel([request])
    agent = Agent(tmp_path, model, hooks_config={})
    assert agent.run("write a complete result")["status"] == "incomplete"
    assert not (tmp_path / "must_not_exist").exists()
    assert not any(e["type"] == "tool_call" for e in agent.session.events)
    assert any(e["type"] == "model_attempt" for e in agent.session.events)


def test_tool_budget_rejects_whole_batch_without_partial_effects(tmp_path):
    request = call("write_file", path="a", content="a")
    another = call("write_file", path="b", content="b")["tool_calls"][0]
    another["id"] = "call_2"
    request["tool_calls"].append(another)
    agent = Agent(tmp_path, MockModel([request]), config=Config(max_tool_calls=1), hooks_config={})
    assert agent.run("write both")["status"] == "tool_limit"
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_resume_keeps_spent_model_budget(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn("task")
    first.session.emit("model_request", step_id=1)
    model = MockModel()
    second = Agent(tmp_path, model, config=Config(max_turns=1), session_path=first.session.path, hooks_config={})
    assert second.run()["status"] == "turn_limit"
    assert not model.requests


def test_resume_keeps_spent_tool_budget_and_usage(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn("task")
    first.session.emit("tool_call", id="old", tool="read_file", arguments="{}")
    first.session.emit("model_metrics", prompt_tokens=9, completion_tokens=2, cached_tokens=None, estimated=True, ttft_ms=1)
    model = MockModel([call("write_file", path="x", content="bad")])
    second = Agent(tmp_path, model, config=Config(max_tool_calls=1), session_path=first.session.path, hooks_config={})
    result = second.run()
    assert result["status"] == "tool_limit" and not (tmp_path / "x").exists()
    assert result["metrics"][0]["prompt_tokens"] == 9


def test_resume_cannot_bypass_stop_retry_limit(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn("task")
    for _ in range(3):
        first.session.emit("hook_block", reason="still invalid", projects_message=True)
    model = MockModel()
    second = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    assert second.run()["status"] == "stop_limit"
    assert not model.requests


def test_time_budget_stops_after_model_before_any_tool_side_effect(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("nano_agent.loop.time.perf_counter", lambda: now[0])
    def model_step(messages, tools):
        now[0] = 2.0
        return call("write_file", path="x", content="too late")
    agent = Agent(tmp_path, MockModel([model_step]), config=Config(max_seconds=1), hooks_config={})
    assert agent.run("do work")["status"] == "time_limit"
    assert not (tmp_path / "x").exists()


def test_bad_observer_cannot_change_task_or_mutate_log(tmp_path):
    def bad(event):
        event["data"].clear()
        raise RuntimeError("console is broken")
    agent = Agent(tmp_path, MockModel(["done"]), observer=bad, hooks_config={})
    result = agent.run("keep this task")
    assert result["status"] == "success" and result["observer_errors"]
    assert agent.session.task.prompt == "keep this task"
    assert json.loads(agent.session.path.read_text().splitlines()[0])["data"]["prefix"]


def test_live_trace_shows_allowed_hooks_without_raw_file_contents(tmp_path):
    import io
    from nano_agent.trace import ConsoleTrace
    (tmp_path / "a.txt").write_text("SECRET_RAW_MARKER")
    stream = io.StringIO()
    agent = Agent(tmp_path, MockModel([call("read_file", path="a.txt"), "done"]),
                  observer=ConsoleTrace(stream), hooks_config={})
    assert agent.run("read file")["status"] == "success"
    trace = stream.getvalue()
    assert "hook_pre" in trace and "hook_post" in trace and "decision=allow" in trace
    assert "estimated=True" in trace and "cached=N/A" in trace
    assert "SECRET_RAW_MARKER" not in trace


@pytest.mark.parametrize("dynamic", [False, True])
def test_readonly_replay_reconstructs_exact_wire_request(tmp_path, dynamic):
    (tmp_path / "a.txt").write_text("evidence")
    model = MockModel([call("read_file", path="a.txt"), "done"])
    agent = Agent(tmp_path, model, config=Config(dynamic_prefix=dynamic), hooks_config={})
    agent.run("read evidence")
    path, before = agent.session.path, agent.session.path.read_bytes()
    request = inspect_request(path, 2)
    assert request["messages"] == model.requests[1]["messages"]
    assert request["tools"] == model.requests[1]["tools"]
    assert request["prefix_hash_matches"] and request["tools_hash_matches"]
    assert "tool_result" in replay(path)
    assert path.read_bytes() == before


def test_replay_torn_tail_does_not_repair_or_write_file(tmp_path):
    path = tmp_path / "s.jsonl"
    Session(path, "STATIC", [], tmp_path)
    with path.open("ab") as stream:
        stream.write(b'{"partial":')
    before = path.read_bytes()
    assert "TORN TAIL" in replay(path)
    assert path.read_bytes() == before


def test_shell_exit_code_and_status_are_preserved(tmp_path):
    from nano_agent.tools import Tools
    outcome = Tools(tmp_path).execute("run_shell", {"command": "git status --short"})
    assert outcome.status == "error" and outcome.exit_code != 0
    assert "exit_code=" in outcome.output


def test_no_skills_does_not_load_or_advertise_index(tmp_path):
    skill = tmp_path / "skills/demo/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text('---\nname: demo\ndescription: INDEX_MARKER\n---\nBODY')
    agent = Agent(tmp_path, MockModel(), config=Config(skills=False), hooks_config={})
    assert "INDEX_MARKER" not in agent.prefix
    assert not any(s["function"]["name"] == "load_skill" for s in agent.schemas)


@pytest.mark.parametrize("options", [{"max_tool_calls":0}, {"max_seconds":0}, {"max_seconds":float("nan")}, {"max_stop_retries":True}])
def test_new_budget_limits_are_validated(options):
    with pytest.raises(ValueError):
        Config(**options)


@pytest.mark.parametrize("name", ["repair", "context", "resume", "subagent"])
def test_demo_has_actual_checks_and_cli_replay(tmp_path, name):
    from nano_agent.demo import run_demo
    result = run_demo(name, tmp_path)
    assert result["status"] == "success", result
    assert result["checks"] and all(result["checks"].values())
    assert result["mock"] is True
    script = Path(__file__).resolve().parents[1] / "main.py"
    before = Path(result["session"]).read_bytes()
    process = subprocess.run([sys.executable, str(script), "--replay", result["session"], "--step", "1"], capture_output=True, text=True, timeout=20)
    assert process.returncode == 0, process.stderr
    request = json.loads(process.stdout)
    assert request["prefix_hash_matches"] and request["tools_hash_matches"]
    assert Path(result["session"]).read_bytes() == before
