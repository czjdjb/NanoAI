"""Regressions at the observer and read-only handoff boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

from nano_agent.demo import call
from nano_agent.loop import Agent, Config, MockModel
from nano_agent.session import read_events


def test_cli_streams_before_terminal_frame_and_keeps_stdout_json(tmp_path, sse_server):
    saw_draft = Event()

    def frames():
        yield {"choices": [{"index": 0, "delta": {
            "content": "First\n", "reasoning_content": "private draft"}, "finish_reason": None}]}
        finish = "stop" if saw_draft.wait(8) else "length"
        yield {"choices": [{"index": 0, "delta": {"content": "last\x1b"}, "finish_reason": finish}]}

    entry = Path(__file__).resolve().parents[1] / "main.py"
    with sse_server(frames()) as (address, _):
        with subprocess.Popen(
            [sys.executable, str(entry), "--workspace", str(tmp_path), "--base-url", address,
             "--model", "test", "--stream-events", "Give a short answer"],
            env={**os.environ, "OPENAI_API_KEY": "test"}, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as proc:
            first = proc.stderr.readline()
            saw_draft.set()
            stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0
    assert first == "[draft step=1] First\n"
    assert "last\\x1b" in stderr and "private draft" not in first + stderr
    result = json.loads(stdout)
    assert result["answer"] == "First\nlast\x1b"
    events, _ = read_events(result["session"])
    assert not any(e["type"] == "model_delta" for e in events)
    assert any(e["type"] == "hook_stop" and e["data"]["decision"] == "allow" for e in events)


def test_observer_failure_does_not_abort_stream_or_save_exception_text(tmp_path):
    class StreamModel(MockModel):
        def complete_stream(self, messages, tools, on_delta):
            on_delta("private incomplete text")
            return self.complete(messages, tools)

    def observer(event):
        if event["type"] == "model_delta":
            raise ValueError(event["data"]["text"])

    agent = Agent(tmp_path, StreamModel(["done"]), Config(stream_events=True), hooks_config={}, observer=observer)
    result = agent.run("inspect")
    assert result["answer"] == "done"
    assert result["observer_errors"] == ["ValueError: temporary observer callback failed"]
    assert "private incomplete text" not in agent.session.path.read_text()


@pytest.mark.parametrize(("policy", "reference", "formatted"), [
    ("summary", ["settings.txt", 2], False),
    ("evidence", ["settings.txt", 2], True),
    ("evidence", ["settings.txt", 1], False),
    ("evidence", ["../settings.txt", 2], False),
    ("evidence", ["settings.txt", True], False),
])
def test_handoff_accepts_only_observed_workspaced_lines(tmp_path, policy, reference, formatted):
    (tmp_path / "settings.txt").write_text("unread\ntimeout=60\n", encoding="utf-8")
    report = {"finding": "Default timeout is 60 s", "refs": [reference], "limits": "Deployment override unknown"}
    answer = json.dumps(report)
    child = MockModel([call("read_file", path="settings.txt", start=2, end=2), answer])
    parent = MockModel([call("spawn_subagent", task="Check timeout"), "done"], child=child)
    agent = Agent(tmp_path, parent, Config(handoff_policy=policy), hooks_config={})
    result = agent.run("Check timeout")
    assert result["status"] == "success" and len(result["metrics"]) == 4
    handoff = parent.requests[1]["messages"][-1]["content"]
    if formatted:
        assert json.loads(handoff.removeprefix("[success] ")) == report
    elif policy == "summary":
        assert handoff == "[success] " + answer
    else:
        assert handoff.startswith("[unverified handoff; verify sources]")
    task = child.requests[0]["messages"][-1]["content"]
    assert task.startswith("Check timeout")
    assert ("compact JSON" in task) == (policy == "evidence")


def test_resume_inherits_handoff_and_rejects_strategy_switch(tmp_path):
    old = Agent(tmp_path, MockModel(["done"]), Config(handoff_policy="evidence"), hooks_config={})
    old.run("task")
    assert Agent(tmp_path, MockModel(), session_path=old.session.path, hooks_config={}).handoff.name == "evidence"
    with pytest.raises(ValueError, match="handoff policy is frozen"):
        Agent(tmp_path, MockModel(), Config(handoff_policy="summary"), session_path=old.session.path, hooks_config={})
