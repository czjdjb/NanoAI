"""Explicit Windows-to-WSL bindings without rewriting audit history."""
import json
from pathlib import Path
import pytest
from nano_agent.loop import Agent, MockModel
from nano_agent.relocate import relocate_log
from nano_agent.session import Session, canonical
from nano_agent.tools import Tools

OLD = r"D:\nano-agent"


def old_session(root, finished=False):
    agent = Agent(root, MockModel(["done"]), hooks_config={})
    if finished:
        agent.run("task")
    else:
        agent.session.start_turn("Read the existing workspace file")
    path = agent.session.path
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["data"]["root"] = OLD
    path.write_text("".join(canonical(e) + "\n" for e in records))
    return agent, path


def test_relocation_appends_only_and_keeps_prefix_and_history(tmp_path):
    original_agent, path = old_session(tmp_path)
    original = path.read_bytes()
    result = relocate_log(path, tmp_path, OLD, tmp_path / "backup")
    assert result["status"] == "relocated"
    assert path.read_bytes().startswith(original)
    assert Path(result["backup"]).read_bytes() == original
    restored = Session(path, "ignored", original_agent.schemas, tmp_path)
    assert restored.messages == original_agent.session.messages
    assert restored.meta["root"] == str(tmp_path)
    assert restored.meta["path_aliases"] == {OLD: str(tmp_path)}


def test_old_absolute_path_works_through_pre_hook_and_tool(tmp_path):
    (tmp_path / "evidence.txt").write_text("EVIDENCE_MARKER")
    first, path = old_session(tmp_path)
    relocate_log(path, tmp_path, OLD, tmp_path / "backup")
    request = {"role": "assistant", "content": None, "tool_calls": [{"id": "read1", "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": OLD + r"\evidence.txt"})}}]}
    model = MockModel([request, "done"])
    agent = Agent(tmp_path, model, session_path=path, hooks_config={})
    assert agent.run()["status"] == "success"
    assert any("EVIDENCE_MARKER" in (m.get("content") or "") for m in model.requests[1]["messages"])
    assert not any(e["type"] == "hook_deny" for e in agent.session.events)


def test_relocated_finished_session_returns_cached_result_without_model_call(tmp_path):
    _, path = old_session(tmp_path, finished=True)
    relocate_log(path, tmp_path, OLD, tmp_path / "backup")
    original = path.read_bytes()
    model = MockModel()
    agent = Agent(tmp_path, model, session_path=path, hooks_config={})
    result = agent.run()
    assert result["status"] == "success" and result["session"] == str(path)
    assert not model.requests and path.read_bytes() == original


@pytest.mark.parametrize("path", [r"D:\nano-agent-other\x", r"D:\nano-agent\..\escape", r"D:\nano-agent\.nano_agent\state", r"D:\nano-agent\hooks.json"])
def test_alias_cannot_bypass_boundaries_or_protected_writes(tmp_path, path):
    tools = Tools(tmp_path, path_aliases={OLD: str(tmp_path)})
    with pytest.raises(ValueError):
        tools.call("write_file", {"path": path, "content": "bad"})


def test_relocation_is_idempotent_and_supports_windows_glob(tmp_path):
    _, path = old_session(tmp_path)
    relocate_log(path, tmp_path, OLD, tmp_path / "backup")
    before = path.read_bytes()
    assert relocate_log(path, tmp_path, OLD, tmp_path / "another-backup")["status"] == "unchanged"
    assert path.read_bytes() == before
    (tmp_path / "a.txt").write_text("a")
    tools = Tools(tmp_path, path_aliases={OLD: str(tmp_path)})
    assert "a.txt" in tools.call("glob", {"pattern": OLD + r"\*.txt"})
