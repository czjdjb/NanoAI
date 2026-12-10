"""Replaceable policies preserve task boundaries and saved session choices."""
import copy
import pytest
from nano_agent.compaction import CONTEXT_POLICIES, token_bound
from nano_agent.demo import call
from nano_agent.loop import Agent, Config, MockModel
from nano_agent.protocol import ContextBudgetError
from nano_agent.session import Session


@pytest.mark.parametrize("name", tuple(CONTEXT_POLICIES))
def test_policy_preserves_task_and_prefix_or_refuses_without_mutation(tmp_path, name):
    session = Session(None, "FIXED", [], tmp_path)
    session.start_turn("TASK_END_MUST_SURVIVE")
    session.add(call("read_file", path="old-evidence.txt"))
    session.add({"role": "tool", "tool_call_id": session.messages[-1]["tool_calls"][0]["id"], "content": "large" * 3000})
    session.emit("hook_block", reason="VALIDATION", projects_message=True)
    before = copy.deepcopy(session.messages)
    policy = CONTEXT_POLICIES[name]()
    if name == "full":
        with pytest.raises(ContextBudgetError):
            policy.prepare(session, 3000)
        assert session.messages == before
    else:
        policy.prepare(session, 3000)
        assert token_bound(session.messages) <= 3000
        text = str(session.messages)
        assert "TASK_END_MUST_SURVIVE" in text and "VALIDATION" in text
        assert ("REFERENCE HISTORY" in text) == (name == "compact-v1")
        assert session.messages[0] == before[0]


@pytest.mark.parametrize("name", tuple(CONTEXT_POLICIES))
def test_resume_keeps_policy_and_rejects_explicit_switch(tmp_path, name):
    first = Agent(tmp_path, MockModel(["done"]), Config(context_policy=name), hooks_config={})
    first.run("task")
    path, original = first.session.path, first.session.path.read_bytes()
    resumed = Agent(tmp_path, MockModel(), session_path=path, hooks_config={})
    assert resumed.context.name == name and resumed.run()["status"] == "success"
    other = "recent-v2" if name != "recent-v2" else "compact-v1"
    with pytest.raises(ValueError, match="frozen"):
        Agent(tmp_path, MockModel(), Config(context_policy=other), session_path=path, hooks_config={})
    assert path.read_bytes() == original


def test_original_log_without_component_metadata_still_resumes(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn("legacy")
    path = first.session.path
    # Recreate the original header shape in this isolated fixture only.
    import json
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[0]["data"].pop("components")
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
    resumed = Agent(tmp_path, MockModel(["done"]), session_path=path, hooks_config={})
    assert resumed.context.name == "compact-v1" and resumed.run()["status"] == "success"


@pytest.mark.parametrize("name", ["compact-v1", "recent-v2"])
def test_context_demo_exercises_selected_implementation(tmp_path, name):
    from nano_agent.demo import run_demo
    result = run_demo("context", tmp_path, context_policy=name)
    assert result["status"] == "success" and all(result["checks"].values())


def test_standalone_legacy_compaction_keeps_validation_without_turn_event(tmp_path):
    session = Session(None, "FIXED", [], tmp_path)
    session.add({"role": "user", "content": "TASK"})
    session.add({"role": "assistant", "content": "old" * 5000})
    session.emit("hook_block", reason="LEGACY_VALIDATION")
    CONTEXT_POLICIES["compact-v1"]().prepare(session, 2000)
    assert "LEGACY_VALIDATION" in str(session.messages)
