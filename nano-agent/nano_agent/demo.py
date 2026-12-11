"""Four deterministic, inspectable scenarios using the real Agent and tools."""
import json
from pathlib import Path
import re
import sys
from uuid import uuid4
from .loop import Agent, Config
from .models import MockModel

NAMES = ("repair", "context", "resume", "subagent", "budget")


def call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "demo_" + uuid4().hex, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }]}


def _run(root, model, prompt, observer, config=None, hooks=None, session=None):
    agent = Agent(root, model, config=config, hooks_config=hooks or {},
                  session_path=session, observer=observer)
    try:
        result = agent.run(prompt)
        return result, agent
    finally:
        agent.kernel.close()


def repair(root, observer):
    (root / "math_ops.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    checker = root / "check.py"
    checker.write_text('''import json, runpy, sys
p = json.load(sys.stdin)
decision = {"decision": "allow", "reason": ""}
if p["event"] == "PostToolUse":
    decision["result"] = p["result"].rstrip()
if p["event"] == "Stop":
    try:
        add = runpy.run_path("math_ops.py")["add"]
        assert add(2, 3) == 5 and add(-2, 1) == -1, "add must add both inputs"
        decision["reason"] = "behavior checks passed"
    except Exception as exc:
        decision = {"decision": "block", "reason": str(exc)}
print(json.dumps(decision))
''', encoding="utf-8")
    command = [sys.executable, str(checker)]
    hooks = {event: [command] for event in ("PreToolUse", "PostToolUse", "Stop")}
    model = MockModel([
        call("read_file", path="math_ops.py"),
        call("edit_file", path="math_ops.py", old="return a - b", new="return 0"),
        "Initial solution is ready.",
        call("edit_file", path="math_ops.py", old="return 0", new="return a + b"),
        call("read_file", path="math_ops.py"),
        "Fixed add and passed the external behavior validator.",
    ])
    result, agent = _run(root, model, "Fix add for positive and negative integers.", observer, hooks=hooks)
    kinds = [e["type"] for e in agent.session.events]
    return result, {
        "stop_blocked_once": kinds.count("hook_block") == 1,
        "post_hook_ran": "hook_post" in kinds,
        "actual_file_repaired": "return a + b" in (root / "math_ops.py").read_text(),
        "validator_allowed_finish": result["status"] == "success",
    }


def context(root, observer, context_policy=None):
    (root / "research.txt").write_text("".join(f"row {i:04d}: " + "x" * 140 + "\n" for i in range(320)), encoding="utf-8")

    def read_spill(messages, tools):
        for message in reversed(messages):
            matches = re.findall(r"\.nano_agent/spill/[a-f0-9]+\.txt", message.get("content") or "")
            if matches:
                return call("read_file", path=matches[0], start=2, end=4, max_chars=200)
        raise ValueError("demo expected a visible Spill reference")

    script = [call("read_file", path="research.txt", start=i, end=i + 79) for i in (1, 41, 81, 121, 161, 201)]
    model = MockModel([*script, read_spill, "Inspected large outputs through Spill and preserved the task through compaction."])
    result, agent = _run(root, model, "Inspect research.txt; keep FINAL_REQUIREMENT in scope.", observer,
                         config=Config(context_limit=8000, max_turns=16, context_policy=context_policy))
    spills = [e for e in agent.session.events if e["type"] == "spill"]
    return result, {
        "spill_created_real_files": bool(spills) and all((root/e["data"]["path"]).exists() for e in spills),
        "spill_readback_used": any(e["type"] == "tool_call" and ".nano_agent/spill/" in e["data"]["arguments"] for e in agent.session.events),
        "compaction_ran": any(e["type"] == "compact" for e in agent.session.events),
        "prefix_unchanged": all(r["messages"][0]["content"] == agent.prefix for r in model.requests),
        "task_requirement_retained": all("FINAL_REQUIREMENT" in json.dumps(r["messages"]) for r in model.requests),
    }


def resume(root, observer):
    first = Agent(root, MockModel(), hooks_config={}, observer=observer)
    first.session.start_turn("Inspect the interrupted operation before taking further action.")
    pending = call("write_file", path="marker.txt", content="written exactly once")
    first.session.add(pending)
    request = pending["tool_calls"][0]
    first.session.emit("tool_call", id=request["id"], tool="write_file", arguments=request["function"]["arguments"])
    # An explicit crash checkpoint: side effect happened, result was not committed.
    (root / "marker.txt").write_text("written exactly once", encoding="utf-8")
    path = first.session.path
    first.kernel.close()
    model = MockModel([call("read_file", path="marker.txt"), "Inspected the file; the interrupted write was not replayed."])
    result, agent = _run(root, model, None, observer, session=path)
    return result, {
        "same_session_resumed": result["session"] == str(path),
        "unknown_effect_reported": any("side effect unknown" in (m.get("content") or "") for m in model.requests[0]["messages"]),
        "write_not_replayed": sum(e["type"] == "tool_call" and e["data"]["tool"] == "write_file" for e in agent.session.events) == 1,
        "only_one_task_input": sum(e["type"] == "turn_start" for e in agent.session.events) == 1,
    }


def subagent(root, observer, handoff_policy=None):
    (root / "research.txt").write_text("RAW_CHILD_ONLY " * 400 + "\nkeyword=FOUND\n", encoding="utf-8")
    answer = "Evidence: research.txt:2 keyword=FOUND."
    if handoff_policy == "evidence":
        answer = json.dumps({"finding": "keyword=FOUND", "refs": [["research.txt", 2]], "limits": ""})
    child = MockModel([call("read_file", path="research.txt"), answer])
    model = MockModel([call("spawn_subagent", task="Read research.txt and return the keyword with a source location."),
                       "Child reported keyword=FOUND with source evidence."], child=child)
    result, agent = _run(root, model, "Find the keyword using an isolated read-only child.", observer,
                         config=Config(handoff_policy=handoff_policy))
    log = agent.session.path.read_text(encoding="utf-8")
    child_names = {t["function"]["name"] for t in child.requests[0]["tools"]}
    handoff = next(e["data"]["result"] for e in agent.session.events
                   if e["type"] == "tool_result" and e["data"]["tool"] == "spawn_subagent")
    result["handoff"] = handoff
    expected = '"refs":[["research.txt",2]]' if handoff_policy == "evidence" else "research.txt:2"
    return result, {
        "raw_child_observations_not_in_parent_log": "RAW_CHILD_ONLY" not in log,
        "child_tools_readonly": child_names == {"read_file", "glob", "grep"},
        "child_usage_accounted": any(m.get("scope") == "subagent" for m in result["metrics"]),
        "summary_contains_evidence": expected in handoff,
    }


def budget(root, observer, budget_policy=None):
    policy = budget_policy or 'shared-v2'
    child = MockModel(['Child investigation complete.'])
    model = MockModel([call('spawn_subagent', task='Brief read-only investigation.'), 'Parent complete.'], child=child)
    result, agent = _run(root, model, 'Investigate with a child under a two-call budget.', observer,
                         config=Config(max_turns=2, budget_policy=policy))
    expected = 'turn_limit' if policy == 'shared-v2' else 'success'
    checks = {'selected_policy': agent.budget.name == policy,
              'child_ran': len(child.requests) == 1,
              'expected_budget_behavior': result['status'] == expected,
              'durable_child_usage': any(e['type'] == 'subagent_usage' for e in agent.session.events) == (policy == 'shared-v2')}
    result['task_status'] = result['status']
    result['status'] = 'success' if all(checks.values()) else 'demo_failed'
    result['budget_policy'] = policy
    result['actual_model_calls'] = len(result['metrics'])
    return result, checks


def run_demo(name, workspace, observer=None, context_policy=None, budget_policy=None, handoff_policy=None):
    if name not in NAMES:
        raise ValueError("unknown demo")
    if context_policy and name != "context":
        raise ValueError("--context-policy with --demo is supported by the context comparison demo")
    if budget_policy and name != 'budget':
        raise ValueError('--budget-policy with --demo is supported by the budget comparison demo')
    if handoff_policy and name != 'subagent':
        raise ValueError('--handoff-policy with --demo is supported by the subagent demo')
    root = Path(workspace).resolve() / ".nano_agent/demos" / f"{name}-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=False)
    runners = {"repair": repair, "context": context, "resume": resume, "subagent": subagent, 'budget': budget}
    selections = {"budget": budget_policy, "context": context_policy, "subagent": handoff_policy}
    result, checks = runners[name](root, observer, selections[name]) if name in selections else runners[name](root, observer)
    result.update(demo=name, workspace=str(root), checks=checks, mock=True,
                  metrics_note="Scripted behavior; tokens estimated; TTFT is local replay time; cache N/A.")
    if result["status"] != "success" or not all(checks.values()):
        result["status"] = "demo_failed"
    return result
