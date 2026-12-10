"""Behavioral contracts: every test names a real break at the agent boundary."""
import json
import subprocess
import sys
from pathlib import Path
import pytest


def call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_" + name, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}]}


def test_kernel_middleware_unloads_and_tools_are_sorted():
    from nano_agent.kernel import Kernel
    k = Kernel()
    k.register("z", "z", {}, lambda: "z", owner="demo")
    k.register("a", "a", {}, lambda: "a")
    k.use("demo", lambda name, args, nxt: nxt(name, args) + "!")
    assert k.execute("a", {}) == "a!"
    assert [t["function"]["name"] for t in k.schemas()] == ["a", "z"]
    k.unload("demo")
    assert k.execute("a", {}) == "a"
    with pytest.raises(ValueError):
        k.execute("z", {})


def test_session_append_only_resume_and_torn_tail(tmp_path):
    from nano_agent.session import Session
    path = tmp_path / "session.jsonl"
    s = Session(path, "fixed", [], tmp_path)
    s.add({"role": "user", "content": "task"})
    original = path.read_bytes()
    with path.open("ab") as f:
        f.write(b'{"partial":')
    resumed = Session(path, "ignored", [], tmp_path)
    assert resumed.messages[0]["content"] == "fixed"
    assert resumed.messages[-1]["content"] == "task"
    assert path.read_bytes().startswith(original)
    again = Session(path, "ignored", [], tmp_path)
    assert again.messages == resumed.messages
    assert any(e["type"] == "recovery" for e in again.events)


def test_session_recovers_orphan_without_reexecuting(tmp_path):
    from nano_agent.session import Session
    p = tmp_path / "s.jsonl"
    s = Session(p, "fixed", [], tmp_path)
    s.add(call("write_file", path="x", content="x"))
    s.recover_pending()
    assert s.messages[-1]["role"] == "tool"
    assert "interrupted" in s.messages[-1]["content"].lower()
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("name,args", [
    ("run_shell", {"command": "rm -rf /"}),
    ("run_shell", {"command": "python -c 'open(\"../victim\",\"w\").write(\"bad\")'"}),
    ("write_file", {"path": "../victim", "content": "bad"}),
    ("write_file", {"path": ".nano_agent/session.jsonl", "content": "bad"}),
])
def test_pre_hook_denies_without_host_damage(tmp_path, name, args):
    from nano_agent.loop import Agent, MockModel
    victim = tmp_path.parent / "victim"
    victim.write_text("safe", encoding="utf-8")
    agent = Agent(tmp_path, MockModel([call(name, **args), "done"]))
    agent.run("try")
    assert victim.read_text(encoding="utf-8") == "safe"
    assert any(e["type"] == "hook_deny" for e in agent.session.events)
    assert not (tmp_path / "victim").exists()


def test_normalized_and_absolute_escape_are_denied(tmp_path):
    from nano_agent.tools import Tools
    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    for candidate in [str(outside / "x"), "nested/../../outside/x"]:
        with pytest.raises(ValueError, match="outside workspace"):
            Tools(tmp_path).call("write_file", {"path": candidate, "content": "bad"})
    assert not (outside / "x").exists()


def test_spill_preview_and_line_readback(tmp_path):
    from nano_agent.spill import Spill
    from nano_agent.tools import Tools
    from nano_agent.session import Session
    s = Session(None, "fixed", [], tmp_path)
    raw = "".join(f"row {i:04d} " + "x" * 50 + "\n" for i in range(800))
    view = Spill(tmp_path, s).process(raw)
    event = next(e for e in s.events if e["type"] == "spill")
    relative = event["data"]["path"]
    assert (tmp_path / relative).read_text(encoding="utf-8") == raw
    assert len(view) < 1200 and relative in view
    result = Tools(tmp_path).call("read_file", {"path": relative, "start": 501, "end": 502})
    assert "row 0500" in result and "row 0501" in result
    assert "row 0499" not in result


def hook_script(root, name, body):
    script = root / name
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


def test_post_hook_transforms_real_tool_result(tmp_path):
    from nano_agent.loop import Agent, MockModel
    cmd = hook_script(tmp_path, "post.py", 'import json,sys\nx=json.load(sys.stdin)\nprint(json.dumps({"decision":"allow","result":x["result"].strip()+" POST"}))')
    (tmp_path / "x").write_text("value  \n", encoding="utf-8")
    a = Agent(tmp_path, MockModel([call("read_file", path="x"), "done"]), hooks_config={"PostToolUse": [cmd]})
    a.run("read")
    assert any(m["role"] == "tool" and m["content"].endswith("POST") for m in a.session.messages)
    assert any(e["type"] == "hook_post" for e in a.session.events)


def test_stop_block_injects_reason_and_repair_then_allows(tmp_path):
    from nano_agent.loop import Agent, MockModel
    cmd = hook_script(tmp_path, "check.py", 'import json,pathlib\np=pathlib.Path("answer.txt")\nok=p.exists() and p.read_text()=="fixed"\nprint(json.dumps({"decision":"allow" if ok else "block","reason":"answer must be fixed"}))')
    model = MockModel([call("write_file", path="answer.txt", content="wrong"), "finished", call("write_file", path="answer.txt", content="fixed"), "repaired"])
    a = Agent(tmp_path, model, hooks_config={"Stop": [cmd]})
    result = a.run("fix")
    assert result["status"] == "success" and (tmp_path / "answer.txt").read_text() == "fixed"
    blocks = [e for e in a.session.events if e["type"] == "hook_block"]
    assert len(blocks) == 1
    assert any("answer must be fixed" in (m.get("content") or "") for m in model.requests[2]["messages"])
    assert sum(e["type"] == "turn_start" for e in a.session.events) == 1


def test_stop_retry_limit_is_finite(tmp_path):
    from nano_agent.loop import Agent, MockModel, Config
    cmd = hook_script(tmp_path, "block.py", 'print(\'{"decision":"block","reason":"still bad"}\')')
    a = Agent(tmp_path, MockModel(["done"] * 10), config=Config(max_stop_retries=2), hooks_config={"Stop": [cmd]})
    result = a.run("task")
    assert result["status"] == "stop_limit"
    assert len(a.metrics) == 3


def test_invalid_hook_json_fails_closed(tmp_path):
    from nano_agent.hooks import Hooks
    cmd = hook_script(tmp_path, "bad.py", 'print("not-json")')
    decision = Hooks(tmp_path, {"Stop": [cmd]}).stop("done")
    assert decision["decision"] == "block"
    assert "ERROR" in decision["reason"]


def test_subagent_isolated_readonly_and_parent_log_small(tmp_path):
    from nano_agent.loop import Agent, MockModel
    raw = "PRIVATE_RAW_MARKER " * 2000
    (tmp_path / "research.txt").write_text(raw, encoding="utf-8")
    child = MockModel([call("read_file", path="research.txt"), "short summary"])
    parent = MockModel([call("spawn_subagent", task="inspect research.txt"), "done"], child=child)
    a = Agent(tmp_path, parent)
    a.run("inspect")
    log = a.session.path.read_text(encoding="utf-8")
    assert "short summary" in log and "PRIVATE_RAW_MARKER" not in log
    names = [t["function"]["name"] for t in child.requests[0]["tools"]]
    assert set(names) == {"read_file", "glob", "grep"}
    assert not any(m["content"] == "inspect" for m in child.requests[0]["messages"])
    assert len(log) < 16000
    assert any(e["type"] == "subagent_metrics" for e in a.session.events)


def test_compaction_reduces_context_preserving_prefix_and_pairs(tmp_path):
    from nano_agent.session import Session
    from nano_agent.compaction import compact, token_bound
    s = Session(None, "STATIC\n瑙勫垯\n", [], tmp_path)
    s.add({"role": "user", "content": "original task"})
    for i in range(10):
        s.add(call("read_file", path=f"file{i}"))
        s.add({"role": "tool", "tool_call_id": "call_read_file", "content": "FAIL " * 2000})
    before = token_bound(s.messages)
    prefix = s.messages[0]["content"].encode()
    assert compact(s, 3500)
    assert token_bound(s.messages) < before / 3
    assert s.messages[0]["content"].encode() == prefix
    assert any("original task" in (m.get("content") or "") for m in s.messages)
    assert s.events[-1]["type"] == "compact"


def test_skill_index_only_and_explicit_load(tmp_path):
    from nano_agent.skills import Skills
    p = tmp_path / "skills/demo/SKILL.md"
    p.parent.mkdir(parents=True)
    p.write_text('---\nname: demo\ndescription: checks\n---\nBODY_SECRET', encoding="utf-8")
    s = Skills(tmp_path)
    assert "checks" in s.index and "BODY_SECRET" not in s.index
    assert "BODY_SECRET" in s.load("demo")
    with pytest.raises(ValueError):
        s.load("../outside")


def test_static_and_dynamic_wire_prefix(tmp_path):
    from nano_agent.loop import Agent, MockModel, Config
    (tmp_path / "x").write_text("x")
    for dynamic in [False, True]:
        m = MockModel([call("read_file", path="x"), "done"])
        a = Agent(tmp_path, m, config=Config(dynamic_prefix=dynamic), session_path=tmp_path / f"{dynamic}.jsonl")
        a.run("task")
        one, two = [r["messages"][0]["content"] for r in m.requests]
        assert (one != two) is dynamic
        assert a.session.messages[0]["content"] == a.prefix
        assert m.requests[0]["tools"] == m.requests[1]["tools"]


def test_hard_limits_report_errors_instead_of_crashing(tmp_path):
    from nano_agent.loop import Agent, MockModel, Config
    a = Agent(tmp_path, MockModel(["x" * 100000]), config=Config(input_limit=1000))
    with pytest.raises(ValueError, match='input limit'):
        a.run("y" * 100000)
    result = a.run('small complete task')
    # A visible hard-limit preview is recoverable output, not a complete answer.
    assert result["status"] == "incomplete"
    assert "TRUNCATED" in result["answer"]
    assert a.session.messages[1]["content"] == 'small complete task'


def test_file_tools_edit_glob_grep_and_safe_shell(tmp_path):
    from nano_agent.tools import Tools
    t = Tools(tmp_path)
    t.call("write_file", {"path": "a.txt", "content": "one\ntwo\n"})
    t.call("edit_file", {"path": "a.txt", "old": "two", "new": "three"})
    assert "a.txt" in t.call("glob", {"pattern": "*.txt"})
    assert "three" in t.call("grep", {"pattern": "three"})
    assert "hello" in t.call("run_shell", {"command": "echo hello"})
    with pytest.raises(ValueError):
        t.call("edit_file", {"path": "a.txt", "old": "missing", "new": "x"})


def test_cli_resume_from_interrupted_log(tmp_path):
    from nano_agent.loop import Agent, MockModel
    a = Agent(tmp_path, MockModel([]))
    a.session.emit("turn_start", prompt="continue")
    a.session.add({"role": "user", "content": "continue"})
    script = Path(__file__).resolve().parents[1] / "main.py"
    proc = subprocess.run([sys.executable, str(script), "--mock", "--workspace", str(tmp_path), "--resume", str(a.session.path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    records = [json.loads(x) for x in a.session.path.read_text().splitlines()]
    assert records[-1]["type"] == "turn_end"
    assert records[-1]["data"]["status"] == "success"
    assert sum(e["type"] == "turn_start" for e in records) == 1


def test_mcp_unconfigured_is_empty():
    from nano_agent.mcp_bridge import MCPBridge
    with MCPBridge(None) as bridge:
        assert bridge.tools == []


def test_read_single_giant_line_is_bounded(tmp_path):
    from nano_agent.tools import Tools
    (tmp_path / "huge").write_text("x" * 2_000_000, encoding="utf-8")
    result = Tools(tmp_path).call("read_file", {"path": "huge"})
    assert len(result) < 1_001_000
    assert "TRUNCATED" in result


def test_torn_tail_already_has_newline_is_resumable_twice(tmp_path):
    from nano_agent.session import Session
    p = tmp_path / "torn.jsonl"
    Session(p, "fixed", [], tmp_path)
    with p.open("ab") as f:
        f.write(b'{"torn":\n')
    Session(p, "fixed", [], tmp_path)
    again = Session(p, "fixed", [], tmp_path)
    assert again.messages == [{"role": "system", "content": "fixed"}]


def test_mcp_real_stdio_and_plugin_unload(tmp_path):
    from nano_agent.mcp_bridge import MCPBridge
    from nano_agent.kernel import Kernel
    server = Path(__file__).with_name("mcp_server.py")
    with MCPBridge([{"name": "test", "command": sys.executable, "args": [str(server)]}]) as bridge:
        kernel = Kernel()
        bridge.register(kernel)
        assert kernel.execute("mcp_test_echo", {"text": "real stdio"}) == "real stdio"
        kernel.unload("mcp")
        assert not bridge.thread.is_alive()


def test_resume_rejects_different_schema(tmp_path):
    from nano_agent.session import Session
    p = tmp_path / "s.jsonl"
    Session(p, "fixed", [], tmp_path)
    with pytest.raises(ValueError, match="schema mismatch"):
        Session(p, "fixed", [{"different": True}], tmp_path)


def test_long_post_hook_does_not_destroy_spill_original(tmp_path):
    from nano_agent.loop import Agent, MockModel
    raw = "".join(f"line {i}: " + "x" * 100 + "\n" for i in range(900))
    (tmp_path / "large.txt").write_text(raw)
    cmd = hook_script(tmp_path, "post.py", 'import json,sys\np=json.load(sys.stdin)\nprint(json.dumps({"decision":"allow","result":p["result"].strip()}))')
    a = Agent(tmp_path, MockModel([call("read_file",path="large.txt",start=1,end=900), "done"]), hooks_config={"PostToolUse":[cmd]})
    a.run("read all")
    spilled = next(e for e in a.session.events if e["type"] == "spill")
    full = (tmp_path / spilled["data"]["path"]).read_text()
    assert "line 899:" in full
    assert len(full) > 90000


def test_compact_retains_newest_task_and_stop_reason(tmp_path):
    from nano_agent.session import Session
    from nano_agent.compaction import compact
    s = Session(None, "FIXED", [], tmp_path)
    s.emit("turn_start", prompt="old task")
    s.add({"role":"user","content":"old task"})
    s.add({"role":"assistant","content":"old result" * 10000})
    s.emit("turn_start", prompt="NEW_TASK_MARKER")
    s.add({"role":"user","content":"NEW_TASK_MARKER"})
    s.add(call("read_file", path="x"))
    s.add({"role":"tool","tool_call_id":"call_read_file","content":"huge"*2000})
    s.emit("hook_block", reason="NEW_BLOCK_MARKER")
    s.add({"role":"user","content":"NEW_BLOCK_MARKER"})
    compact(s, 3000)
    serialized = json.dumps(s.messages)
    assert "NEW_TASK_MARKER" in serialized and "NEW_BLOCK_MARKER" in serialized


def test_plugin_install_rolls_back_and_cleanup_runs():
    from nano_agent.kernel import Kernel
    k = Kernel()
    cleaned = []
    def good(kernel):
        kernel.register("demo", "demo", {}, lambda: "ok", owner="demo")
        return lambda: cleaned.append("closed")
    k.install("demo", good)
    assert k.execute("demo", {}) == "ok"
    k.unload("demo")
    assert cleaned == ["closed"]
    def broken(kernel):
        kernel.register("bad", "bad", {}, lambda: "bad", owner="bad")
        raise RuntimeError("setup failed")
    with pytest.raises(RuntimeError):
        k.install("bad", broken)
    with pytest.raises(ValueError):
        k.execute("bad", {})


@pytest.mark.parametrize("options", [{"max_turns":0},{"input_limit":0},{"context_limit":100},{"max_stop_retries":-1}])
def test_invalid_limits_have_clear_errors(options):
    from nano_agent.loop import Config
    with pytest.raises(ValueError):
        Config(**options)


def test_cli_invalid_limits_prints_clean_error(tmp_path):
    script = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run([sys.executable, str(script), "--mock", "--workspace", str(tmp_path), "--max-turns", "0", "hi"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "ERROR" in result.stderr and "Traceback" not in result.stderr


def test_resume_torn_utf8_tail_preserves_bytes(tmp_path):
    from nano_agent.session import Session
    p = tmp_path / "utf8.jsonl"
    Session(p, "fixed", [], tmp_path)
    fragment = b'{"text":"' + "中".encode()[:2]
    with p.open("ab") as f:
        f.write(fragment)
    before = p.read_bytes()
    Session(p, "fixed", [], tmp_path)
    again = Session(p, "fixed", [], tmp_path)
    assert p.read_bytes().startswith(before)
    assert again.messages == [{"role":"system","content":"fixed"}]


def test_spill_giant_line_can_read_middle_with_offset(tmp_path):
    from nano_agent.session import Session
    from nano_agent.spill import Spill
    from nano_agent.tools import Tools
    s = Session(None, "fixed", [], tmp_path)
    raw = "a" * 70000 + "MIDDLE_EVIDENCE" + "z" * 70000
    Spill(tmp_path,s).process(raw)
    relative = s.events[-1]["data"]["path"]
    result = Tools(tmp_path).call("read_file", {"path":relative,"start":1,"end":1,"offset":69995,"max_chars":100})
    assert "MIDDLE_EVIDENCE" in result and len(result) < 500
    assert "offset=" in result


def test_mcp_keeps_full_json_schema_refs():
    from nano_agent.kernel import Kernel
    from nano_agent.mcp_bridge import MCPBridge
    schema = {"type":"object","properties":{"arg":{"$ref":"#/$defs/Arg"}},"required":["arg"],"$defs":{"Arg":{"type":"object","properties":{"x":{"type":"integer"}}}}}
    bridge = MCPBridge(None)
    bridge.tools = [{"name":"mcp_nested","description":"nested","schema":schema}]
    k = Kernel()
    bridge.register(k)
    assert k.schemas()[0]["function"]["parameters"] == schema


def test_ntfs_aliases_cannot_bypass_validator_protection(tmp_path):
    from nano_agent.tools import Tools
    validator = tmp_path / "validator.py"
    validator.write_text("safe")
    t = Tools(tmp_path, protected=[validator])
    for candidate in ["validator.py::$DATA", "hooks.json::$DATA", "hooks.json."]:
        with pytest.raises(ValueError):
            t.path(candidate, write=True)
    assert validator.read_text() == "safe"


def test_hook_protects_script_and_module_entry_files(tmp_path):
    from nano_agent.hooks import Hooks
    (tmp_path / "verify.ps1").write_text("safe")
    (tmp_path / "module_check.py").write_text("safe")
    for argv, file in [(["powershell","-File","verify.ps1"], "verify.ps1"), (["python","-m","module_check"], "module_check.py")]:
        decision = Hooks(tmp_path, {"Stop":[argv]}).pre("write_file", {"path":file,"content":"bad"})
        assert decision["decision"] == "deny"
        assert (tmp_path / file).read_text() == "safe"


def test_torn_first_event_resumes_twice(tmp_path):
    from nano_agent.session import Session
    p = tmp_path / "first.jsonl"
    fragment = b'{"v":1,"seq":'
    p.write_bytes(fragment)
    Session(p, "fixed", [], tmp_path)
    again = Session(p, "fixed", [], tmp_path)
    assert p.read_bytes().startswith(fragment)
    assert again.messages == [{"role":"system","content":"fixed"}]


def test_nonzero_hook_keeps_block_reason(tmp_path):
    from nano_agent.hooks import Hooks
    cmd = hook_script(tmp_path, "reason.py", 'import sys\nprint(\'{"decision":"block","reason":"FIX_SOMETHING_SPECIFIC"}\')\nsys.exit(1)')
    decision = Hooks(tmp_path,{"Stop":[cmd]}).stop("done")
    assert decision["decision"] == "block"
    assert "FIX_SOMETHING_SPECIFIC" in decision["reason"]


def test_mcp_startup_timeout_cancels_owner_thread(monkeypatch):
    import asyncio
    import concurrent.futures
    import threading
    from nano_agent.mcp_bridge import MCPBridge
    cleaned = threading.Event()
    bridge = MCPBridge([{"unused":True}], startup_timeout=0.05)
    async def stalled():
        try:
            await asyncio.sleep(60)
        finally:
            cleaned.set()
    monkeypatch.setattr(bridge,"_owner",stalled)
    with pytest.raises(concurrent.futures.TimeoutError):
        bridge.__enter__()
    assert cleaned.is_set() and not bridge.thread.is_alive()


def test_custom_hook_config_is_protected(tmp_path):
    from nano_agent.loop import Agent, MockModel
    source = tmp_path / "quality.json"
    source.write_text('{"Stop":[]}')
    a = Agent(tmp_path, MockModel([call("write_file",path="quality.json",content="bad"),"done"]), hooks_config={"Stop":[]}, hooks_path=source)
    a.run("attempt")
    assert source.read_text() == '{"Stop":[]}'
    assert any(e["type"] == "hook_deny" for e in a.session.events)


def test_schema_wire_order_independent_of_registration_dict_order():
    from nano_agent.kernel import Kernel
    first, second = Kernel(), Kernel()
    first.register("t","t",{"a":{"type":"string"},"b":{"type":"integer"}},lambda **args:"ok")
    second.register("t","t",{"b":{"type":"integer"},"a":{"type":"string"}},lambda **args:"ok")
    assert json.dumps(first.schemas()) == json.dumps(second.schemas())
