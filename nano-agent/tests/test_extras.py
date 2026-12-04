import json
from pathlib import Path
import subprocess
import sys
import pytest
from nano_agent.extras import Extras
from nano_agent.loop import Agent, MockModel


def fixture(root):
    base = root / "extras"
    base.mkdir()
    (base / "review.md").write_text("Review carefully.\nTASK: {{task}}")
    (base / "python.md").write_text("RULE_MARKER: verify actual behavior.")
    rows = [{"kind":"prompt","name":"review","path":"review.md"},
            {"kind":"rule","name":"python","path":"python.md"}]
    (base / "manifest.json").write_text(json.dumps({"version":1,"resources":rows}))
    return base


def test_template_and_explicit_rule_enter_actual_request_and_atomic_log(tmp_path):
    fixture(tmp_path)
    model = MockModel(["done"])
    agent = Agent(tmp_path, model, hooks_config={}, extra_rules=["python"])
    assert agent.run("inspect sample.py", template="review")["status"] == "success"
    messages = model.requests[0]["messages"]
    assert "RULE_MARKER" in messages[0]["content"]
    assert messages[1]["content"] == "Review carefully.\nTASK: inspect sample.py"
    header = agent.session.events[0]["data"]
    turn = next(e["data"] for e in agent.session.events if e["type"] == "turn_start")
    assert header["resources"][0]["name"] == "python"
    assert len(turn["resources"][0]["sha256"]) == 64
    assert turn["resources"][0]["name"] == "review"


def test_no_selection_is_optional_and_does_not_read_bad_manifest(tmp_path):
    base = fixture(tmp_path)
    (base / "manifest.json").write_text("invalid")
    agent = Agent(tmp_path, MockModel(["done"]), hooks_config={})
    assert agent.run("hello")["status"] == "success"
    assert "RULE_MARKER" not in agent.prefix


def test_resume_keeps_snapshot_when_rule_and_template_files_change(tmp_path):
    base = fixture(tmp_path)
    first = Agent(tmp_path, MockModel(["done"]), hooks_config={}, extra_rules=["python"])
    first.run("task", template="review")
    prefix = first.prefix
    before = first.session.path.read_bytes()
    (base / "manifest.json").write_text("invalid after original run")
    second = Agent(tmp_path, MockModel(), hooks_config={}, session_path=first.session.path)
    assert second.run()["status"] == "success" and second.prefix == prefix
    assert first.session.path.read_bytes() == before
    with pytest.raises(ValueError, match="frozen"):
        Agent(tmp_path, MockModel(), hooks_config={}, session_path=first.session.path, extra_rules=["python"])


@pytest.mark.parametrize("bad", ["../outside.md", "/tmp/outside.md", "D:/outside.md"])
def test_manifest_rejects_unsafe_paths(tmp_path, bad):
    base = fixture(tmp_path)
    (base / "manifest.json").write_text(json.dumps({"version":1,"resources":[{"kind":"rule","name":"bad","path":bad}]}))
    with pytest.raises(ValueError):
        Extras(tmp_path).list()


def test_symlink_escape_and_large_resource_are_rejected(tmp_path):
    base = fixture(tmp_path)
    outside = tmp_path / "outside.md"
    outside.write_text("outside")
    (base / "link.md").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        Extras(tmp_path)._path("link.md")
    (base / "python.md").write_text("x" * 32001)
    with pytest.raises(ValueError, match="32000"):
        Extras(tmp_path).rules(["python"])


def test_unknown_template_variable_and_expansion_limit(tmp_path):
    base = fixture(tmp_path)
    (base / "review.md").write_text("{{task}} {{secret}}")
    with pytest.raises(ValueError, match="no other variables"):
        Extras(tmp_path).render("review", "task")
    (base / "review.md").write_text("{{task}}{{task}}")
    with pytest.raises(ValueError, match="64000"):
        Extras(tmp_path).render("review", "x" * 40000)


def test_cli_list_and_mock_template(tmp_path):
    fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / "main.py"
    listed = subprocess.run([sys.executable,str(script),"--workspace",str(tmp_path),"--list-extras"],capture_output=True,text=True,timeout=15)
    assert listed.returncode == 0, listed.stderr
    assert len(json.loads(listed.stdout)) == 2
    assert not (tmp_path / ".nano_agent").exists()
    proc = subprocess.run([sys.executable,str(script),"--workspace",str(tmp_path),"--mock","--template","review","--rule","python","inspect file"],capture_output=True,text=True,timeout=15)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    events = [json.loads(line) for line in Path(result["session"]).read_text().splitlines()]
    assert next(e["data"]["prompt"] for e in events if e["type"]=="turn_start").endswith("inspect file")
