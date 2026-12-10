"""Parser and real subprocess-boundary tests, with an explicitly fake engine."""
import json
from pathlib import Path
import sys
import pytest

from nano_agent.loop import Agent, Config
from nano_agent.nanovllm import NanoVLLMModel
from nano_agent.nanovllm_protocol import decode_response

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
CALL = '<tool_call>{"name":"read_file","arguments":{"path":"notes.txt"}}</tool_call>'


def test_qwen_multiple_tools_thinking_is_not_executable():
    message, reason = decode_response('<think>' + CALL + '</think>Inspecting.\n' + CALL + CALL, TOOLS, True)
    assert reason == "tool_calls" and message["content"] == "Inspecting."
    assert len(message["tool_calls"]) == 2
    assert len({call["id"] for call in message["tool_calls"]}) == 2
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"path": "notes.txt"}


@pytest.mark.parametrize("text", [
    CALL + '<tool_call>{',
    '<tool_call>{"name":"write_file","arguments":{}}</tool_call>',
    '<tool_call>{"name":"read_file","name":"write_file","arguments":{}}</tool_call>',
    '<tool_call>{"name":"read_file","arguments":[]}</tool_call>',
    '<tool_call>{"name":"read_file","arguments":{"path":NaN}}</tool_call>',
    '<think>' + CALL,
    CALL + '<|im_start|>user',
])
def test_malformed_batch_is_all_or_nothing(text):
    message, reason = decode_response(text, TOOLS, True)
    assert reason == "invalid_tool_call"
    assert "tool_calls" not in message


def test_length_capped_output_never_becomes_a_tool_call():
    message, reason = decode_response(CALL, TOOLS, False)
    assert reason == "length" and "tool_calls" not in message


@pytest.fixture
def fake_backend(tmp_path):
    repo, model = tmp_path / "fake-repo", tmp_path / "model"
    (repo / "nanovllm").mkdir(parents=True)
    model.mkdir()
    (repo / "transformers.py").write_text('''
import json
class AutoTokenizer:
    eos_token_id = 0
    @classmethod
    def from_pretrained(cls, *args, **kwargs): return cls()
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is False
        return list(json.dumps(messages).encode())
    def decode(self, tokens, **kwargs): return bytes(tokens).decode()
''')
    (repo / "nanovllm/__init__.py").write_text('''
import json, os, time
class SamplingParams:
    def __init__(self, **kwargs): self.__dict__.update(kwargs)
class LLM:
    def __init__(self, *args, **kwargs):
        print('Python startup diagnostics', flush=True)
        os.write(1, b'Native startup diagnostics\\n')
    def generate(self, prompts, params, **kwargs):
        messages = json.loads(bytes(prompts[0]))
        task = messages[-1]['content']
        if task == 'HANG': time.sleep(10)
        if any(m['role'] == 'tool' for m in messages):
            text = 'Observed: ' + messages[-1]['content']
        else:
            text = '<tool_call>{"name":"read_file","arguments":{"path":"notes.txt"}}</tool_call>'
        tokens = list(text.encode())
        if task != 'TRUNCATE': tokens.append(0)
        return [{'text': text, 'token_ids': tokens}]
''')
    return repo, model


def adapter(fake_backend, **kwargs):
    repo, model = fake_backend
    return NanoVLLMModel(model, repo, sys.executable, max_output_tokens=512, **kwargs)


def test_worker_preserves_venv_executable_path(fake_backend, tmp_path):
    link = tmp_path / "venv-python"
    try:
        link.symlink_to(sys.executable)
    except OSError:
        pytest.skip("symlink not available")
    repo, model = fake_backend
    backend = NanoVLLMModel(model, repo, link)
    assert backend.python == link.absolute()
    backend.close()


def test_worker_and_agent_actual_read_tools_and_cleanup(fake_backend, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("real file content: 9137")
    with adapter(fake_backend) as model:
        assert model.process is None  # Lazy startup, no GPU used by list/replay.
        assert model.fork() is model
        agent = Agent(workspace, model, Config(subagents=False, skills=False), hooks_config={})
        result = agent.run("Read notes.txt")
        assert result["status"] == "success"
        assert "9137" in result["answer"]
        assert result["summary"]["model_calls"] == 2
        assert result["summary"]["tool_calls"] == 1
        assert all(m["ttft_ms"] is None and m["estimated"] is False for m in result["metrics"])
        process = model.process
        assert process.poll() is None
    assert process.poll() is not None
    assert "Native startup diagnostics" in model._diagnostic_tail


def test_context_overflow_is_rejected_without_poisoning_worker(fake_backend):
    with adapter(fake_backend, max_model_len=1024) as model:
        with pytest.raises(ValueError, match="tokenized prompt"):
            model.complete([{"role": "user", "content": "x" * 1200}], TOOLS)
        response = model.complete([{"role": "user", "content": "Read notes.txt"}], TOOLS)
        assert response.finish_reason == "tool_calls"


def test_timeout_kills_owned_worker(fake_backend):
    model = adapter(fake_backend, timeout=1)
    with pytest.raises(RuntimeError, match="exceeded"):
        model.complete([{"role": "user", "content": "HANG"}], TOOLS)
    assert model.closed and model.process.poll() is not None


def test_truncated_complete_tool_text_does_not_execute(fake_backend, tmp_path):
    (tmp_path / "notes.txt").write_text("must not read")
    with adapter(fake_backend) as model:
        agent = Agent(tmp_path, model, Config(subagents=False, skills=False), hooks_config={})
        result = agent.run("TRUNCATE")
        assert result["status"] == "incomplete"
        assert result["summary"]["tool_calls"] == 0


def test_cli_default_and_missing_local_backend_paths(monkeypatch):
    import main
    monkeypatch.setattr(sys, "argv", ["main.py", "--mock", "test"])
    assert main.parse_args().backend == "openai"
    monkeypatch.setattr(sys, "argv", ["main.py", "--backend", "nano-vllm", "test"])
    with pytest.raises(SystemExit):
        main.parse_args()
