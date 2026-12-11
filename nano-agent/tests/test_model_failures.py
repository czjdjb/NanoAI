"""Real SDK streams with incomplete terminal states, plus the local output guard."""
import json
from types import SimpleNamespace
import pytest
from nano_agent.loop import Agent, Config
from nano_agent.models import OpenAIModel


@pytest.mark.parametrize("reason", ["length", None])
def test_real_sdk_incomplete_stream_does_not_execute_partial_tool(tmp_path, reason, sse_server):
    frames = [
        {"choices": [{"index": 0, "delta": {"content": "provisional", "tool_calls": [{"index": 0,
            "id": "partial", "type": "function", "function": {"name": "write_file",
            "arguments": '{"path":"x","content":"must not execute"}'}}]}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}},
    ]
    with sse_server(frames) as (url, requests):
        model = OpenAIModel("test", url, "test")
        observed = []
        agent = Agent(tmp_path, model, Config(stream_events=True), hooks_config={}, observer=observed.append)
        try:
            result = agent.run("write x")
        finally:
            model.close()
        assert result["status"] == "incomplete"
        assert not (tmp_path / "x").exists()
        assert result["metrics"][0]["prompt_tokens"] == 100
        assert [e["data"]["text"] for e in observed if e["type"] == "model_delta"] == ["provisional"]
        assert not any(e["type"] == "model_delta" for e in agent.session.events)



def test_adapter_local_output_guard_marks_incomplete():
    class Stream:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            delta = SimpleNamespace(content="x" * 130000, tool_calls=None)
            yield SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=None)])
    model = OpenAIModel.__new__(OpenAIModel)
    model.model = "synthetic"
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: Stream())))
    response = model.complete([], [])
    assert response.finish_reason == "hard_output_limit"
    assert len(response.message["content"]) <= 64000
    assert not response.message.get("tool_calls")
