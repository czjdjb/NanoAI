"""Real OpenAI SDK against a local SSE endpoint: no external API or fee."""
import json
import pytest


@pytest.mark.parametrize("cache_usage,expected", [
    ({"prompt_cache_hit_tokens": 80}, 80),
    ({"prompt_tokens_details": {"cached_tokens": 60}}, 60),
    ({}, None),
])
def test_openai_stream_tool_deltas_usage_and_ttft(cache_usage, expected, sse_server):
    from nano_agent.loop import OpenAIModel
    frames = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_", "arguments": '{"path":'}}]}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": '"x"}'}}]}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107, **cache_usage}},
    ]
    with sse_server(frames) as (url, requests):
        model = OpenAIModel("test", url, "test")
        message, metrics = model.complete([{"role": "user", "content": "read x"}], [])
        function = message["tool_calls"][0]["function"]
        assert function == {"name": "read_file", "arguments": '{"path":"x"}'}
        assert message["tool_calls"][0]["id"] == "call_1"
        assert metrics["prompt_tokens"] == 100 and metrics["completion_tokens"] == 7
        assert metrics["cached_tokens"] == expected
        assert metrics["ttft_ms"] >= 0 and metrics["estimated"] is False
        assert requests[0]["stream_options"] == {"include_usage": True}

