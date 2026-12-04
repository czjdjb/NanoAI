"""Real SDK streams with incomplete terminal states, plus the local output guard."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from types import SimpleNamespace
import pytest
from nano_agent.loop import Agent
from nano_agent.models import OpenAIModel


@pytest.mark.parametrize("reason", ["length", None])
def test_real_sdk_incomplete_stream_does_not_execute_partial_tool(tmp_path, reason):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            frames = [
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0,
                    "id": "partial", "type": "function", "function": {"name": "write_file",
                    "arguments": '{"path":"x","content":"must not execute"}'}}]}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
                {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}},
            ]
            for frame in frames:
                frame.update(id="local", object="chat.completion.chunk", created=0, model="test")
                self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        model = OpenAIModel("test", f"http://127.0.0.1:{server.server_port}/v1", "test")
        agent = Agent(tmp_path, model, hooks_config={})
        result = agent.run("write x")
        assert result["status"] == "incomplete"
        assert not (tmp_path / "x").exists()
        assert result["metrics"][0]["prompt_tokens"] == 100
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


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
