"""Model I/O only: streamed function calls, terminal reasons and honest metrics."""
import copy
import os
import time
from urllib.parse import urlparse
from .compaction import token_bound
from .protocol import ModelResponse


class MockModel:
    """Explicit local scripts, including optional callbacks; never model inference."""

    def __init__(self, script=None, child=None):
        self.script = list(script or [])
        self.child = child
        self.requests = []

    def fork(self):
        return self.child or MockModel(["Read-only investigation complete."])

    def complete(self, messages, tools):
        started = time.perf_counter()
        self.requests.append(copy.deepcopy({"messages": messages, "tools": tools}))
        item = self.script.pop(0) if self.script else "Mock completed. No remote model was called."
        if callable(item):
            item = item(copy.deepcopy(messages), copy.deepcopy(tools))
        if isinstance(item, ModelResponse):
            return copy.deepcopy(item)
        message = {"role": "assistant", "content": item} if isinstance(item, str) else copy.deepcopy(item)
        reason = message.pop("_finish_reason", "tool_calls" if message.get("tool_calls") else "stop")
        elapsed = (time.perf_counter() - started) * 1000
        metrics = {
            "prompt_tokens": (token_bound(messages) + token_bound(tools) + 3) // 4,
            "completion_tokens": (token_bound(message) + 3) // 4,
            "cached_tokens": None, "estimated": True,
            "ttft_ms": elapsed, "duration_ms": elapsed, "finish_reason": reason,
        }
        return ModelResponse(message, metrics, reason)


class OpenAIModel:
    def __init__(self, model, base_url=None, api_key=None, max_output_tokens=2048, thinking=None):
        from openai import OpenAI
        if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool) or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.model = model
        if thinking not in (None, 'disabled', 'enabled'):
            raise ValueError('thinking must be disabled, enabled or omitted')
        self.thinking = thinking
        self.max_output_tokens = max_output_tokens
        key_name = 'DEEPSEEK_API_KEY' if urlparse(base_url or '').hostname == 'api.deepseek.com' else 'OPENAI_API_KEY'
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.getenv(key_name) or "local",
            timeout=60, max_retries=1,
        )

    def fork(self):
        return self  # Shared transport; conversation state is always an explicit input.

    def close(self):
        self.client.close()

    def complete(self, messages, tools):
        return self.complete_stream(messages, tools, None)

    def complete_stream(self, messages, tools, on_delta):
        try:
            return self._complete(messages, tools, on_delta)
        except Exception as exc:
            key = getattr(self.client, 'api_key', None)
            if key and key in str(exc):
                raise ValueError(str(exc).replace(key, '[REDACTED]')) from None
            raise

    def _complete(self, messages, tools, on_delta=None):
        started = time.perf_counter()
        first, usage, finish_reason = None, None, None
        content, reasoning, calls = "", "", {}
        params = {
            "model": self.model, "messages": messages, "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": getattr(self, "max_output_tokens", 2048),
        }
        if tools:
            params["tools"] = tools
        if getattr(self, 'thinking', None) is not None:
            params['extra_body'] = {'thinking': {'type': self.thinking}}
        with self.client.chat.completions.create(**params) as stream:
            for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                reason = getattr(choice, "finish_reason", None)
                if reason is not None:
                    finish_reason = reason
                if first is None and (delta.content or delta.tool_calls):
                    first = (time.perf_counter() - started) * 1000
                content += delta.content or ""
                reasoning += getattr(delta, 'reasoning_content', None) or ''
                for part in delta.tool_calls or []:
                    call = calls.setdefault(part.index, {
                        "id": "", "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    call["id"] += part.id or ""
                    if part.function:
                        call["function"]["name"] += part.function.name or ""
                        call["function"]["arguments"] += part.function.arguments or ""
                size = len(content) + len(reasoning) + sum(len(c["function"]["arguments"]) for c in calls.values())
                if size > 128000:
                    # Partial JSON is an audit attempt, never a runnable tool request.
                    content = content[:64000]
                    calls = {}
                    finish_reason = "hard_output_limit"
                    break
                if on_delta is not None and delta.content:
                    on_delta(delta.content)
        message = {"role": "assistant", "content": content or None}
        if reasoning:
            message['reasoning_content'] = reasoning[:64000] if finish_reason == 'hard_output_limit' else reasoning
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        values = usage.model_dump() if usage else {}
        details = values.get("prompt_tokens_details") or {}
        cached = values.get("prompt_cache_hit_tokens", details.get("cached_tokens"))
        metrics = {
            "prompt_tokens": values.get("prompt_tokens"),
            "completion_tokens": values.get("completion_tokens"),
            "cached_tokens": cached, "estimated": False, "ttft_ms": first,
            "duration_ms": (time.perf_counter() - started) * 1000,
            "finish_reason": finish_reason,
        }
        return ModelResponse(message, metrics, finish_reason)
