"""Strict Qwen tool-call decoding; no inference dependencies or executable text."""
import json
import re
from uuid import uuid4

MAX_FRAME = 1024 * 1024
MAX_OUTPUT = 128000


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text):
    def invalid(value):
        raise ValueError(f"non-finite JSON value: {value}")
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=invalid)


def decode_response(text, tools, stopped_by_eos):
    """Return an ordinary ModelResponse payload; truncated calls never execute."""
    message = {"role": "assistant", "content": text[:64000]}
    if len(text) > MAX_OUTPUT:
        return message, "hard_output_limit"
    if not stopped_by_eos:
        return message, "length"
    try:
        body = text.strip()
        if body.startswith("<think>"):
            _, separator, body = body.partition("</think>")
            if not separator:
                raise ValueError("unclosed thinking block")
            body = body.strip()
        if "<think>" in body or "</think>" in body:
            raise ValueError("unexpected thinking marker")
        if "<|im_" in body or "<tool_response>" in body:
            raise ValueError("unexpected chat control marker")
        matches = list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", body, re.S))
        remainder = re.sub(r"<tool_call>\s*.*?\s*</tool_call>", "", body, flags=re.S)
        if "<tool_call" in remainder or "</tool_call" in remainder:
            raise ValueError("unbalanced tool-call markers")
        available = {tool["function"]["name"] for tool in tools}
        calls = []
        for match in matches:
            payload = strict_json(match.group(1))
            if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
                raise ValueError("tool call needs exactly name and arguments")
            name, arguments = payload["name"], payload["arguments"]
            if not isinstance(name, str) or name not in available:
                raise ValueError("model requested an unavailable tool")
            if isinstance(arguments, str):
                arguments = strict_json(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            calls.append({"id": "nv_" + uuid4().hex, "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False),
            }})
        if calls:
            return {"role": "assistant", "content": remainder.strip() or None, "tool_calls": calls}, "tool_calls"
        return {"role": "assistant", "content": body}, "stop"
    except (ValueError, TypeError, KeyError) as exc:
        return {"role": "assistant", "content": f"Invalid nano-vllm output: {exc}\n" + text[:4000]}, "invalid_tool_call"
