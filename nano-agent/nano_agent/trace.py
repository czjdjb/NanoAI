"""Readable live events and read-only reconstruction of an actual model request."""
import copy
import hashlib
import sys
from .session import canonical, project_message, read_events

TERMINAL_CONTROLS = {code: f"\\x{code:02x}" for code in (*range(32), *range(127, 160)) if code not in (9, 10)}


def _number(value):
    return "N/A" if value is None else f"{value:.3f}"


def format_event(event):
    kind, data = event["type"], event["data"]
    head = f"[{event['seq']:04d} {kind}]"
    if kind == "model_request":
        details = (f"step={data['step_id']} messages={data['message_count']} "
                   f"input={data.get('input_bytes', data['context_bytes'])} bytes "
                   f"prefix={data['prefix_sha256'][:12]}")
    elif kind == "model_metrics":
        details = (f"estimated={data.get('estimated')} TTFT={_number(data.get('ttft_ms'))} ms "
                   f"duration={_number(data.get('duration_ms'))} ms "
                   f"tokens={data.get('prompt_tokens')}/{data.get('completion_tokens')} "
                   f"cached={data.get('cached_tokens') if data.get('cached_tokens') is not None else 'N/A'} "
                   f"finish={data.get('finish_reason')}")
    elif kind == "tool_call":
        details = f"step={data.get('step_id')} tool={data['tool']} id={data['id']}"
    elif kind == "tool_result":
        details = (f"tool={data['tool']} status={data.get('status', 'legacy')} "
                   f"exit={data.get('exit_code')} duration={_number(data.get('duration_ms'))} ms "
                   f"observation={len(data['result'])} chars")
    elif kind in {"hook_pre", "hook_post", "hook_block", "hook_deny", "hook_stop"}:
        details = f"tool={data.get('tool', '-')} decision={data.get('decision', kind)}"
        if data.get("reason"):
            details += " reason=" + str(data["reason"])[:200]
    elif kind == "compact":
        details = f"context={data['before']} -> {data['after']} bytes task_preserved={data.get('task_preserved')}"
    elif kind == "spill":
        details = f"{data['chars']} chars -> {data['path']}"
    elif kind == "turn_start":
        details = f"task={len(data['prompt'])} chars turn={event.get('turn_id', 'legacy')}"
    elif kind == "turn_end":
        details = f"status={data['status']} summary={canonical(data.get('summary', {}))}"
    elif kind == "subagent_metrics":
        details = f"child={data.get('child_id', 'legacy')} status={data['status']} requests={len(data['metrics'])}"
    elif kind == 'subagent_usage':
        details = f"charged model_calls={data['model_calls']} tool_calls={data['tool_calls']}"
    elif kind == "message":
        details = f"role={data['message']['role']}"
    elif kind == "model_response":
        details = f"finish={data.get('finish_reason')} tools={data.get('tool_count')}"
    elif kind == "model_attempt":
        details = f"incomplete finish={data.get('finish_reason')} partial tools were not executed"
    else:
        details = " ".join(f"{k}={v}" for k, v in data.items()
                           if k in {"child_id", "status", "reason", "budget", "call_id"})[:200]
    return head + (" " + details if details else "")


class ConsoleTrace:
    def __init__(self, stream=None, *, trace=True):
        self.stream = stream or sys.stderr
        self.trace, self.draft = trace, False

    def __call__(self, event):
        if event["type"] == "model_delta":
            data = event["data"]
            prefix = "" if self.draft else f"[draft step={data['step_id']}] "
            print(prefix + data["text"].translate(TERMINAL_CONTROLS), end="", file=self.stream, flush=True)
            self.draft = True
        else:
            if self.draft:
                print(file=self.stream, flush=True)
                self.draft = False
            if self.trace:
                print(format_event(event), file=self.stream, flush=True)


def replay(path):
    events, damaged = read_events(path)
    lines = [format_event(event) for event in events]
    if damaged is not None:
        lines.append(f"[TORN TAIL] line {damaged + 1} ignored for display; file was not modified")
    return "\n".join(lines)


def inspect_request(path, number):
    if number < 1:
        raise ValueError("step must be a positive 1-based request number")
    events, _ = read_events(path)
    messages, schemas, seen = [], [], 0
    for event in events:
        if event["type"] == "session_start":
            schemas = event["data"]["schemas"]
        if event["type"] == "model_request":
            seen += 1
            if seen == number:
                data = event["data"]
                wire = copy.deepcopy(messages)
                wire[0]["content"] = data.get("prefix_nonce", "") + wire[0]["content"]
                prefix_hash = hashlib.sha256(wire[0]["content"].encode()).hexdigest()
                tools_hash = hashlib.sha256(canonical(schemas).encode()).hexdigest()
                return {
                    "request_number": number, "step_id": data["step_id"],
                    "turn_id": event.get("turn_id"), "messages": wire, "tools": schemas,
                    "prefix_hash_matches": prefix_hash == data["prefix_sha256"],
                    "tools_hash_matches": tools_hash == data["tools_sha256"],
                    "max_output_tokens": data.get("max_output_tokens"),
                }
        messages = project_message(messages, event)
    raise ValueError(f"request {number} not present; log contains {seen} recorded requests")
