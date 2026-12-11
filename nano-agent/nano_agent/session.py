"""Durable facts first; model messages and task state are replayable projections."""
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_events(path):
    """Read without modifying a log. A torn tail remains visible to the caller."""
    lines = Path(path).read_bytes().splitlines()
    parsed = []
    for line in lines:
        try:
            parsed.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed.append(None)
    repaired = {
        e["data"]["damaged_line"] for e in parsed
        if e and e.get("type") == "recovery" and "damaged_line" in e.get("data", {})
    }
    events, damaged = [], None
    for index, event in enumerate(parsed):
        if event is None:
            if index not in repaired and index != len(lines) - 1:
                raise ValueError(f"corrupt session at line {index + 1}")
            if index not in repaired:
                damaged = index
            continue
        if not isinstance(event, dict) or event.get("v") != 1 or event.get("seq") != len(events) + 1:
            raise ValueError("unsupported or out-of-order session event")
        if not isinstance(event.get("data"), dict) or not isinstance(event.get("type"), str):
            raise ValueError("invalid session event envelope")
        events.append(event)
    return events, damaged


def project_message(messages, event):
    """Pure event-to-history rule, shared by live execution and offline replay."""
    kind, data = event["type"], event["data"]
    if kind == "session_start":
        return [{"role": "system", "content": data["prefix"]}]
    if kind == "message":
        return [*messages, copy.deepcopy(data["message"])]
    if kind == "compact":
        return [messages[0], *copy.deepcopy(data["messages"])]
    if kind == "turn_start" and data.get("projects_user"):
        return [*messages, {"role": "user", "content": data["prompt"]}]
    if kind == "tool_result" and data.get("projects_message"):
        return [*messages, {"role": "tool", "tool_call_id": data["id"], "content": data["result"]}]
    if kind == "hook_block" and data.get("projects_message"):
        return [*messages, {"role": "user", "content": "Stop Hook BLOCK: " + data["reason"]}]
    return messages


@dataclass
class TaskState:
    id: str
    prompt: str
    status: str = "running"
    model_calls: int = 0
    tool_calls: int = 0
    stop_blocks: int = 0
    last_validation: str = ""
    child_model_calls: int = 0
    child_tool_calls: int = 0


class Session:
    def __init__(self, path, prefix, schemas, root, observer=None, resources=None, components=None):
        self.path = Path(path) if path else None
        self.root = Path(root).resolve()
        self.events, self.messages = [], []
        self.task = None
        self.observer, self.observer_errors = observer, []
        damaged = None
        if self.path and self.path.exists():
            events, damaged = read_events(self.path)
            for event in events:
                self.events.append(event)
                self._project(event)
        # Separate a torn fragment, preserving all its original bytes.
        if self.path and self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as stream:
                stream.seek(-1, 2)
                needs_separator = stream.read(1) != b"\n"
            if needs_separator:
                with self.path.open("ab") as stream:
                    stream.write(b"\n")
        if not self.events:
            initial = prefix() if callable(prefix) else {"prefix": prefix, "resources": resources or []}
            self.emit("session_start", **initial, schemas=schemas, root=str(self.root), components=components or {})
        self.meta = copy.deepcopy(self.events[0]["data"])
        for event in self.events:
            if event["type"] == "workspace_relocated":
                data = event["data"]
                if data["from_root"] != self.meta["root"]:
                    raise ValueError("invalid workspace relocation chain")
                self.meta["root"] = data["root"]
                self.meta["path_aliases"] = data["path_aliases"]
        if self.meta["root"] != str(self.root) or self.meta["schemas"] != schemas:
            raise ValueError("resume workspace/tool schema mismatch; start a new session")
        if damaged is not None:
            self.emit("recovery", damaged_line=damaged)

    def _project(self, event):
        self.messages = project_message(self.messages, event)
        kind, data = event["type"], event["data"]
        if kind == "turn_start":
            self.task = TaskState(data.get("turn_id", f"legacy-{event['seq']}"), data["prompt"])
        if self.task is None:
            return
        if kind == "model_request" or (kind == "model_metrics" and "step_id" not in data):
            self.task.model_calls += 1
        elif kind == "tool_call":
            self.task.tool_calls += 1
        elif kind == "subagent_usage":
            self.task.child_model_calls += data.get('model_calls', 0)
            self.task.child_tool_calls += data.get('tool_calls', 0)
        elif kind == "hook_block":
            self.task.stop_blocks += 1
            self.task.last_validation = data["reason"]
        elif kind == "turn_end":
            self.task.status = data["status"]

    @property
    def active_events(self):
        start = next((i for i in range(len(self.events) - 1, -1, -1)
                      if self.events[i]["type"] == "turn_start"), 0)
        return self.events[start:]

    def emit(self, kind, **data):
        event = {
            "v": 1, "seq": len(self.events) + 1, "type": kind, "data": data,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        if self.task is not None:
            event["turn_id"] = self.task.id
        if kind == "turn_start" and "turn_id" in data:
            event["turn_id"] = data["turn_id"]
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        self.events.append(event)
        self._project(event)
        self.notify(event)
        return event

    def notify(self, event):
        """Deliver an observer event without changing history or task state."""
        if self.observer:
            try:
                self.observer(copy.deepcopy(event))
            except Exception as exc:
                # A broken console/observer cannot change durable task behavior.
                if len(self.observer_errors) < 32:
                    detail = 'temporary observer callback failed' if event.get('temporary') else str(exc)
                    self.observer_errors.append(f"{type(exc).__name__}: {detail}"[:500])

    def add(self, message):
        self.emit("message", message=message)

    def start_turn(self, prompt, **metadata):
        self.emit("turn_start", prompt=prompt, turn_id=uuid4().hex, projects_user=True, **metadata)

    def recover_pending(self, include_finished=False):
        if self.task is not None and self.task.status != "running" and not include_finished:
            return
        # Old writers used two records for task input. Repair the gap append-only.
        active = self.active_events
        turn = next((e for e in active if e["type"] == "turn_start"), None)
        block = next((e for e in reversed(active) if e["type"] == "hook_block"), None)
        for event, flag in ((turn, "projects_user"), (block, "projects_message")):
            if event is None or event["data"].get(flag):
                continue
            message = project_message([], {**event, "data": {**event["data"], flag: True}})[0]
            delivered = any(e["seq"] > event["seq"] and (
                (event is block and e["type"] == "compact") or
                (e["type"] == "message" and e["data"]["message"] == message)
            ) for e in active)
            if not delivered:
                self.add(message)
                self.emit("recovery", reason=f"reconstructed legacy {event['type']}")
        pending = {}
        for message in self.messages:
            for call in message.get("tool_calls", []):
                pending[call["id"]] = call
            if message["role"] == "tool":
                pending.pop(message["tool_call_id"], None)
        for call_id in pending:
            call_seq = max((e["seq"] for e in self.events if e["type"] == "message"
                            and any(c["id"] == call_id for c in e["data"]["message"].get("tool_calls", []))), default=0)
            saved = next((e["data"] for e in reversed(self.events)
                          if e["type"] == "tool_result" and e["data"]["id"] == call_id
                          and e["seq"] > call_seq), None)
            output = saved["result"] if saved else (
                "ERROR: interrupted tool; side effect unknown. Inspect files before retrying."
            )
            self.add({"role": "tool", "tool_call_id": call_id, "content": output})
            self.emit("recovery", call_id=call_id, result_recovered=saved is not None)
