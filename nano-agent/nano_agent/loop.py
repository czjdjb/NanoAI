"""Explicit model -> guarded tools -> observations -> validation loop."""
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4
from .compaction import compact, token_bound
from .extras import Extras
from .hooks import Hooks
from .kernel import Kernel
from .models import MockModel, OpenAIModel  # Backward-compatible imports.
from .protocol import ContextBudgetError, ToolResult, normalize_response
from .session import Session, canonical
from .skills import Skills
from .spill import Spill, bounded
from .tools import Tools


@dataclass
class Config:
    stop: bool = True
    subagents: bool = True
    spill: bool = True
    compact: bool = True
    skills: bool = True
    dynamic_prefix: bool = False
    readonly: bool = False
    context_limit: int = 24000
    input_limit: int = 64000
    max_turns: int = 24
    max_stop_retries: int = 2
    max_tool_calls: int = 64
    max_seconds: float | None = None

    def __post_init__(self):
        for name in ("context_limit", "input_limit", "max_turns", "max_tool_calls"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.context_limit < 2048:
            raise ValueError("context_limit must be at least 2048")
        if not isinstance(self.max_stop_retries, int) or isinstance(self.max_stop_retries, bool) or self.max_stop_retries < 0:
            raise ValueError("max_stop_retries must be a nonnegative integer")
        if self.max_seconds is not None and (
            not isinstance(self.max_seconds, (int, float)) or isinstance(self.max_seconds, bool)
            or not math.isfinite(self.max_seconds) or self.max_seconds <= 0
        ):
            raise ValueError("max_seconds must be finite and positive")


class Agent:
    def __init__(self, root, model, config=None, session_path=None, hooks_config=None,
                 mcp=None, hooks_path=None, observer=None, extra_rules=()):
        self.root, self.model = Path(root).resolve(), model
        self.config = config or Config()
        self.metrics = []
        self.kernel = Kernel()
        self.hooks = Hooks(self.root, hooks_config, hooks_path)
        self.tools = Tools(self.root, self.config.readonly, self.hooks.protected)
        self.tools.register(self.kernel)
        self.skills = Skills(self.root, enabled=self.config.skills)
        if self.config.skills and not self.config.readonly:
            self.kernel.register("load_skill", "Load one skill by indexed name",
                                 {"name": {"type": "string"}}, self.skills.load, required=["name"])
        if self.config.subagents and not self.config.readonly:
            from .subagent import Subagent
            self.kernel.register("spawn_subagent", "Read-only isolated investigation; returns short summary",
                                 {"task": {"type": "string"}}, Subagent(self), required=["task"])
        if mcp:
            mcp.register(self.kernel)
        self.schemas = self.kernel.schemas()
        self.schema_bytes = token_bound(self.schemas)
        self.prefix = self.skills.prefix(self.schemas)
        self.extras = Extras(self.root)
        if session_path and Path(session_path).exists() and extra_rules:
            raise ValueError("rules are frozen on resume; omit extra_rules or start a new session")
        rule_text, resources = self.extras.rules(extra_rules)
        if rule_text:
            self.prefix += "\n\nADDITIONAL RULES (supplement AGENTS.md; never override tool guards)\n" + rule_text
        path = None if session_path is False else (
            session_path or self.root / ".nano_agent/sessions" / uuid4().hex / "session.jsonl"
        )
        self.session = Session(path, self.prefix, self.schemas, self.root, observer=observer, resources=resources)
        aliases = self.session.meta.get("path_aliases", {})
        self.tools.path_aliases = dict(aliases)
        self.hooks.path_aliases = dict(aliases)
        self.prefix = self.session.messages[0]["content"]
        self.spill = Spill(self.root, self.session)
        self.session.recover_pending()
        self._started = time.perf_counter()

    def _execute(self, call, step_id):
        started = time.perf_counter()
        name, raw = call["function"]["name"], call["function"]["arguments"]
        self.session.emit("tool_call", id=call["id"], tool=name, step_id=step_id,
                          arguments=bounded(raw, self.config.input_limit))
        try:
            if len(raw) > self.config.input_limit:
                raise ValueError("tool arguments exceed hard limit; split the operation")
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            decision = self.hooks.pre(name, args)
            self.session.emit("hook_pre", tool=name, decision=decision["decision"],
                              reason=decision.get("reason", ""), step_id=step_id)
            if decision["decision"] != "allow":
                self.session.emit("hook_deny", tool=name, reason=decision["reason"], step_id=step_id)
                outcome = ToolResult("ERROR PreToolUse: " + decision["reason"], "denied")
            else:
                value = self.kernel.execute(name, args)
                outcome = value if isinstance(value, ToolResult) else ToolResult(str(value))
                output, post = self.hooks.post_result(name, args, outcome.output)
                outcome.output = output
                if post["decision"] != "allow":
                    outcome.status = "error"
                self.session.emit("hook_post", tool=name, chars=len(output),
                                  decision=post["decision"], step_id=step_id)
        except Exception as exc:
            outcome = ToolResult(f"ERROR {type(exc).__name__}: {exc}", "error")
        output = self.spill.process(outcome.output) if self.config.spill else bounded(
            outcome.output, self.config.input_limit
        )
        # One durable result is also the model-facing message. No second-write gap.
        self.session.emit("tool_result", id=call["id"], tool=name, result=output,
                          status=outcome.status, exit_code=outcome.exit_code,
                          duration_ms=(time.perf_counter() - started) * 1000,
                          step_id=step_id, projects_message=True)

    def _finish(self, status, answer):
        elapsed = (time.perf_counter() - self._started) * 1000
        task = self.session.task
        summary = {
            "model_calls": task.model_calls if task else 0,
            "tool_calls": task.tool_calls if task else 0,
            "stop_blocks": task.stop_blocks if task else 0,
            "invocation_ms": elapsed,
        }
        result = {"status": status, "answer": answer,
                  "session": str(self.session.path) if self.session.path else None,
                  "metrics": self.metrics, "summary": summary,
                  "observer_errors": list(self.session.observer_errors)}
        self.session.emit("turn_end", **result)
        return result

    def _time_exhausted(self):
        return self.config.max_seconds is not None and (
            time.perf_counter() - self._started >= self.config.max_seconds
        )

    def _restore_metrics(self):
        self.metrics = []
        for event in self.session.active_events:
            if event["type"] == "model_metrics":
                self.metrics.append(copy.deepcopy(event["data"]))
            elif event["type"] == "subagent_metrics":
                self.metrics.extend(copy.deepcopy(event["data"]["metrics"]))

    @staticmethod
    def _validate_calls(calls):
        if not isinstance(calls, list):
            raise ValueError("model tool_calls must be a list")
        ids = set()
        for call in calls:
            call_id = call.get("id")
            function = call.get("function", {})
            if not isinstance(call_id, str) or not call_id or call_id in ids:
                raise ValueError("missing or duplicate tool call ID")
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise ValueError("missing tool name")
            if not isinstance(function.get("arguments"), str):
                raise ValueError("tool arguments must be a JSON string")
            ids.add(call_id)

    def run(self, prompt=None, template=None):
        resources = []
        if template is not None:
            if prompt is None:
                raise ValueError("template requires an explicit task")
            prompt, resource = self.extras.render(template, prompt)
            if len(prompt) > self.config.input_limit:
                raise ValueError("expanded template exceeds input limit; split the task")
            resources = [resource]
        self._started = time.perf_counter()
        if prompt is not None:
            self.session.recover_pending(include_finished=True)
            self.session.start_turn(bounded(prompt, self.config.input_limit), resources=resources)
            self.metrics = []
        elif self.session.events[-1]["type"] == "turn_end" or (
            self.session.task is not None and self.session.task.status != "running"
        ):
            finished = next(e for e in reversed(self.session.active_events) if e["type"] == "turn_end")
            result = copy.deepcopy(finished["data"])
            result["session"] = str(self.session.path) if self.session.path else None
            return result
        else:
            self._restore_metrics()
        if self.session.task is None:
            return self._finish("error", "ERROR: no task to resume; provide a prompt")
        if self.session.task.stop_blocks > self.config.max_stop_retries:
            return self._finish("stop_limit", "ERROR: Stop Hook retry limit reached before resume")
        while self.session.task.model_calls < self.config.max_turns:
            try:
                if self._time_exhausted():
                    return self._finish("time_limit", "ERROR: cooperative time budget exhausted")
                reserve = getattr(self.model, "max_output_tokens", 2048) + 512
                budget = self.config.context_limit - self.schema_bytes - reserve
                if self.config.compact:
                    compact(self.session, budget)
                wire = copy.deepcopy(self.session.messages)
                nonce = f"nonce:{uuid4().hex}\n" if self.config.dynamic_prefix else ""
                wire[0]["content"] = nonce + wire[0]["content"]
                if token_bound(wire) + self.schema_bytes + reserve > self.config.context_limit:
                    raise ContextBudgetError("context hard limit; enable compaction, increase budget or split task")
                step_id = self.session.task.model_calls + 1
                self.session.emit(
                    "model_request", step_id=step_id, message_count=len(wire),
                    context_bytes=token_bound(wire), prefix_nonce=nonce,
                    tools_bytes=self.schema_bytes, input_bytes=token_bound(wire) + self.schema_bytes,
                    max_output_tokens=getattr(self.model, "max_output_tokens", None),
                    prefix_sha256=hashlib.sha256(wire[0]["content"].encode()).hexdigest(),
                    tools_sha256=hashlib.sha256(canonical(self.schemas).encode()).hexdigest(),
                )
                response = normalize_response(self.model.complete(wire, self.schemas))
                metrics = {**response.metrics, "step_id": step_id}
                self.metrics.append(metrics)
                self.session.emit("model_metrics", **metrics)
                message = copy.deepcopy(response.message)
                content = message.get("content") or ""
                calls = message.get("tool_calls", [])
                self.session.emit("model_response", step_id=step_id,
                                  finish_reason=response.finish_reason,
                                  content_chars=len(content), tool_count=len(calls))
                reason = response.finish_reason
                valid_terminal = (reason == "tool_calls" and bool(calls)) or (reason == "stop" and not calls)
                if not valid_terminal or len(content) > self.config.input_limit or (not calls and not content.strip()):
                    self.session.emit("model_attempt", step_id=step_id, finish_reason=reason,
                                      preview=bounded(content, 1000), tool_count=len(calls))
                    detail = bounded(content, self.config.input_limit) if len(content) > self.config.input_limit else (
                        f"ERROR: incomplete model response (finish_reason={reason!r}); "
                        "no partial tools executed. Increase --max-output-tokens if length-limited."
                    )
                    return self._finish("incomplete", detail)
                self._validate_calls(calls)
                if self._time_exhausted():
                    return self._finish("time_limit", "ERROR: cooperative time budget exhausted after model call")
                if len(calls) > self.config.max_tool_calls - self.session.task.tool_calls:
                    self.session.emit("budget_exhausted", budget="tool_calls", step_id=step_id)
                    return self._finish("tool_limit", "ERROR: tool call budget exhausted; batch was not executed")
                message["content"] = content
                for call in calls:
                    if len(call["function"]["arguments"]) > self.config.input_limit:
                        call["function"]["arguments"] = "[ERROR: arguments exceed hard limit]"
                self.session.add(message)
                if calls:
                    for call in calls:
                        if self._time_exhausted():
                            # Pair remaining calls, without starting more side effects.
                            self.session.recover_pending()
                            return self._finish("time_limit", "ERROR: time budget exhausted between tools")
                        self._execute(call, step_id)
                    continue
                decision = self.hooks.stop(content) if self.config.stop else {"decision": "allow", "reason": "disabled"}
                self.session.emit("hook_stop", decision=decision["decision"],
                                  reason=decision.get("reason", ""), step_id=step_id)
                if decision["decision"] == "allow":
                    return self._finish("success", content)
                self.session.emit("hook_block", reason=decision.get("reason", "Stop denied"),
                                  attempt=self.session.task.stop_blocks + 1,
                                  projects_message=True, step_id=step_id)
                if self.session.task.stop_blocks > self.config.max_stop_retries:
                    return self._finish("stop_limit", "ERROR: Stop Hook retry limit reached")
            except ContextBudgetError as exc:
                return self._finish("context_limit", "ERROR: " + str(exc))
            except KeyboardInterrupt:
                self.session.recover_pending()
                return self._finish("cancelled", "Cancelled by keyboard interrupt; inspect partial tool effects before retrying")
            except Exception as exc:
                return self._finish("error", f"ERROR {type(exc).__name__}: {exc}")
        return self._finish("turn_limit", "ERROR: maximum model rounds reached")
