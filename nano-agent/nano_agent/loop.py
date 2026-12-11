"""Explicit model -> guarded tools -> observations -> validation loop."""
import copy
from pathlib import Path
import time
from uuid import uuid4
from .compaction import CONTEXT_POLICIES
from .control import BUDGETS, Config
from .extras import Extras
from .handoff import HANDOFF_POLICIES
from .hooks import Hooks
from .kernel import Kernel
from .models import MockModel, OpenAIModel  # Backward-compatible imports.
from .protocol import BudgetExceeded, ContextBudgetError, IncompleteResponse, normalize_response
from .session import Session
from .skills import Skills
from .spill import Spill, bounded
from .tools import Tools, ToolExecutor


class Agent:
    def __init__(self, root, model, config=None, session_path=None, hooks_config=None,
                 mcp=None, hooks_path=None, observer=None, extra_rules=(), budget_parent=None):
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
        self.extras = Extras(self.root)
        if session_path and Path(session_path).exists() and extra_rules:
            raise ValueError("rules are frozen on resume; omit extra_rules or start a new session")
        def initial():
            prefix = self.skills.prefix(self.schemas)
            text, resources = self.extras.rules(extra_rules)
            if text:
                prefix += "\n\nADDITIONAL RULES (supplement AGENTS.md; never override tool guards)\n" + text
            return {'prefix': prefix, 'resources': resources}
        path = None if session_path is False else (
            session_path or self.root / ".nano_agent/sessions" / uuid4().hex / "session.jsonl")
        requested = {'context': self.config.context_policy or ('compact-v1' if self.config.compact else 'full'),
                     'budget': self.config.budget_policy or 'local-v1',
                     'handoff': self.config.handoff_policy or 'summary'}
        self.session = Session(path, initial, self.schemas, self.root, observer=observer, components=requested)
        saved = {'context': 'compact-v1' if self.config.compact else 'full', 'budget': 'local-v1', 'handoff': 'summary',
                 **self.session.meta.get('components', {})}
        explicit = {'context': self.config.context_policy is not None or not self.config.compact,
                    'budget': self.config.budget_policy is not None, 'handoff': self.config.handoff_policy is not None}
        for name in requested:
            if explicit[name] and saved.get(name, requested[name]) != requested[name]:
                raise ValueError(f'{name} policy is frozen on resume; start a new session to switch')
        policy = saved.get('context', requested['context'])
        self.context = CONTEXT_POLICIES[policy](self.schemas, self.config.context_limit, self.config.dynamic_prefix)
        self.schema_bytes = self.context.schema_bytes
        policy = saved.get('budget', requested['budget'])
        if budget_parent is not None and budget_parent.name != policy:
            raise ValueError('child budget must inherit its parent policy')
        self.budget = budget_parent.child(self.config, self.session) if budget_parent else BUDGETS[policy](self.config, self.session)
        self.handoff = HANDOFF_POLICIES[saved['handoff']]()
        aliases = self.session.meta.get("path_aliases", {})
        self.tools.path_aliases = dict(aliases)
        self.hooks.path_aliases = dict(aliases)
        self.prefix = self.session.messages[0]["content"]
        self.spill = Spill(self.root, self.session)
        self.executor = ToolExecutor(self.kernel, self.hooks,
            self.spill if self.config.spill else None, self.session, self.config.input_limit, self.budget.checkpoint)
        self.session.recover_pending()
        self._started = time.perf_counter()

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
                  "observer_errors": list(self.session.observer_errors), "budget_used": self.budget.used}
        self.session.emit("turn_end", **result)
        return result

    def _restore_metrics(self):
        self.metrics = []
        for event in self.session.active_events:
            if event["type"] == "model_metrics":
                self.metrics.append(copy.deepcopy(event["data"]))
            elif event["type"] == "subagent_metrics":
                self.metrics.extend(copy.deepcopy(event["data"]["metrics"]))

    def _query(self):
        step = self.session.task.model_calls + 1
        wire = self.context.request(self.session, self.model)
        self.budget.model_started()
        stream = getattr(self.model, 'complete_stream', None) if self.config.stream_events and self.session.observer else None
        if callable(stream):
            value = stream(wire, self.schemas, lambda text: self.session.notify({
                'type': 'model_delta', 'temporary': True, 'turn_id': self.session.task.id,
                'data': {'step_id': step, 'text': text}}))
        else:
            value = self.model.complete(wire, self.schemas)
        response = normalize_response(value)
        metrics = {**response.metrics, 'step_id': step}
        self.metrics.append(metrics)
        self.session.emit('model_metrics', **metrics)
        content = response.message.get('content') or ''
        calls = response.message.get('tool_calls') or []
        self.session.emit('model_response', step_id=step, finish_reason=response.finish_reason,
                          content_chars=len(content), tool_count=len(calls))
        try:
            message, calls = response.checked(self.config.input_limit)
        except IncompleteResponse:
            self.session.emit('model_attempt', step_id=step, finish_reason=response.finish_reason,
                              preview=bounded(content, 1000), tool_count=len(calls))
            raise
        return message, calls, step

    def run(self, prompt=None, template=None):
        resources = []
        if template is not None:
            if prompt is None:
                raise ValueError('template requires an explicit task')
            prompt, resource = self.extras.render(template, prompt)
            resources = [resource]
        if prompt is not None and len(prompt) > self.config.input_limit:
            raise ValueError('task exceeds input limit; split it instead of truncating requirements')
        self._started = time.perf_counter()
        if prompt is not None:
            self.session.recover_pending(include_finished=True)
            self.session.start_turn(prompt, resources=resources)
            self.metrics = []
        elif self.session.events[-1]['type'] == 'turn_end' or (
                self.session.task is not None and self.session.task.status != 'running'):
            finished = next(e for e in reversed(self.session.active_events) if e['type'] == 'turn_end')
            result = copy.deepcopy(finished['data'])
            result['session'] = str(self.session.path) if self.session.path else None
            return result
        else:
            self._restore_metrics()
        if self.session.task is None:
            return self._finish('error', 'ERROR: no task to resume; provide a prompt')
        self.budget.start()
        try:
            while True:
                self.budget.before_model()
                message, calls, step = self._query()
                self.budget.before_tools(len(calls))
                self.session.add(message)
                if calls:
                    for call in calls:
                        self.budget.tool_started()
                        self.executor(call, step)
                    continue
                decision = self.hooks.stop(message['content']) if self.config.stop else {'decision': 'allow', 'reason': 'disabled'}
                self.session.emit('hook_stop', decision=decision['decision'], reason=decision.get('reason', ''), step_id=step)
                self.budget.checkpoint()
                if decision['decision'] == 'allow':
                    return self._finish('success', message['content'])
                self.session.emit('hook_block', reason=decision.get('reason', 'Stop denied'),
                                  attempt=self.session.task.stop_blocks + 1, projects_message=True, step_id=step)
        except BudgetExceeded as exc:
            self.session.recover_pending()
            return self._finish(exc.status, 'ERROR: ' + str(exc))
        except ContextBudgetError as exc:
            return self._finish('context_limit', 'ERROR: ' + str(exc))
        except IncompleteResponse as exc:
            return self._finish('incomplete', str(exc))
        except KeyboardInterrupt:
            self.budget.cancel()
            self.session.recover_pending()
            return self._finish('cancelled', 'Cancelled; inspect partial tool effects before retrying')
        except Exception as exc:
            return self._finish('error', f'ERROR {type(exc).__name__}: {exc}')
        finally:
            self.budget.release()
