"""Children receive a new memory-only session and only three read-only tools."""
from uuid import uuid4


class Subagent:
    def __init__(self, parent):
        self.parent = parent

    def __call__(self, task):
        from .loop import Agent, Config
        child_id = uuid4().hex
        self.parent.session.emit("subagent_start", child_id=child_id, task_chars=len(task))
        child = Agent(self.parent.root, self.parent.model.fork(), config=Config(
            readonly=True, subagents=False, skills=False, stop=False, spill=False,
            context_limit=self.parent.config.context_limit,
            context_policy=self.parent.context.name,
            budget_policy=self.parent.budget.name,
            max_tool_calls=min(24, self.parent.config.max_tool_calls),
            max_turns=8, input_limit=16000), session_path=False, hooks_config={}, budget_parent=self.parent.budget)
        try:
            result = child.run(self.parent.handoff.prompt(task, child.config.input_limit))
            metrics = [{**m, "scope": "subagent"} for m in child.metrics]
            self.parent.metrics.extend(metrics)
            self.parent.session.emit("subagent_metrics", child_id=child_id,
                                     metrics=metrics, status=result["status"])
            return self.parent.handoff.render(result, child)
        finally:
            child.kernel.close()
            child.session.messages.clear()
            child.session.events.clear()
