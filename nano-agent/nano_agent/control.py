"""Configuration and interchangeable task-budget policies; no model dependencies."""
from dataclasses import dataclass
import math
import time
from .compaction import CONTEXT_POLICIES
from .handoff import HANDOFF_POLICIES
from .protocol import BudgetExceeded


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
    context_policy: str | None = None
    budget_policy: str | None = None
    handoff_policy: str | None = None
    stream_events: bool = False

    def __post_init__(self):
        if self.budget_policy is not None and self.budget_policy not in BUDGETS:
            raise ValueError("unknown budget policy")
        if self.context_policy is not None and self.context_policy not in CONTEXT_POLICIES:
            raise ValueError("unknown context policy")
        if self.handoff_policy is not None and self.handoff_policy not in HANDOFF_POLICIES:
            raise ValueError("unknown handoff policy")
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



class LocalBudget:
    """Original v1: each Agent has its own counters and invocation clock."""
    name = "local-v1"

    def __init__(self, config, session):
        self.config, self.session = config, session
        self.cancelled = False
        self.started = 0.0

    def start(self):
        self.started = time.perf_counter()
        self.cancelled = False

    def checkpoint(self):
        if self.cancelled:
            raise BudgetExceeded("cancelled", "Cancelled; inspect partial tool effects before retrying")
        if self.config.max_seconds is not None and time.perf_counter() - self.started >= self.config.max_seconds:
            raise BudgetExceeded("time_limit", "cooperative time budget exhausted")
        if self.session.task.stop_blocks > self.config.max_stop_retries:
            raise BudgetExceeded("stop_limit", "Stop Hook retry limit reached")

    @property
    def used(self):
        task = self.session.task
        return {"model_calls": task.model_calls, "tool_calls": task.tool_calls} if task else {
            "model_calls": 0, "tool_calls": 0}

    def before_model(self):
        self.checkpoint()
        if self.used['model_calls'] >= self.config.max_turns:
            raise BudgetExceeded("turn_limit", "maximum model rounds reached")

    def before_tools(self, count):
        self.checkpoint()
        if self.used['tool_calls'] + count > self.config.max_tool_calls:
            self.session.emit('budget_exhausted', budget='tool_calls')
            raise BudgetExceeded("tool_limit", "tool call budget exhausted; batch was not executed")

    def model_started(self):
        self.checkpoint()

    def tool_started(self):
        self.before_tools(1)

    def cancel(self):
        self.cancelled = True

    def release(self):
        pass

    def child(self, config, session):
        return type(self)(config, session)


class SharedBudget(LocalBudget):
    """V2: durable child usage, one root clock/cancel signal, reserved batch slots."""
    name = "shared-v2"

    def __init__(self, config, session, root=None):
        super().__init__(config, session)
        self.root = root or self
        self.held = self.reserved = 0

    def start(self):
        super().start()
        self.held = 0
        if self.root is self:
            self.reserved = 0

    def checkpoint(self):
        super().checkpoint()
        if self.root is not self:
            self.root.checkpoint()

    @property
    def used(self):
        task = self.root.session.task
        return {'model_calls': task.model_calls + task.child_model_calls,
                'tool_calls': task.tool_calls + task.child_tool_calls} if task else super().used

    def before_model(self):
        self.checkpoint()
        if (self.session.task.model_calls >= self.config.max_turns or
                self.used['model_calls'] >= self.root.config.max_turns):
            raise BudgetExceeded('turn_limit', 'shared model call budget exhausted')

    def before_tools(self, count):
        self.checkpoint()
        if (self.session.task.tool_calls + count > self.config.max_tool_calls or
                self.used['tool_calls'] + self.root.reserved + count > self.root.config.max_tool_calls):
            self.session.emit('budget_exhausted', budget='tool_calls')
            raise BudgetExceeded('tool_limit', 'shared tool budget exhausted; batch was not executed')
        self.held += count
        self.root.reserved += count

    def model_started(self):
        self.checkpoint()
        if self.root is not self:
            self.root.session.emit('subagent_usage', model_calls=1, tool_calls=0)
        self.checkpoint()

    def tool_started(self):
        self.checkpoint()
        self.held -= 1
        self.root.reserved -= 1
        if self.root is not self:
            self.root.session.emit('subagent_usage', model_calls=0, tool_calls=1)

    def cancel(self):
        self.root.cancelled = True

    def release(self):
        self.root.reserved -= self.held
        self.held = 0

    def child(self, config, session):
        return type(self)(config, session, self.root)


BUDGETS = {policy.name: policy for policy in (LocalBudget, SharedBudget)}
