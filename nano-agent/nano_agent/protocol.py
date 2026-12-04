"""Small explicit contracts at the model and tool boundaries."""
from dataclasses import dataclass


class ContextBudgetError(ValueError):
    """The immutable prefix/current task cannot fit without losing instructions."""


@dataclass
class ModelResponse:
    message: dict
    metrics: dict
    finish_reason: str | None

    def __iter__(self):
        # Existing callers can still write: message, metrics = model.complete(...).
        yield self.message
        yield self.metrics


@dataclass
class ToolResult:
    output: str
    status: str = "success"
    exit_code: int | None = None

    def __str__(self):
        return self.output


def normalize_response(value):
    """Accept small third-party/mock adapters using the original two-tuple API."""
    if isinstance(value, ModelResponse):
        return value
    message, metrics = value
    reason = metrics.get("finish_reason")
    if reason is None:
        reason = "tool_calls" if message.get("tool_calls") else "stop"
    return ModelResponse(message, metrics, reason)
