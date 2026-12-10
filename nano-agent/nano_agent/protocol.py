"""Small explicit contracts at the model and tool boundaries."""
from dataclasses import dataclass
import copy


class BudgetExceeded(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class IncompleteResponse(ValueError):
    """Audit an incomplete attempt; never run any of its tools."""


def bounded(text, limit):
    text = str(text)
    marker = "\n[TRUNCATED: hard input/output limit; request smaller chunks]"
    return text if len(text) <= limit else text[:max(0, limit - len(marker))] + marker


class ContextBudgetError(ValueError):
    """The immutable prefix/current task cannot fit without losing instructions."""


@dataclass
class ModelResponse:
    message: dict
    metrics: dict
    finish_reason: str | None

    def checked(self, limit):
        message = copy.deepcopy(self.message)
        content, calls = message.get('content') or '', message.get('tool_calls', [])
        if not isinstance(content, str) or not isinstance(calls, list):
            raise ValueError('model content must be text and tool_calls must be a list')
        terminal = (self.finish_reason == 'tool_calls' and calls) or (self.finish_reason == 'stop' and not calls)
        if not terminal or len(content) > limit or (not calls and not content.strip()):
            detail = bounded(content, limit) if len(content) > limit else (
                f'ERROR: incomplete model response (finish_reason={self.finish_reason!r}); no partial tools executed.')
            raise IncompleteResponse(detail)
        ids = set()
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
                raise ValueError('invalid tool-call envelope')
            call_id, function = call.get('id'), call['function']
            if not isinstance(call_id, str) or not call_id or call_id in ids:
                raise ValueError('missing or duplicate tool call ID')
            if not isinstance(function.get('name'), str) or not function['name']:
                raise ValueError('missing tool name')
            if not isinstance(function.get('arguments'), str):
                raise ValueError('tool arguments must be a JSON string')
            if len(function['arguments']) > limit:
                function['arguments'] = '[ERROR: arguments exceed hard limit]'
            ids.add(call_id)
        message['content'] = content
        return message, calls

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
