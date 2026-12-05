"""插件状态旁路保存：原 Sequence 及其中文批注保持原样。"""

from dataclasses import dataclass, field
from queue import Queue
from threading import Event
from typing import Any

from nanovllm.engine.sequence import Sequence


@dataclass(frozen=True, slots=True)
class RequestOutput:
    request_id: str
    token_ids: tuple[int, ...]
    delta_token_ids: tuple[int, ...]
    text: str
    finished: bool
    finish_reason: str | None = None


class RequestHandle:
    """submit() 立即返回；后台驱动运行时可阻塞等待结果或迭代增量。"""

    def __init__(self, request_id: str):
        self.request_id = request_id
        self.done = Event()
        self.updates: Queue[RequestOutput] = Queue()
        self.output: RequestOutput | None = None
        self.error: BaseException | None = None

    def result(self, timeout: float | None = None) -> RequestOutput:
        if not self.done.wait(timeout):
            raise TimeoutError(self.request_id)
        if self.error is not None:
            raise self.error
        assert self.output is not None
        return self.output

    def iter_updates(self):
        while True:
            update = self.updates.get()
            if self.error is not None:
                raise self.error
            yield update
            if update.finished:
                return


@dataclass(slots=True)
class RequestState:
    handle: RequestHandle
    seq: Sequence
    inflight: bool = False
    cancelled: bool = False


@dataclass(frozen=True, slots=True)
class WorkItem:
    request_id: str
    phase: str
    start: int
    input_ids: tuple[int, ...]
    block_table: tuple[int, ...]
    temperature: float
    proposal: tuple[int, ...] = ()
    sample: bool = True

    @property
    def end(self):
        return self.start + len(self.input_ids)


@dataclass(frozen=True, slots=True)
class BatchPlan:
    batch_id: int
    items: tuple[WorkItem, ...]

    @property
    def num_tokens(self):
        return sum(len(item.input_ids) for item in self.items)


@dataclass(slots=True)
class HostBatch:
    plan: BatchPlan
    tensors: dict[str, Any]
    rows: tuple[tuple[int, int], ...]


@dataclass(slots=True)
class PendingBatch:
    host: HostBatch
    event: Any
    tokens: Any
    counts: Any
    device_refs: list[Any] = field(default_factory=list)
    logits: Any = None

