"""可选 LLM 入口，保持 generate(prompts, SamplingParams) 的使用习惯。

submit() 可从生产者线程调用；只有 step()/后台驱动访问调度器及模型。
流水线深度 > 1 时，CPU 为独立请求的下一微批调度和准备输入，同时
前一微批在 GPU 上运行。同一请求的下一轮仍等待其上轮结果。
"""

import atexit
from collections import Counter, deque
from copy import copy
from dataclasses import fields
from itertools import count
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread, current_thread
from time import perf_counter

import torch
from transformers import AutoTokenizer

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from .config import PluginConfig
from .runner import Runner
from .scheduler import Scheduler
from .state import RequestHandle, RequestOutput, RequestState


class LLM:
    def __init__(self, model, *, plugins=None, proposer=None, **kwargs):
        self.plugins = plugins or PluginConfig()
        if torch.distributed.is_initialized():
            raise RuntimeError("one nano-vllm engine per process; close the existing engine first")
        if kwargs.get("tensor_parallel_size", 1) != 1:
            raise ValueError("nanovllm_ext currently supports one GPU only")
        if not kwargs.get("enforce_eager", True):
            raise ValueError("nanovllm_ext currently requires enforce_eager=True; original LLM still supports CUDA Graph")
        allowed = {field.name for field in fields(Config)} - {"model"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise TypeError(f"unknown engine options: {sorted(unknown)}")
        kwargs.setdefault("enforce_eager", True)
        kwargs.setdefault("gpu_memory_utilization", 0.65)
        kwargs.setdefault("max_num_batched_tokens", 256)
        kwargs.setdefault("max_num_seqs", 32)
        kwargs.setdefault("max_model_len", 2048)
        if kwargs["max_num_batched_tokens"] < 1 or kwargs["max_num_seqs"] < 1:
            raise ValueError("batch token and sequence budgets must be positive")
        self.config = Config(str(model), **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model), use_fast=True, local_files_only=True)
        self.config.eos = self.tokenizer.eos_token_id
        previous_block_size = Sequence.block_size
        Sequence.block_size = self.config.kvcache_block_size
        try:
            self.runner = Runner(self.config)
        except Exception:
            Sequence.block_size = previous_block_size
            raise
        self.scheduler = Scheduler(self.config, self.plugins, proposer)
        self.pending = deque()
        self.handles = {}
        self._ids = count()
        self._commands = SimpleQueue()
        self._ingress_lock = Lock()
        self._driver_lock = Lock()
        self._wakeup = Event()
        self._stop = Event()
        self._worker = None
        self._closed = False
        self._fatal_error = None
        self.stats = Counter()
        self.batch_history = deque(maxlen=256)
        atexit.register(self.close)

    def submit(self, prompt, sampling_params=None, *, request_id=None):
        with self._ingress_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            if self._fatal_error:
                raise RuntimeError("background engine failed") from self._fatal_error
            request_id = str(next(self._ids)) if request_id is None else str(request_id)
            if request_id in self.handles:
                raise ValueError(f"duplicate request_id: {request_id}")
            handle = RequestHandle(request_id)
            self.handles[request_id] = handle
            prompt = prompt if isinstance(prompt, str) else tuple(prompt)
            self._commands.put(("submit", handle, prompt, copy(sampling_params or SamplingParams())))
            self._wakeup.set()
            return handle

    add_request = submit

    def cancel(self, request):
        request_id = request.request_id if isinstance(request, RequestHandle) else str(request)
        self._commands.put(("cancel", request_id))
        self._wakeup.set()

    def _publish(self, state, delta=(), reason=None):
        handle = state.handle
        tokens = tuple(state.seq.completion_token_ids)
        output = RequestOutput(handle.request_id, tokens, tuple(delta),
                               self.tokenizer.decode(tokens), reason is not None, reason)
        handle.output = output
        handle.updates.put(output)
        if output.finished:
            handle.done.set()
            with self._ingress_lock:
                self.handles.pop(handle.request_id, None)
        return output

    def _fail(self, handle, exc):
        handle.error = exc
        output = RequestOutput(handle.request_id, (), (), "", True, "error")
        handle.output = output
        handle.updates.put(output)
        handle.done.set()
        with self._ingress_lock:
            self.handles.pop(handle.request_id, None)

    def _drain_commands(self):
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return
            if command[0] == "submit":
                _, handle, prompt, params = command
                try:
                    tokens = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
                    if not tokens:
                        raise ValueError("empty prompt is not supported")
                    if any(type(token) is not int or not 0 <= token < self.config.hf_config.vocab_size for token in tokens):
                        raise ValueError("prompt contains an invalid token ID")
                    if params.max_tokens < 1:
                        raise ValueError("max_tokens must be positive")
                    if len(tokens) + params.max_tokens > self.config.max_model_len:
                        raise ValueError("prompt + max_tokens exceeds max_model_len")
                    self.scheduler.add(RequestState(handle, Sequence(tokens, params)))
                    self.stats["requests_submitted"] += 1
                except Exception as exc:
                    self._fail(handle, exc)
            else:
                request_id = command[1]
                state = self.scheduler.requests.get(request_id)
                if state and self.scheduler.cancel(request_id):
                    self._publish(state, reason="cancelled")

    def _retire(self, pending):
        rows = self.runner.collect(pending)
        outputs = []
        if any(item.proposal for item in pending.host.plan.items):
            self.stats["verification_batches"] += 1
        for item, tokens in zip(pending.host.plan.items, rows):
            state = self.scheduler.requests[item.request_id]
            delta, reason = self.scheduler.complete(item, tokens)
            if item.proposal:
                self.stats["proposed_tokens"] += len(item.proposal)
                self.stats["accepted_tokens"] += min(max(0, len(tokens) - 1), len(delta))
                if len(tokens) - 1 < len(item.proposal):
                    self.stats["rejected_proposals"] += 1
            if delta or reason:
                outputs.append(self._publish(state, delta, reason))
        self.stats["batches_completed"] += 1
        return outputs

    def step(self):
        if self._closed:
            if self._stop.is_set() and current_thread() is self._worker:
                return []
            raise RuntimeError("engine is closed")
        with self._driver_lock:
            torch.cuda.set_device(0)
            self._drain_commands()
            outputs = []
            while self.pending and self.pending[0].event.query():
                outputs.extend(self._retire(self.pending.popleft()))
            depth = self.plugins.max_inflight_batches if self.plugins.async_scheduling else 1
            while len(self.pending) < depth:
                self._drain_commands()
                gpu_pending = bool(self.pending and not self.pending[0].event.query())
                started = perf_counter()
                with torch.profiler.record_function("nanovllm_ext.cpu_schedule_prepare"):
                    plan = self.scheduler.schedule()
                    if plan is None:
                        break
                    host = self.runner.prepare(plan)
                prepared = perf_counter()
                pending = self.runner.submit(host)
                self.pending.append(pending)
                phases = [item.phase for item in plan.items]
                self.batch_history.append({"batch_id": plan.batch_id, "phases": phases,
                                           "request_ids": [item.request_id for item in plan.items],
                                           "tokens": plan.num_tokens,
                                           "cpu_prepare_start": started, "cpu_prepare_end": prepared,
                                           "previous_gpu_event_pending": gpu_pending})
                self.stats["batches_submitted"] += 1
                self.stats["max_inflight_batches"] = max(self.stats["max_inflight_batches"], len(self.pending))
                if gpu_pending:
                    self.stats["cpu_preparations_while_gpu_pending"] += 1
                if "prefill" in phases and any(phase != "prefill" for phase in phases):
                    self.stats["mixed_batches"] += 1
                if not self.plugins.async_scheduling:
                    break
            if self.pending:
                outputs.extend(self._retire(self.pending.popleft()))
            elif self.scheduler.requests and not self.scheduler.ready:
                raise RuntimeError("no runnable request; check KV admission capacity")
            return outputs

    def is_finished(self):
        with self._ingress_lock:
            return all(handle.done.is_set() for handle in self.handles.values())

    def generate(self, prompts, sampling_params=None, use_tqdm=True):
        params = sampling_params or SamplingParams()
        params = params if isinstance(params, list) else [params] * len(prompts)
        if len(params) != len(prompts):
            raise ValueError("one SamplingParams is required per prompt")
        handles = [self.submit(prompt, sp) for prompt, sp in zip(prompts, params)]
        if self._worker and self._worker.is_alive():
            results = [handle.result() for handle in handles]
        else:
            while not all(handle.done.is_set() for handle in handles):
                self.step()
            results = [handle.result() for handle in handles]
        return [{"text": output.text, "token_ids": list(output.token_ids)} for output in results]

    def start(self):
        """后台驱动；submit()/cancel() 通过队列跨线程传递，不并发修改调度器。"""
        if self._closed:
            raise RuntimeError("engine is closed")
        if self._worker is not None:
            return self
        self._worker = Thread(target=self._serve, name="nano-vllm-ext", daemon=True)
        self._worker.start()
        return self

    def _serve(self):
        try:
            while not self._stop.is_set():
                if self.is_finished():
                    self._wakeup.wait(0.1)
                    self._wakeup.clear()
                else:
                    self.step()
        except Exception as exc:
            self._fatal_error = exc
            for handle in list(self.handles.values()):
                if not handle.done.is_set():
                    self._fail(handle, exc)

    def close(self):
        if self._closed:
            return
        with self._ingress_lock:
            self._closed = True
        self._stop.set()
        self._wakeup.set()
        if self._worker and self._worker is not current_thread():
            self._worker.join()
        with self._driver_lock:
            self._drain_commands()
            for request_id in list(self.scheduler.requests):
                state = self.scheduler.requests[request_id]
                if self.scheduler.cancel(request_id) and not state.handle.done.is_set():
                    self._publish(state, reason="cancelled")
            while self.pending:
                self._retire(self.pending.popleft())
            # 提交中途异常时，可能存在没有成功返回 PendingBatch 的请求。
            # 等所有已提交 GPU 操作完成后，才能回收这些孤立的在途预留。
            self.runner.stream.synchronize()
            for request_id in list(self.scheduler.requests):
                state = self.scheduler.requests[request_id]
                state.inflight = False
                self.scheduler.cancel(request_id)
                if not state.handle.done.is_set():
                    self._publish(state, reason="cancelled")
            self.runner.close()
            del self.runner
            torch.cuda.empty_cache()
        atexit.unregister(self.close)

    exit = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

