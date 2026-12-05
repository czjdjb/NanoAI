"""统一调度 Prefill、Decode、投机验证；每条请求至多一个在途批次。"""

from collections import deque
from itertools import count

from nanovllm.engine.sequence import SequenceStatus

from .cache import ReservedBlockManager
from .speculative import prompt_lookup
from .state import BatchPlan, RequestState, WorkItem


class Scheduler:
    def __init__(self, config, options, proposer=None):
        self.config = config
        self.options = options
        self.cache = ReservedBlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.requests: dict[str, RequestState] = {}
        self.waiting = deque()
        self.ready = deque()
        self._batch_ids = count()
        self.proposer = proposer or (lambda history, limit: prompt_lookup(history, limit, options.max_ngram))

    def add(self, state):
        if self.cache.required_blocks(state.seq) > len(self.cache.blocks):
            raise ValueError("request KV reservation exceeds the entire cache; reduce max_tokens/model length")
        self.requests[state.handle.request_id] = state
        self.waiting.append(state.handle.request_id)

    def _admit(self):
        active = sum(bool(state.seq.block_table) for state in self.requests.values())
        while self.waiting and active < self.config.max_num_seqs:
            request_id = self.waiting[0]
            state = self.requests[request_id]
            if not self.cache.admit(state.seq):
                break
            self.waiting.popleft()
            self.ready.append(request_id)
            active += 1

    def _is_prefill(self, request_id):
        seq = self.requests[request_id].seq
        return seq.num_cached_tokens < seq.num_prompt_tokens

    def schedule(self):
        self._admit()
        if not self.ready:
            return None
        candidates = list(self.ready)
        options = self.options
        budget = self.config.max_num_batched_tokens
        cap = min(options.micro_batch_size, self.config.max_num_seqs)
        if options.mixed_batching:
            prefill = next((r for r in candidates if self._is_prefill(r)), None)
            decode = next((r for r in candidates if not self._is_prefill(r)), None)
            if prefill is not None and decode is not None and cap > 1 and budget > 1:
                # 保留一席 Prefill，避免持续 Decode 使新请求一直等待。
                candidates = [decode, prefill] + [r for r in candidates if r not in (decode, prefill)]
        else:
            phase = self._is_prefill(candidates[0])
            candidates = [r for r in candidates if self._is_prefill(r) == phase]

        items = []
        for index, request_id in enumerate(candidates):
            if len(items) == cap or budget == 0:
                break
            state = self.requests[request_id]
            seq = state.seq
            start = seq.num_cached_tokens
            if self._is_prefill(request_id):
                length = min(seq.num_prompt_tokens - start, options.prefill_chunk_size, budget)
                tokens = tuple(seq.token_ids[start:start + length])
                proposal = ()
                phase = "prefill"
                sample = start + length == seq.num_prompt_tokens
            else:
                # 混合批次首条 Decode 必须为后续 Prefill 留至少 1 个 token 的预算。
                reserve = int(options.mixed_batching and index == 0 and cap > 1
                              and any(self._is_prefill(r) for r in candidates[1:]))
                limit = min(options.speculative_tokens, max(0, budget - 1 - reserve),
                            seq.max_tokens - seq.num_completion_tokens - 1)
                proposal = tuple(self.proposer(tuple(seq.token_ids), limit))[:limit] if limit else ()
                vocab_size = self.config.hf_config.vocab_size
                if any(type(token) is not int or not 0 <= token < vocab_size for token in proposal):
                    raise ValueError("proposer returned an invalid token ID")
                tokens = (seq.last_token,) + proposal
                phase = "verify" if proposal else "decode"
                sample = True
            if start + len(tokens) > len(seq.block_table) * self.cache.block_size:
                raise RuntimeError("KV reservation exhausted")
            item = WorkItem(request_id, phase, start, tokens, tuple(seq.block_table),
                            seq.temperature, proposal, sample)
            items.append(item)
            budget -= len(tokens)
        # 先验证整个计划，再改变 ready/inflight，避免 proposer 异常留下半个批次。
        for item in items:
            state = self.requests[item.request_id]
            state.inflight = True
            state.seq.num_scheduled_tokens = len(item.input_ids)
            self.ready.remove(item.request_id)
        return BatchPlan(next(self._batch_ids), tuple(items))

    def complete(self, item, token_ids):
        state = self.requests[item.request_id]
        seq = state.seq
        state.inflight = False
        if state.cancelled:
            self._release(item.request_id)
            return (), "cancelled"
        emitted = []
        reason = None
        if item.sample:
            for token in token_ids:
                seq.append_token(token)
                emitted.append(token)
                if not seq.ignore_eos and token == self.config.eos:
                    reason = "eos"
                    break
                if seq.num_completion_tokens >= seq.max_tokens:
                    reason = "length"
                    break
        # 验证输入包括旧 last_token + 草稿；只提交实际接受的前缀。
        cached = item.end if item.phase == "prefill" else item.start + len(emitted)
        self.cache.commit(seq, cached)
        if reason:
            self._release(item.request_id)
        else:
            seq.status = (SequenceStatus.RUNNING if seq.num_cached_tokens >= seq.num_prompt_tokens
                          else SequenceStatus.WAITING)
            self.ready.append(item.request_id)
        return tuple(emitted), reason

    def cancel(self, request_id):
        state = self.requests.get(request_id)
        if state is None:
            return False
        state.cancelled = True
        if not state.inflight:
            self._release(request_id)
            return True
        return False

    def _release(self, request_id):
        state = self.requests.pop(request_id)
        if state.inflight:
            raise RuntimeError("cannot release KV while a GPU batch is using it")
        if state.seq.block_table:
            self.cache.deallocate(state.seq)
        for queue in (self.waiting, self.ready):
            if request_id in queue:
                queue.remove(request_id)
        state.seq.status = SequenceStatus.FINISHED

