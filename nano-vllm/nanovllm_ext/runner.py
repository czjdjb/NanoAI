"""单卡 Eager 执行器：复用原 Qwen3/Attention，显式分离提交与收取。

每个在途批次拥有独立的输入、结果和 pinned CPU 缓冲区。
模型操作只由一个驱动线程按顺序提交到同一 CUDA Stream；全局 Context
仅在提交模型时使用，不允许多个线程并发执行 forward。
"""

import gc

import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.context import reset_context, set_context

from .speculative import sample_verified
from .state import HostBatch, PendingBatch


class Runner(ModelRunner):
    def __init__(self, config):
        if dist.is_initialized():
            raise RuntimeError("one nano-vllm engine per process; close the existing engine first")
        previous_dtype = torch.get_default_dtype()
        previous_device = torch.get_default_device()
        try:
            super().__init__(config, 0, [])
        except Exception:
            if dist.is_initialized():
                torch.cuda.synchronize()
                dist.destroy_process_group()
            for name in ("model", "kv_cache", "sampler"):
                self.__dict__.pop(name, None)
            gc.collect()
            torch.cuda.empty_cache()
            raise
        finally:
            torch.set_default_dtype(previous_dtype)
            torch.set_default_device(previous_device)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.closed = False

    def prepare(self, plan):
        """纯 CPU 元数据准备，可与前一个批次的 GPU 执行重叠。"""
        input_ids, positions, slots, tables = [], [], [], []
        cu_q, cu_k, row_indices, rows = [0], [0], [], []
        width = max(len(item.block_table) for item in plan.items)
        block_size = self.block_size
        for item in plan.items:
            offset = len(input_ids)
            input_ids.extend(item.input_ids)
            positions.extend(range(item.start, item.end))
            slots.extend(item.block_table[pos // block_size] * block_size + pos % block_size
                         for pos in range(item.start, item.end))
            tables.append(list(item.block_table) + [-1] * (width - len(item.block_table)))
            cu_q.append(cu_q[-1] + len(item.input_ids))
            cu_k.append(cu_k[-1] + item.end)
            first_row = len(row_indices)
            if item.sample:
                row_indices.extend(range(offset, offset + len(item.input_ids)) if item.proposal
                                   else [offset + len(item.input_ids) - 1])
            rows.append((first_row, len(row_indices) - first_row))

        def pinned(data, dtype):
            return torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True)

        tensors = {
            "input_ids": pinned(input_ids, torch.int64),
            "positions": pinned(positions, torch.int64),
            "slots": pinned(slots, torch.int32),
            "tables": pinned(tables, torch.int32),
            "cu_q": pinned(cu_q, torch.int32),
            "cu_k": pinned(cu_k, torch.int32),
            "row_indices": pinned(row_indices, torch.int64),
        }
        return HostBatch(plan, tensors, tuple(rows))

    @torch.inference_mode()
    def submit(self, host, capture_logits=False):
        """只提交工作，不在这里 .tolist()/等待 GPU 完成。"""
        if self.closed:
            raise RuntimeError("runner is closed")
        with torch.cuda.stream(self.stream):
            dev = {name: value.to("cuda", non_blocking=True) for name, value in host.tensors.items()}
            items = host.plan.items
            set_context(True, dev["cu_q"], dev["cu_k"],
                        max(len(item.input_ids) for item in items), max(item.end for item in items),
                        dev["slots"], block_tables=dev["tables"])
            try:
                hidden = self.model(dev["input_ids"], dev["positions"])
                # 直接复用 LM head 权重，显式选取验证位置，绕过原 head 的末位置裁剪。
                selected = hidden.index_select(0, dev["row_indices"])
                logits = F.linear(selected, self.model.lm_head.weight)
                result = torch.zeros((len(items), max(len(item.proposal) + 1 for item in items)),
                                     device="cuda", dtype=torch.int64)
                counts = torch.zeros(len(items), device="cuda", dtype=torch.int64)
                for i, (item, (start, length)) in enumerate(zip(items, host.rows)):
                    if length:
                        sampled, valid = sample_verified(logits[start:start + length],
                                                         item.temperature, item.proposal)
                        result[i, :length] = sampled
                        counts[i] = valid
                cpu_tokens = torch.empty(result.shape, dtype=torch.int64, device="cpu", pin_memory=True)
                cpu_counts = torch.empty(counts.shape, dtype=torch.int64, device="cpu", pin_memory=True)
                cpu_tokens.copy_(result, non_blocking=True)
                cpu_counts.copy_(counts, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self.stream)
            finally:
                reset_context()
        return PendingBatch(host, event, cpu_tokens, cpu_counts,
                            list(dev.values()) + [result, counts], logits if capture_logits else None)

    def collect(self, pending):
        # Event 覆盖模型、采样与 D2H；完成后才能读 pinned 结果、释放 KV。
        pending.event.synchronize()
        tokens = pending.tokens.tolist()
        counts = pending.counts.tolist()
        return [row[:count] for row, count in zip(tokens, counts)]

    def close(self):
        if not self.closed:
            self.stream.synchronize()
            self.closed = True
            super().exit()
            # 权重的 weight_loader 是绑定方法，会形成模块/Parameter 引用环。
            # 显式清理并 GC，保证同进程关闭后重新创建引擎不会残留整份模型/KV。
            del self.model, self.kv_cache, self.sampler
            gc.collect()
            torch.cuda.empty_cache()

