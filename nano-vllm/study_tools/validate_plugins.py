"""真实 Qwen3/RTX 5060 检查；不以随机采样文本逐字相同作为正确性标准。

检查缓存/混合/多位置 logits 与独立完整上下文前向的一致性，八种功能
组合、动态到达、在途取消、资源回收，以及 profiler 中真实 CPU/GPU 重叠。
"""

import argparse
import json
import os
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.context import get_context
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm_ext import LLM, PluginConfig, SamplingParams
from nanovllm_ext.speculative import prompt_lookup, sample_verified


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def clean(engine):
    check(not engine.pending, "GPU pending batch leak")
    check(not engine.scheduler.requests, "request state leak")
    check(not engine.scheduler.cache.used_block_ids, "KV blocks leaked")
    check(len(engine.scheduler.cache.free_block_ids) == len(engine.scheduler.cache.blocks), "free list mismatch")
    check(all(block.ref_count == 0 for block in engine.scheduler.cache.blocks), "reference count leak")
    check(not engine.handles, "completed handles retained by server")


def configure(engine, **changes):
    clean(engine)
    options = replace(engine.plugins, **changes)
    engine.plugins = options
    engine.scheduler.options = options
    engine.stats.clear()
    engine.batch_history.clear()


def mixed_workload(engine):
    params = SamplingParams(max_tokens=12, ignore_eos=True, temperature=0.8)
    first = engine.submit([11, 12, 13] * 10, params)
    engine.step()
    check(not first.done.is_set(), "first request finished before later arrivals")
    later = [engine.submit([20 + i, 30 + i, 40 + i] * (12 + i * 5), params)
             for i in range(5)]
    handles = [first] + later
    rounds = 0
    while not all(handle.done.is_set() for handle in handles):
        engine.step()
        rounds += 1
        check(rounds < 160, "scheduler failed to make progress")
    for handle in handles:
        output = handle.result()
        check(len(output.token_ids) == params.max_tokens, "length/termination mismatch")
        check(output.finish_reason == "length", "unexpected stop reason")
    clean(engine)
    return dict(engine.stats)


@torch.inference_mode()
def full_reference(engine, prefix, indices):
    runner = engine.runner
    with torch.cuda.stream(runner.stream):
        length = len(prefix)
        tokens = torch.tensor(prefix, device="cuda", dtype=torch.int64)
        positions = torch.arange(length, device="cuda", dtype=torch.int64)
        cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
        slots = torch.full((length,), -1, device="cuda", dtype=torch.int32)
        set_context(True, cu, cu, length, length, slots)
        try:
            hidden = runner.model(tokens, positions)
            selected = hidden[torch.tensor(indices, device="cuda", dtype=torch.int64)]
            logits = F.linear(selected, runner.model.lm_head.weight)
        finally:
            reset_context()
    runner.stream.synchronize()
    return logits


@torch.inference_mode()
def original_cached_reference(engine, host, prefixes):
    """原输入准备、模型和 LM head 的独立对照，不修改原类/方法。"""
    clones = []
    for item in host.plan.items:
        seq = Sequence(prefixes[item.request_id], SamplingParams())
        seq.num_cached_tokens = item.start
        seq.num_scheduled_tokens = len(item.input_ids)
        seq.block_table = list(item.block_table)
        clones.append(seq)
    with torch.cuda.stream(engine.runner.stream):
        ids, positions = ModelRunner.prepare_prefill(engine.runner, clones)
        try:
            hidden = engine.runner.model(ids, positions)
            # 只在输出头前指定需读出的各位置；原 head 的索引/投影代码照常运行。
            selected = host.tensors["row_indices"].tolist()
            get_context().cu_seqlens_q = torch.tensor([0] + [i + 1 for i in selected],
                                                     device="cuda", dtype=torch.int32)
            logits = engine.runner.model.compute_logits(hidden)
        finally:
            reset_context()
    engine.runner.stream.synchronize()
    return logits


def logits_parity(engine):
    configure(engine, mixed_batching=True, async_scheduling=True, speculative_tokens=3)
    engine.scheduler.proposer = lambda history, limit: (1, 2, 3)[:limit]
    handles = [engine.submit([42] * 254, SamplingParams(max_tokens=7, ignore_eos=True)),
               engine.submit([31, 32, 33] * 12, SamplingParams(max_tokens=5, ignore_eos=True))]
    engine._drain_commands()
    compared = 0
    maximum_error = 0.0
    maximum_original_error = 0.0
    maximum_probability_l1 = 0.0
    phases = set()
    rounds = 0
    while engine.scheduler.requests:
        plan = engine.scheduler.schedule()
        check(plan is not None, "no progress in parity check")
        prefixes = {item.request_id: engine.scheduler.requests[item.request_id].seq.token_ids[:item.start]
                    + list(item.input_ids) for item in plan.items}
        host = engine.runner.prepare(plan)
        pending = engine.runner.submit(host, capture_logits=True)
        pending.event.synchronize()
        original = original_cached_reference(engine, host, prefixes)
        torch.testing.assert_close(pending.logits, original, atol=0.02, rtol=0.002)
        if original.numel():
            maximum_original_error = max(maximum_original_error,
                (pending.logits.float() - original.float()).abs().max().item())
        for item, (start, length) in zip(plan.items, host.rows):
            phases.add(item.phase)
            if not length:
                continue
            indices = list(range(item.start, item.end)) if item.proposal else [item.end - 1]
            reference = full_reference(engine, prefixes[item.request_id], indices)
            actual = pending.logits[start:start + length]
            error = (actual.float() - reference.float()).abs().max().item()
            maximum_error = max(maximum_error, error)
            baseline = original[start:start + length]
            # BF16 完整重算与分块缓存会有数值差异；以未修改的原缓存路径为基准，
            # 不放宽阈值来把它们误报成逐元素相等。插件不应额外增加这项偏差。
            baseline_error = (baseline.float() - reference.float()).abs().max().item()
            check(error <= baseline_error + 0.021, "extension introduced additional full-context error")
            probability_l1 = (actual.float().softmax(-1) - reference.float().softmax(-1)).abs().sum(-1).max().item()
            maximum_probability_l1 = max(maximum_probability_l1, probability_l1)
            compared += length
        engine._retire(pending)
        for state in engine.scheduler.requests.values():
            if state.seq.num_completion_tokens:
                check(state.seq.num_cached_tokens == state.seq.num_tokens - 1,
                      "speculative KV rollback boundary is wrong")
        rounds += 1
        check(rounds < 80, "parity test did not terminate")
    check("verify" in phases, "multi-position target verification was not exercised")
    check(engine.stats["rejected_proposals"] > 0, "real target rejection was not exercised")
    for handle in handles:
        handle.result()
    clean(engine)
    return {"compared_logit_rows": compared,
            "vs_original_cached_max_absolute_error": maximum_original_error,
            "original_cached_atol": 0.02, "original_cached_rtol": 0.002,
            "full_context_recompute_max_absolute_difference": maximum_error,
            "full_context_recompute_max_probability_l1": maximum_probability_l1,
            "full_context_note": "BF16 full recompute differs from the unchanged original cached path on repeated-token stress inputs; no claim of elementwise equality",
            "phases": sorted(phases),
            "rejections": engine.stats["rejected_proposals"]}


def inflight_cancel(engine):
    configure(engine, speculative_tokens=3)
    handle = engine.submit([55] * 129, SamplingParams(max_tokens=20, ignore_eos=True))
    engine._drain_commands()
    plan = engine.scheduler.schedule()
    host = engine.runner.prepare(plan)
    pending = engine.runner.submit(host)
    engine.pending.append(pending)
    blocks = list(engine.scheduler.requests[handle.request_id].seq.block_table)
    engine.cancel(handle)
    engine._drain_commands()
    check(all(block in engine.scheduler.cache.used_block_ids for block in blocks),
          "inflight KV released before collecting its completion event")
    engine._retire(engine.pending.popleft())
    check(handle.result().finish_reason == "cancelled", "cancel did not terminate request")
    clean(engine)
    return {"deferred_release_blocks": len(blocks), "all_reclaimed": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B"))
    parser.add_argument("--record-dir", default="study_tools/plugin_extension_records/20261204T1730")
    args = parser.parse_args()
    record = Path(args.record_dir)
    record.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "checks": {}}
    options = PluginConfig(prefill_chunk_size=32, micro_batch_size=2)
    with LLM(args.model, plugins=options, gpu_memory_utilization=0.45,
             max_num_batched_tokens=64, max_model_len=1024, max_num_seqs=16) as engine:
        previous_block_size = Sequence.block_size
        try:
            LLM(args.model, kvcache_block_size=512)
        except RuntimeError:
            pass
        else:
            raise AssertionError("second engine unexpectedly initialized")
        check(Sequence.block_size == previous_block_size, "failed second engine mutated the active sequence class")
        report["checks"]["second_engine_guard_preserves_active_state"] = "PASS"
        # 先验证 GPU 上接受全部候选/首候选拒绝的两个确定分支。
        logits = torch.tensor([[0., -1000.], [-1000., 0.], [0., -1000.]], device="cuda")
        tokens, count = sample_verified(logits, 1.0, (0, 1))
        check(count.item() == 3 and tokens.tolist() == [0, 1, 0], "GPU all-accept/bonus failed")
        tokens, count = sample_verified(logits, 1.0, (1, 0))
        check(count.item() == 1 and tokens[0].item() == 0, "GPU rejection failed")
        report["checks"]["gpu_sampler_accept_reject_bonus"] = "PASS"
        report["checks"]["cached_and_verified_logits"] = logits_parity(engine)
        report["checks"]["inflight_cancel"] = inflight_cancel(engine)

        combinations = []
        for mixed in (False, True):
            for asynchronous in (False, True):
                for speculative in (0, 3):
                    configure(engine, mixed_batching=mixed, async_scheduling=asynchronous,
                              speculative_tokens=speculative)
                    # 确定性测试草稿保证验证分支实际被执行，不冒充额外草稿模型。
                    engine.scheduler.proposer = lambda history, limit: (1, 2, 3)[:limit]
                    stats = mixed_workload(engine)
                    if mixed:
                        check(stats.get("mixed_batches", 0) > 0, "true mixed batch not observed")
                    if not asynchronous:
                        check(stats["max_inflight_batches"] == 1, "sync mode had multiple inflight batches")
                    if speculative:
                        check(stats.get("verification_batches", 0) > 0, "speculative mode was bypassed")
                    combinations.append({"mixed": mixed, "async": asynchronous,
                                         "speculative_tokens": speculative, "stats": stats})
                    print("PASS combination", mixed, asynchronous, speculative, flush=True)
        report["checks"]["eight_feature_combinations"] = combinations

        configure(engine, mixed_batching=True, async_scheduling=True, speculative_tokens=3)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            mixed_workload(engine)
        trace_path = record / "cpu_gpu_overlap_trace.json"
        profiler.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text())
        events = trace["traceEvents"]
        prepares = [event for event in events if event.get("name") == "nanovllm_ext.cpu_schedule_prepare"
                    and event.get("ph") == "X"]
        kernels = [event for event in events if event.get("cat") == "kernel" and event.get("ph") == "X"]
        overlaps = sum(any(kernel["ts"] < cpu["ts"] + cpu.get("dur", 0)
                           and cpu["ts"] < kernel["ts"] + kernel.get("dur", 0)
                           for kernel in kernels) for cpu in prepares)
        check(overlaps > 0, "profiler found no real CPU preparation / GPU kernel overlap")
        report["checks"]["actual_cpu_gpu_overlap"] = {"cpu_prepare_ranges": len(prepares),
            "gpu_kernels": len(kernels), "overlapping_cpu_ranges": overlaps,
            "trace": str(trace_path), "stats": dict(engine.stats)}

        # 后台驱动与多个生产者并发 submit，使用默认 prompt lookup。
        configure(engine, speculative_tokens=3)
        engine.scheduler.proposer = lambda history, limit: prompt_lookup(history, limit, options.max_ngram)
        engine.start()
        with ThreadPoolExecutor(max_workers=3) as pool:
            handles = list(pool.map(lambda i: engine.submit([60 + i, 70 + i] * 15,
                SamplingParams(max_tokens=8, ignore_eos=True)), range(6)))
        for handle in handles:
            check(len(handle.result(timeout=60).token_ids) == 8, "background producer request failed")
        bad = engine.submit([], SamplingParams(max_tokens=2))
        try:
            bad.result(timeout=30)
        except ValueError:
            pass
        else:
            raise AssertionError("empty input was not rejected")
        good = engine.submit("Hello", SamplingParams(max_tokens=2, ignore_eos=True))
        good.result(timeout=30)
        # 等待最后一个驱动 step 结束后检查一致性。
        with engine._driver_lock:
            clean(engine)
        report["checks"]["background_multi_producer_and_invalid_input_recovery"] = "PASS"
    previous_dtype, previous_device = torch.get_default_dtype(), torch.get_default_device()
    previous_block_size = Sequence.block_size
    try:
        LLM(args.model, plugins=options, gpu_memory_utilization=0.0001,
            max_num_batched_tokens=32, max_model_len=512, kvcache_block_size=512)
    except AssertionError:
        pass
    else:
        raise AssertionError("unreasonably small KV memory budget was not rejected")
    check(not torch.distributed.is_initialized(), "failed constructor leaked a process group")
    check(torch.get_default_dtype() == previous_dtype and torch.get_default_device() == previous_device,
          "failed constructor changed the caller's default dtype/device")
    check(Sequence.block_size == previous_block_size, "failed constructor changed Sequence.block_size")
    report["checks"]["failed_constructor_restores_process_state"] = "PASS"
    # 模拟 submit() 已发出 CUDA 操作、尚未成功登记 PendingBatch 就抛异常的情形。
    # close() 必须先同步，再回收孤立的在途预留；同时验证关闭后可创建新引擎。
    with LLM(args.model, plugins=options, gpu_memory_utilization=0.45,
             max_num_batched_tokens=64, max_model_len=512, max_num_seqs=4) as reopened:
        handle = reopened.submit([77] * 129, SamplingParams(max_tokens=8, ignore_eos=True))
        reopened._drain_commands()
        plan = reopened.scheduler.schedule()
        orphan = reopened.runner.submit(reopened.runner.prepare(plan))
        check(reopened.scheduler.requests[handle.request_id].inflight, "orphan was not in flight")
        reopened.close()
        check(handle.result().finish_reason == "cancelled", "orphan close did not finish handle")
        clean(reopened)
        del orphan
    report["checks"]["orphaned_submit_close_and_reopen"] = "PASS"
    report["elapsed_seconds"] = round(perf_counter() - started, 3)
    paths = sorted(Path('nanovllm_ext').glob('*.py')) + [Path('example_plugins.py'),
        Path('study_tools/test_plugins_cpu.py'), Path('study_tools/validate_plugins.py')]
    report["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    report["status"] = "PASS"
    (record / "gpu_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
