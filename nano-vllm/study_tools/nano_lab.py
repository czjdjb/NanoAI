"""nano-vLLM 中文学习与测试工具。

支持环境检查、最小推理测试、数值一致性检查和批量性能实验。
性能计时包含引擎调度与执行，不包含 HTTP 或网络耗时。
"""

from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter
from datetime import datetime, timezone


def arguments():
    command = f'python "{Path(__file__).resolve()}"'
    examples = f"""四种模式分别做什么：
  env    检查 Python 版本、依赖、源码位置与本地模型文件；默认模式。
         只做环境检查，不加载模型权重，不执行 GPU 推理。
  smoke  运行一个简短请求，检查能否生成输出，以及结束后 KV 缓存块是否释放。
         这是基本运行测试，不评判回答内容是否正确。
  check  固定相同的 token 历史，对比 nano-vLLM 与 Transformers 的 logits
         （词表分数），覆盖短输入的 prefill 和使用 KV 缓存的 decode。
         只检查少量案例，不能代表完整的正确性验证。
  bench  遍历 batch 和输入长度，记录吞吐量、首 token 耗时、后续 token
         平均间隔、逐步计时与 KV 缓存块使用情况。

可复制的使用示例（在已经激活目标虚拟环境的终端执行）：
  查看帮助：
    {command} -h

  检查环境（也可以不写 --mode，默认就是 env）：
    {command} --mode env

  最小推理测试，最多生成 32 个 token：
    {command} --mode smoke --output-len 32

  与 Transformers 做数值对照：
    {command} --mode check

  测试 batch=1、2、4，以及每条输入为 64、256 个 token 的组合：
    {command} --mode bench \\
      --batch 1 2 4 --input-lens 64 256 --output-len 32 --repeats 3

  允许使用 CUDA Graph，测试一个较小的性能案例：
    {command} --mode bench --no-eager \\
      --batch 1 --input-lens 64 --output-len 32

结果与计时说明：
  - env 和 -h/--help 可以在推理依赖尚未装齐时运行。
  - smoke、check、bench 需要依赖齐全、本地模型可用，以及可用的 CUDA GPU。
  - GPU 模式结束后，将结果保存到脚本所在目录的 results/；
    可用 --results-dir 指定其他目录。env 不写结果文件。
  - TTFT 是引擎内首 token 耗时；TPOT 是首 token 之后的平均 token 间隔。
  - bench 不计入模型初始化、输入分词及 HTTP/网络耗时；每步同步与统计
    会引入额外开销，与仓库 bench.py 的测量口径不同。
  - 退出码：0 表示成功；1 表示数值检查未通过；2 表示参数或环境存在问题。
"""
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name,
        description=__doc__,
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    common = parser.add_argument_group('通用选项')
    common.add_argument('-h', '--help', action='help',
                        help='显示中文参数说明、模式用途和使用示例，然后退出')
    common.add_argument('--mode', choices=['env', 'smoke', 'check', 'bench'], default='env',
                        help='运行模式，具体用途见下方说明（默认：%(default)s）')
    common.add_argument('--repo', type=Path, default=Path('/home/chn/nano-vllm'),
                        metavar='目录', help='nano-vLLM 源码根目录（默认：%(default)s）')
    common.add_argument('--model', type=Path, default=Path('/home/chn/huggingface/Qwen3-0.6B'),
                        metavar='目录', help='本地模型目录，包含权重、配置和分词器（默认：%(default)s）')
    common.add_argument('--results-dir', type=Path, default=None, metavar='目录',
                        help='GPU 模式的 JSON 结果保存目录（默认：脚本所在目录的 results/）')

    execution = parser.add_argument_group('推理与显存设置')
    execution.add_argument('--eager', action=argparse.BooleanOptionalAction, default=True,
                           help='--eager 使用普通执行、关闭 CUDA Graph；--no-eager 允许启用 '
                                'CUDA Graph（默认：--eager）')
    execution.add_argument('--memory-fraction', type=float, default=0.65, metavar='比例',
                           help='传给引擎的 GPU 显存利用率，取值大于 0 且小于 1；'
                                '不是操作系统级显存硬上限（默认：%(default)s）')
    execution.add_argument('--model-len', type=int, default=2048, metavar='N',
                           help='单请求最大总长度，须容纳输入与输出 token（默认：%(default)s）')
    execution.add_argument('--token-budget', type=int, default=1024, metavar='N',
                           help='传给引擎 max_num_batched_tokens 的调度 token 预算，'
                                '不同于每条请求的输出上限（默认：%(default)s）')

    scale = parser.add_argument_group('测试规模与重复次数')
    scale.add_argument('--batch', nargs='+', type=int, default=[1, 2, 4, 8], metavar='B',
                       help='bench 的请求批量列表，例如 --batch 1 2 4（默认：%(default)s）')
    scale.add_argument('--input-lens', nargs='+', type=int, default=[64, 256], metavar='N',
                       help='bench 中每条请求的输入 token 数列表（默认：%(default)s）')
    scale.add_argument('--output-len', type=int, default=32, metavar='N',
                       help='smoke 的最大输出 token 数；bench 的固定输出 token 数'
                            '（默认：%(default)s）')
    scale.add_argument('--repeats', type=int, default=3, metavar='N',
                       help='bench 中每种 batch 与输入长度组合的正式测量次数，'
                            '不含预热（默认：%(default)s）')

    accuracy = parser.add_argument_group('数值检查参数（--mode check）')
    accuracy.add_argument('--atol', type=float, default=0.1, metavar='数值',
                          help='比较 logits 时允许的绝对误差（默认：%(default)s）')
    accuracy.add_argument('--rtol', type=float, default=0.02, metavar='数值',
                          help='比较 logits 时允许的相对误差（默认：%(default)s）')
    args = parser.parse_args()
    if min(args.batch + args.input_lens + [args.output_len, args.repeats]) <= 0:
        parser.error('batch、输入长度、输出长度和重复次数都必须是正整数')
    if max(args.input_lens) + args.output_len > args.model_len:
        parser.error('输入长度与输出长度之和不能超过 --model-len')
    if not 0 < args.memory_fraction < 1:
        parser.error('--memory-fraction 必须大于 0 且小于 1')
    return args


def inspect_environment(args):
    sys.path.insert(0, str(args.repo.resolve()))
    versions = {}
    for name in ['nano-vllm', 'torch', 'triton', 'transformers', 'flash-attn', 'xxhash']:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    origins = {}
    for name in ['nanovllm', 'torch', 'triton', 'transformers', 'flash_attn', 'xxhash']:
        spec = importlib.util.find_spec(name)
        origins[name] = spec.origin if spec else None
    errors = []
    if not (3, 10) <= sys.version_info[:2] < (3, 13):
        errors.append('项目要求 Python >=3.10,<3.13；建议使用独立的 Python 3.12 环境。')
    for name, origin in origins.items():
        if origin is None:
            errors.append(f'缺少依赖模块：{name}')
    if not (args.model / 'config.json').is_file():
        errors.append(f'找不到本地模型配置文件：{args.model / "config.json"}')
    fingerprints = {}
    for relative in ['nanovllm/engine/scheduler.py', 'nanovllm/engine/model_runner.py',
                     'nanovllm/layers/attention.py']:
        path = args.repo / relative
        if path.is_file():
            fingerprints[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'python': sys.executable, 'python_version': sys.version,
            'repo': str(args.repo), 'model': str(args.model),
            'versions': versions, 'module_origins': origins,
            'source_sha256': fingerprints, 'errors': errors}


def create_engine(args):
    import torch
    from nanovllm import LLM, SamplingParams
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable to this interpreter')
    torch.manual_seed(0)
    engine = LLM(str(args.model), enforce_eager=args.eager,
                 tensor_parallel_size=1, max_model_len=args.model_len,
                 max_num_seqs=max(8, max(args.batch)),
                 max_num_batched_tokens=args.token_budget,
                 gpu_memory_utilization=args.memory_fraction)
    return engine, SamplingParams


def close_engine(engine):
    # The engine already registers exit() with atexit; avoid calling it twice.
    atexit.unregister(engine.exit)
    engine.exit()


def smoke(args):
    engine, params_type = create_engine(args)
    try:
        prompt = engine.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': 'Please introduce yourself in one short sentence.'}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        result = engine.generate([prompt], params_type(temperature=0.6, max_tokens=args.output_len), use_tqdm=False)
        assert len(result) == 1 and 0 < len(result[0]['token_ids']) <= args.output_len
        assert not engine.scheduler.block_manager.used_block_ids
        return {'mode': 'smoke', 'output': result[0], 'active_blocks_after_finish': 0}
    finally:
        close_engine(engine)


def measure(engine, params_type, prompts, output_len):
    import torch
    params = params_type(temperature=0.6, max_tokens=output_len, ignore_eos=True)
    torch.cuda.synchronize()
    started = perf_counter()
    sequences = []
    for prompt in prompts:
        engine.add_request(prompt, params)
        sequences.append(engine.scheduler.waiting[-1])
    stamps = {seq.seq_id: [] for seq in sequences}
    step_records = []
    observed_blocks = 0
    while not engine.is_finished():
        before = {seq.seq_id: seq.num_completion_tokens for seq in sequences}
        step_started = perf_counter()
        _, scheduled_tokens = engine.step()
        torch.cuda.synchronize()
        now = perf_counter()
        for seq in sequences:
            delta = seq.num_completion_tokens - before[seq.seq_id]
            assert delta in (0, 1)
            if delta:
                stamps[seq.seq_id].append(now - started)
        observed_blocks = max(observed_blocks, len(engine.scheduler.block_manager.used_block_ids))
        step_records.append({'phase': 'prefill' if scheduled_tokens > 0 else 'decode',
                             'scheduled_tokens': abs(scheduled_tokens),
                             'elapsed_ms': (now - step_started) * 1000})
    elapsed = perf_counter() - started
    assert all(seq.num_completion_tokens == output_len for seq in sequences)
    assert not engine.scheduler.block_manager.used_block_ids
    ttft = [stamps[seq.seq_id][0] * 1000 for seq in sequences]
    tpot = [(times[-1] - times[0]) * 1000 / (len(times) - 1)
            for times in stamps.values() if len(times) > 1]
    total = sum(seq.num_completion_tokens for seq in sequences)
    return {'elapsed_s': elapsed, 'output_tokens': total, 'output_tokens_per_s': total / elapsed,
            'engine_ttft_ms_mean': statistics.mean(ttft),
            'engine_tpot_ms_mean': statistics.mean(tpot) if tpot else None,
            'e2e_ms_mean': statistics.mean(times[-1] * 1000 for times in stamps.values()),
            'observed_active_blocks_after_step_max': observed_blocks,
            'active_blocks_after_finish': 0, 'steps': step_records}


def benchmark(args):
    engine, params_type = create_engine(args)
    records = []
    summaries = []
    try:
        case_number = 0
        for length in args.input_lens:
            for batch in args.batch:
                case_number += 1
                def prompts_for(seed):
                    rng = random.Random(seed)
                    return [[rng.randrange(100, 10000) for _ in range(length)] for _ in range(batch)]
                # Warm each shape. Fresh random prefixes avoid intentional cache hits.
                measure(engine, params_type, prompts_for(100000 + case_number), min(8, args.output_len))
                trials = []
                for repeat in range(args.repeats):
                    result = measure(engine, params_type,
                                     prompts_for(case_number * 1000 + repeat), args.output_len)
                    result.update(batch=batch, input_tokens_per_request=length, repeat=repeat)
                    records.append(result)
                    trials.append(result)
                summary = {'batch': batch, 'input_tokens_per_request': length,
                           'output_tokens_per_request': args.output_len,
                           'output_tokens_per_s_median': statistics.median(t['output_tokens_per_s'] for t in trials),
                           'engine_ttft_ms_mean_median': statistics.median(t['engine_ttft_ms_mean'] for t in trials),
                           'engine_tpot_ms_mean_median': statistics.median(t['engine_tpot_ms_mean'] for t in trials) if args.output_len > 1 else None}
                summaries.append(summary)
                print(json.dumps(summary), flush=True)
        return {'mode': 'bench', 'eager': args.eager,
                'timing_scope': 'engine scheduling and execution; excludes initialization, tokenization, HTTP/network',
                'sampling': 'temperature=0.6, ignore_eos=True; fixed output count',
                'summaries': summaries, 'trials': records}
    finally:
        close_engine(engine)


def check_logits(args):
    """Teacher-forced comparison: check the same token history in both models."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    texts = ['Hello, my name is', 'The capital of France is']
    prompts = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    forced = [100, 101, 102]
    references = {}
    reference = AutoModelForCausalLM.from_pretrained(
        str(args.model), local_files_only=True, dtype='auto', attn_implementation='sdpa').cuda().eval()
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            for step in range(len(forced)):
                ids = torch.tensor([prompt + forced[:step]], device='cuda')
                out = reference(input_ids=ids, use_cache=False)
                references[index, step] = out.logits[0, -1].float().cpu()
                del ids, out
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    engine, params_type = create_engine(args)
    from nanovllm.utils.context import reset_context
    results = []
    try:
        sequence_index = {}
        params = params_type(temperature=0.6, max_tokens=len(forced), ignore_eos=True)
        for index, prompt in enumerate(prompts):
            engine.add_request(prompt, params)
            sequence_index[engine.scheduler.waiting[-1].seq_id] = index
        while not engine.is_finished():
            seqs, is_prefill = engine.scheduler.schedule()
            runner = engine.model_runner
            ids, positions = runner.prepare_prefill(seqs) if is_prefill else runner.prepare_decode(seqs)
            with torch.inference_mode():
                actual = runner.run_model(ids, positions, is_prefill).float().cpu()
            choices = []
            for row, seq in enumerate(seqs):
                index = sequence_index[seq.seq_id]
                step = seq.num_completion_tokens
                expected = references[index, step]
                error = (actual[row] - expected).abs()
                passed = torch.allclose(actual[row], expected, atol=args.atol, rtol=args.rtol)
                results.append({'request': index, 'step': step, 'phase': 'prefill' if is_prefill else 'decode',
                                'max_abs_error': error.max().item(), 'mean_abs_error': error.mean().item(),
                                'same_top1': actual[row].argmax().item() == expected.argmax().item(),
                                'passed': passed})
                choices.append(forced[step])
            reset_context()
            engine.scheduler.postprocess(seqs, choices, is_prefill)
        assert not engine.scheduler.block_manager.used_block_ids
        return {'mode': 'check', 'passed': all(item['passed'] for item in results),
                'scope': 'short raw prompts, BF16/FP16 logits, prefill + cached decode; forced tokens; not a full conformance suite',
                'atol': args.atol, 'rtol': args.rtol, 'comparisons': results}
    finally:
        close_engine(engine)


def main():
    args = arguments()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    environment = inspect_environment(args)
    if args.mode == 'env':
        print(json.dumps(environment, ensure_ascii=False, indent=2))
        return 2 if environment['errors'] else 0
    if environment['errors']:
        print(json.dumps(environment, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    if args.mode == 'smoke':
        result = smoke(args)
    elif args.mode == 'bench':
        result = benchmark(args)
    else:
        result = check_logits(args)
    import torch
    result['hardware'] = {'gpu_name': torch.cuda.get_device_name(0),
                          'compute_capability': torch.cuda.get_device_capability(0),
                          'torch_cuda': torch.version.cuda}
    result['experiment_config'] = {'eager': args.eager, 'memory_fraction': args.memory_fraction,
                                  'model_len': args.model_len, 'token_budget': args.token_budget,
                                  'batch': args.batch, 'input_lens': args.input_lens,
                                  'output_len': args.output_len, 'repeats': args.repeats}
    result['environment'] = environment
    result['created_utc'] = datetime.now(timezone.utc).isoformat()
    output_dir = args.results_dir or (Path(__file__).resolve().parent / 'results')
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'{args.mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'Results saved: {output}')
    return 1 if result.get('passed') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
