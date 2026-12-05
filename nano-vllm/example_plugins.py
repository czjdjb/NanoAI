"""独立示例。原 example.py 及其所有学习批注均不改动。"""

import argparse
import json
import os

import torch

from nanovllm_ext import LLM, PluginConfig, SamplingParams


def main():
    parser = argparse.ArgumentParser(description="nano-vllm 可选外置扩展（单卡 Eager）")
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-0.6B"))
    parser.add_argument("--speculative-tokens", type=int, default=3,
                        help="0 关闭投机；正数启用确定性 prompt lookup，不加载草稿模型")
    parser.add_argument("--mixed-batching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefill-chunk-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--memory-fraction", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    options = PluginConfig(mixed_batching=args.mixed_batching,
                           async_scheduling=args.async_scheduling,
                           speculative_tokens=args.speculative_tokens,
                           prefill_chunk_size=args.prefill_chunk_size,
                           micro_batch_size=args.micro_batch_size)
    params = SamplingParams(temperature=0.6, max_tokens=args.max_tokens)
    with LLM(args.model, plugins=options, gpu_memory_utilization=args.memory_fraction) as llm:
        prompts = ["介绍你自己。", "列出 30 以内的质数。", "简要解释 KV Cache 的作用。"]
        texts = [llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
        # 第一条进入后先执行一轮，剩余请求随后到达；无需等第一条结束。
        handles = [llm.submit(texts[0], params)]
        llm.step()
        handles.extend(llm.submit(text, params) for text in texts[1:])
        while not all(handle.done.is_set() for handle in handles):
            llm.step()
        for prompt, handle in zip(prompts, handles):
            print(f"\nPrompt: {prompt}\nCompletion: {handle.result().text}")
        print("\n插件统计（功能计数，不代表性能提升）：")
        print(json.dumps(dict(llm.stats), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
