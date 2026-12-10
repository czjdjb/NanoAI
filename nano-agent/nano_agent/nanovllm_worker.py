"""Run with nano-vllm's Python, outside its repository; JSONL on a private fd."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from nanovllm_protocol import MAX_FRAME, decode_response, strict_json


def generate(engine, tokenizer, sampling_params, request, max_model_len, temperature):
    limit = request["max_output_tokens"]
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("max_output_tokens must be positive")
    messages, tools = request["messages"], request["tools"]
    if not isinstance(messages, list) or not messages or not isinstance(tools, list):
        raise ValueError("expected messages and tools lists")
    started = time.perf_counter()
    prompt = tokenizer.apply_chat_template(messages, tools=tools or None,
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if len(prompt) + limit > max_model_len:
        return {"error": "context_limit", "detail":
            f"tokenized prompt ({len(prompt)}) + output reserve ({limit}) exceeds {max_model_len}; no input truncated"}
    output = engine.generate([prompt], sampling_params(temperature=temperature,
        max_tokens=limit, ignore_eos=False), use_tqdm=False)[0]
    tokens = output["token_ids"]
    if not isinstance(tokens, list) or not tokens or len(tokens) > limit:
        raise ValueError("nano-vllm returned invalid token IDs")
    eos = tokens[-1] == tokenizer.eos_token_id
    text = tokenizer.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False)
    message, reason = decode_response(text, tools, eos)
    return {"message": message, "finish_reason": reason, "metrics": {
        "prompt_tokens": len(prompt), "completion_tokens": len(tokens),
        "cached_tokens": None, "estimated": False, "ttft_ms": None,
        "duration_ms": (time.perf_counter() - started) * 1000,
        "finish_reason": reason, "backend": "nano-vllm", "streaming": False,
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()
    # Reserve the original stdout for JSON only. Native and Python diagnostics
    # go to stderr too; redirect_stdout alone cannot catch C/CUDA output.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(value):
        line = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(line.encode("utf-8")) > MAX_FRAME:
            raise ValueError("worker response exceeds protocol limit")
        protocol.write(line + "\n")
        protocol.flush()

    try:
        if args.max_model_len < 256 or not 0 < args.gpu_memory_utilization < 1:
            raise ValueError("invalid inference resource limits")
        if not math.isfinite(args.temperature) or args.temperature <= 1e-10:
            raise ValueError("nano-vllm requires positive temperature")
        repo, model = args.repo.resolve(strict=True), args.model.resolve(strict=True)
        sys.path.insert(0, str(repo))
        import nanovllm
        Path(nanovllm.__file__).resolve().relative_to(repo)
        from nanovllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        engine = LLM(str(model), enforce_eager=True, tensor_parallel_size=1,
            max_num_seqs=1, max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization)
        send({"type": "ready", "v": 1, "repo": str(repo), "model": str(model),
              "max_model_len": args.max_model_len, "streaming": False})
        while True:
            raw = sys.stdin.buffer.readline(MAX_FRAME + 1)
            if not raw:
                break
            if len(raw) > MAX_FRAME or not raw.endswith(b"\n"):
                raise ValueError("request exceeds protocol limit")
            request = strict_json(raw)
            if request.get("type") == "close":
                break
            request_id = request["id"]
            try:
                result = generate(engine, tokenizer, SamplingParams, request,
                                  args.max_model_len, args.temperature)
            except Exception as exc:
                send({"id": request_id, "error": "inference_error", "detail": f"{type(exc).__name__}: {exc}"[:2000]})
                # An interrupted/failed engine may have pending sequences.
                break
            send({"id": request_id, **result})
    except Exception as exc:
        send({"type": "fatal", "error": f"{type(exc).__name__}: {exc}"[:2000]})
        return 1
    finally:
        protocol.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
