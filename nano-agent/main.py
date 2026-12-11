"""Run an agent, a reproducible Mock demo, or an entirely read-only log replay."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from nano_agent.extras import Extras
from nano_agent.loop import Agent, Config, MockModel, OpenAIModel
from nano_agent.mcp_bridge import MCPBridge
from nano_agent.trace import ConsoleTrace, inspect_request, replay
from nano_agent.compaction import CONTEXT_POLICIES
from nano_agent.control import BUDGETS
from nano_agent.handoff import HANDOFF_POLICIES

FEATURES = ("stop", "subagents", "spill", "compact", "skills")


def read_config(path):
    return None if path is None else json.loads(path.read_text(encoding="utf-8-sig"))


def parse_args():
    parser = argparse.ArgumentParser(description="nano-agent white-box laboratory")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--backend", choices=("openai", "nano-vllm"), default="openai")
    parser.add_argument("--nano-vllm-python", type=Path, help="Python executable in nano-vllm's existing environment")
    parser.add_argument("--nano-vllm-repo", type=Path, help="existing nano-vllm source directory (read only)")
    parser.add_argument("--nano-vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--nano-vllm-memory", type=float, default=0.35)
    parser.add_argument("--nano-vllm-temperature", type=float, default=0.1)
    parser.add_argument("--nano-vllm-timeout", type=float, default=120)
    parser.add_argument("--base-url")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", choices=("disabled", "enabled"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--replay", type=Path, help="read-only event timeline")
    mode.add_argument("--demo", choices=("repair", "context", "resume", "subagent", "budget"))
    mode.add_argument("--list-extras", action="store_true", help="list available rules and templates without a model call")
    parser.add_argument("--template", help="expand a named prompt template with the explicit task")
    parser.add_argument("--rule", action="append", default=[], help="enable a named rule for a new session; repeatable")
    parser.add_argument("--step", type=int, help="inspect the Nth recorded request with --replay")
    parser.add_argument("--trace", action="store_true", help="live event summaries on stderr")
    parser.add_argument("--stream-events", action="store_true", help="stream provisional model text to stderr")
    parser.add_argument("--mcp-config", type=Path)
    parser.add_argument("--hooks", type=Path)
    parser.add_argument("--dynamic-prefix", action="store_true")
    parser.add_argument("--context-policy", choices=tuple(CONTEXT_POLICIES))
    parser.add_argument("--budget-policy", choices=tuple(BUDGETS))
    parser.add_argument("--handoff-policy", choices=tuple(HANDOFF_POLICIES))
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--max-seconds", type=float)
    for name in ("context_limit", "max_turns", "max_tool_calls", "max_stop_retries"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Config, name))
    for name in FEATURES:
        parser.add_argument("--no-" + name, action="store_true")
    args = parser.parse_args()
    if args.prompt is None and not any((args.resume, args.replay, args.demo, args.list_extras)):
        parser.error("provide a prompt, --resume, --demo or --replay")
    if args.step is not None and not args.replay:
        parser.error("--step requires --replay")
    if args.stream_events and (args.demo or args.replay or args.list_extras):
        parser.error("--stream-events requires a normal agent run")
    if args.handoff_policy and (args.replay or args.list_extras):
        parser.error("--handoff-policy requires an agent run or the subagent demo")
    if args.prompt is not None and (args.replay or args.demo or args.list_extras):
        parser.error("--replay and --demo do not take a prompt")
    if (args.template or args.rule) and (args.replay or args.demo or args.list_extras):
        parser.error("Extras selections apply to normal agent runs only")
    if args.template and args.prompt is None:
        parser.error("--template requires a task prompt")
    if args.rule and args.resume:
        parser.error("rules are frozen on resume; omit --rule")
    if args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be positive")
    if args.no_compact and args.context_policy not in (None, "full"):
        parser.error("--no-compact conflicts with a compact context policy")
    if args.backend == "nano-vllm":
        if args.mock or args.base_url or args.thinking or args.demo or args.replay or args.list_extras:
            parser.error("--backend nano-vllm requires a normal local agent run")
        if not args.nano_vllm_python or not args.nano_vllm_repo:
            parser.error("nano-vllm requires --nano-vllm-python, --nano-vllm-repo and --model pointing to local paths")
    return args


def make_model(args, stack):
    """Only the composition root knows provider-specific constructor arguments."""
    if args.mock:
        return MockModel()
    if args.backend == 'nano-vllm':
        from nano_agent.nanovllm import NanoVLLMModel
        model = NanoVLLMModel(args.model, args.nano_vllm_repo, args.nano_vllm_python,
            max_output_tokens=args.max_output_tokens, max_model_len=args.nano_vllm_max_model_len,
            gpu_memory_utilization=args.nano_vllm_memory, temperature=args.nano_vllm_temperature,
            timeout=args.nano_vllm_timeout)
    else:
        deepseek = args.model.startswith('deepseek')
        address = args.base_url or ('https://api.deepseek.com' if deepseek else None)
        official = urlparse(address or '').hostname == 'api.deepseek.com'
        thinking = args.thinking if args.thinking is not None else (
            'disabled' if official else None)
        model = OpenAIModel(args.model, address, max_output_tokens=args.max_output_tokens, thinking=thinking)
    stack.callback(model.close)
    return model


def main():
    args = parse_args()
    try:
        if args.list_extras:
            print(json.dumps(Extras(args.workspace).list(), ensure_ascii=False, indent=2))
            return 0
        if args.replay:
            if args.step is None:
                print(replay(args.replay))
            else:
                print(json.dumps(inspect_request(args.replay, args.step), ensure_ascii=False, indent=2))
            return 0
        observer = ConsoleTrace(trace=args.trace) if args.trace or args.stream_events else None
        if args.demo:
            from nano_agent.demo import run_demo
            result = run_demo(args.demo, args.workspace, observer, args.context_policy, args.budget_policy,
                              args.handoff_policy)
        else:
            settings = {name: value for name, value in vars(args).items() if name in Config.__annotations__}
            settings.update({name: not getattr(args, "no_" + name) for name in FEATURES})
            config = Config(**settings)
            with ExitStack() as stack:
                model = make_model(args, stack)
                bridge = stack.enter_context(MCPBridge(read_config(args.mcp_config)))
                agent = Agent(args.workspace, model, config=config, session_path=args.resume,
                              hooks_config=read_config(args.hooks), mcp=bridge,
                              hooks_path=args.hooks, observer=observer, extra_rules=args.rule)
                try:
                    result = agent.run(args.prompt, template=args.template)
                finally:
                    agent.kernel.close()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "success" else 1
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
