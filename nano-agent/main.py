"""Run an agent, a reproducible Mock demo, or an entirely read-only log replay."""
import argparse
import json
from pathlib import Path
import sys
from nano_agent.extras import Extras
from nano_agent.loop import Agent, Config, MockModel, OpenAIModel
from nano_agent.mcp_bridge import MCPBridge
from nano_agent.trace import ConsoleTrace, inspect_request, replay


def read_config(path):
    return None if path is None else json.loads(path.read_text(encoding="utf-8-sig"))


def parse_args():
    parser = argparse.ArgumentParser(description="nano-agent white-box laboratory")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--base-url")
    parser.add_argument("--model", default="deepseek-chat")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--replay", type=Path, help="read-only event timeline")
    mode.add_argument("--demo", choices=("repair", "context", "resume", "subagent"))
    mode.add_argument("--list-extras", action="store_true", help="list available rules and templates without a model call")
    parser.add_argument("--template", help="expand a named prompt template with the explicit task")
    parser.add_argument("--rule", action="append", default=[], help="enable a named rule for a new session; repeatable")
    parser.add_argument("--step", type=int, help="inspect the Nth recorded request with --replay")
    parser.add_argument("--trace", action="store_true", help="live event summaries on stderr")
    parser.add_argument("--mcp-config", type=Path)
    parser.add_argument("--hooks", type=Path)
    parser.add_argument("--dynamic-prefix", action="store_true")
    parser.add_argument("--context-limit", type=int, default=24000)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--max-tool-calls", type=int, default=64)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-stop-retries", type=int, default=2)
    for name in ("stop", "subagents", "spill", "compact", "skills"):
        parser.add_argument("--no-" + name, action="store_true")
    args = parser.parse_args()
    if args.prompt is None and not any((args.resume, args.replay, args.demo, args.list_extras)):
        parser.error("provide a prompt, --resume, --demo or --replay")
    if args.step is not None and not args.replay:
        parser.error("--step requires --replay")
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
    return args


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
        observer = ConsoleTrace() if args.trace else None
        if args.demo:
            from nano_agent.demo import run_demo
            result = run_demo(args.demo, args.workspace, observer)
        else:
            config = Config(
                stop=not args.no_stop, subagents=not args.no_subagents,
                spill=not args.no_spill, compact=not args.no_compact,
                skills=not args.no_skills, dynamic_prefix=args.dynamic_prefix,
                context_limit=args.context_limit, max_turns=args.max_turns,
                max_stop_retries=args.max_stop_retries,
                max_tool_calls=args.max_tool_calls, max_seconds=args.max_seconds,
            )
            model = MockModel() if args.mock else OpenAIModel(
                args.model, args.base_url, max_output_tokens=args.max_output_tokens
            )
            with MCPBridge(read_config(args.mcp_config)) as bridge:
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
