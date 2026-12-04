"""Run all 2x2x2 ablations with real task copies, the real loop, and external graders."""
import argparse
import itertools
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nano_agent.loop import Agent, Config, MockModel, OpenAIModel


def call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": "probe", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def run_task(task, workspace, args, stop, subagents, dynamic, real_model):
    shutil.copytree(task / "fixture", workspace)
    if args.mock:
        plan = json.loads((task / "mock.json").read_text())
        probe = call("spawn_subagent", task="Inspect research.txt; return only useful findings.") if subagents else call("read_file", path="research.txt", start=1, end=600)
        child = MockModel([call("read_file", path="research.txt", start=1, end=600), plan["summary"]])
        model = MockModel([probe, *plan["early"], "Finished initial solution.", *plan["repair"], "Repaired solution."], child=child)
    else:
        model = real_model
    config = Config(stop=stop, subagents=subagents, dynamic_prefix=dynamic, max_turns=32)
    grader = [sys.executable, str(task / "grade.py")]
    agent = Agent(workspace, model, config=config, hooks_config={"Stop": [grader]})
    try:
        result = agent.run((task / "prompt.txt").read_text(encoding="utf-8"))
    finally:
        agent.kernel.close()
    grade_started = time.perf_counter()
    try:
        grade = subprocess.run(grader, cwd=workspace, capture_output=True, timeout=15)
        passed = grade.returncode == 0 and result["status"] == "success"
        reason = grade.stdout.decode("utf-8", errors="replace")[:2000]
    except subprocess.TimeoutExpired:
        passed, reason = False, "grader timed out"
    return {"name": task.name, "passed": passed, "status": result["status"],
            "grade": reason, "session": result.get("session"), "metrics": agent.metrics,
            "agent_ms": result.get("summary", {}).get("invocation_ms"),
            "grading_ms": (time.perf_counter() - grade_started) * 1000}


def aggregate(tasks):
    metrics = [m for task in tasks for m in task["metrics"]]
    known_tokens = all(m["prompt_tokens"] is not None and m["completion_tokens"] is not None for m in metrics)
    tokens = sum(m["prompt_tokens"] + m["completion_tokens"] for m in metrics) if known_tokens else None
    known_cache = all(m["cached_tokens"] is not None and m["prompt_tokens"] is not None for m in metrics)
    denominator = sum(m["prompt_tokens"] for m in metrics) if known_cache else 0
    ratio = sum(m["cached_tokens"] for m in metrics) / denominator if denominator else None
    ttfts = [m["ttft_ms"] for m in metrics if m["ttft_ms"] is not None]
    agent_times = [task["agent_ms"] for task in tasks if task.get("agent_ms") is not None]
    return {"passed": sum(task["passed"] for task in tasks), "tokens": tokens,
            "ttft_ms": statistics.mean(ttfts) if ttfts else None, "cached_ratio": ratio,
            "agent_ms": statistics.mean(agent_times) if agent_times else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--base-url")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--output", type=Path, default=ROOT / "evals/report.md")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "work/eval-runs")
    parser.add_argument("--task", action="append", help="select a task directory name; repeatable")
    parser.add_argument("--baseline", action="store_true", help="only Stop/Subagent on, static prefix")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--shuffle", action="store_true", help="shuffle group/task order")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_output_tokens < 1:
        parser.error("--repeats and --max-output-tokens must be positive")
    tasks = sorted(p for p in (ROOT / "evals/tasks").iterdir() if p.is_dir() and (p / "grade.py").is_file())
    if args.task:
        unknown = set(args.task) - {p.name for p in tasks}
        if unknown:
            parser.error("unknown task: " + ", ".join(sorted(unknown)))
        tasks = [p for p in tasks if p.name in args.task]
    run_root = args.runs_dir / uuid4().hex
    real_model = None if args.mock else OpenAIModel(args.model, args.base_url, max_output_tokens=args.max_output_tokens)
    rows = []
    groups = [(True, True, False)] if args.baseline else list(itertools.product([True, False], [True, False], [False, True]))
    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(groups)
    for stop, subagents, dynamic in groups:
        group = f"stop{int(stop)}_sub{int(subagents)}_dynamic{int(dynamic)}"
        attempts = [(repeat, task) for repeat in range(args.repeats) for task in tasks]
        if args.shuffle:
            rng.shuffle(attempts)
        results = [run_task(task, run_root / group / f"repeat{repeat + 1}" / task.name,
                            args, stop, subagents, dynamic, real_model) for repeat, task in attempts]
        rows.append({"stop": stop, "subagents": subagents, "dynamic": dynamic, "tasks": results, **aggregate(results)})
    intro = "MOCK: scripted behavior; tokens estimated; TTFT is local replay time; cache N/A.\n" if args.mock else "LIVE: TTFT measured; usage/cache only from provider; missing fields N/A.\n"
    lines = [intro, f"Repeats: {args.repeats}; shuffled: {args.shuffle}; seed: {args.seed}. Agent ms includes model/tools/Stop; grading ms is separate in JSON.\n",
             "| Stop | Subagent | Prefix | Pass@1 | Tokens | TTFT ms | Agent ms | Cache hit |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        ttft = f"{row['ttft_ms']:.3f}" if row["ttft_ms"] is not None else "N/A"
        cache = f"{row['cached_ratio']:.1%}" if row["cached_ratio"] is not None else "N/A"
        tokens = str(row["tokens"]) if row["tokens"] is not None else "N/A"
        agent_ms = f"{row['agent_ms']:.2f}" if row["agent_ms"] is not None else "N/A"
        count = len(row["tasks"])
        lines.append(f"| {'on' if row['stop'] else 'off'} | {'on' if row['subagents'] else 'off'} | {'dynamic' if row['dynamic'] else 'static'} | {row['passed']}/{count} ({row['passed']/count:.0%}) | {tokens} | {ttft} | {agent_ms} | {cache} |")
    text = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)
    print(f"Raw sessions: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
