"""Exercise the actual evaluator, independent graders and factorial rows."""
import json
import subprocess
import sys
from pathlib import Path


def test_mock_eval_runs_all_tasks_and_reports_measured_metrics(tmp_path):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(root / "evals/run_eval.py"), "--mock", "--output", str(tmp_path / "report.md"), "--runs-dir", str(tmp_path / "runs")], cwd=root, capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stderr
    assert "Pass@1" in proc.stdout and "N/A" in proc.stdout
    rows = json.loads((tmp_path / "report.json").read_text())
    assert len(rows) == 8
    assert all(len(row["tasks"]) == 5 for row in rows)
    assert all(row["cached_ratio"] is None for row in rows)
    assert all(row["tokens"] > 0 for row in rows)
    assert all(row["passed"] == 5 for row in rows if row["stop"])
    assert all(row["passed"] == 0 for row in rows if not row["stop"])


def test_single_task_baseline_repeats_and_timing(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "baseline.md"
    proc = subprocess.run([sys.executable, str(root / "evals/run_eval.py"), "--mock", "--baseline",
                           "--task", "01-fix-bug", "--repeats", "2", "--shuffle", "--seed", "7",
                           "--output", str(output), "--runs-dir", str(tmp_path / "runs")],
                          cwd=root, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stderr
    rows = json.loads(output.with_suffix(".json").read_text())
    assert len(rows) == 1 and rows[0]["passed"] == 2 and len(rows[0]["tasks"]) == 2
    assert rows[0]["agent_ms"] > 0
    assert all(task["grading_ms"] > 0 for task in rows[0]["tasks"])
    assert "2/2" in proc.stdout and "Agent ms" in proc.stdout
