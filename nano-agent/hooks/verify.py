"""Default trusted hook: normalize output and check project Python syntax."""
import ast
import json
import sys
from pathlib import Path

payload = json.load(sys.stdin)
result = {"decision": "allow", "reason": ""}
if payload["event"] == "PostToolUse":
    result["result"] = "\n".join(line.rstrip() for line in payload["result"].splitlines())
if payload["event"] == "Stop":
    try:
        for path in [Path("main.py"), *sorted(Path("nano_agent").glob("*.py"))]:
            if path.exists():
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        result["reason"] = "Python syntax checks passed; add task-specific acceptance checks for behavior."
    except (SyntaxError, UnicodeError) as exc:
        result = {"decision": "block", "reason": str(exc)}
print(json.dumps(result))
