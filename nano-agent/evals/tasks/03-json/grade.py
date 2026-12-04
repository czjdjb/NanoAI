"""Independent acceptance script; also speaks the Stop Hook JSON protocol."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
try:
    assert json.loads(Path("report.json").read_text())=={"status":"ok","count":3}
    print(json.dumps({"decision":"allow","reason":"acceptance passed"}))
except Exception as exc:
    print(json.dumps({"decision":"block","reason":"acceptance failed: " + type(exc).__name__ + ": " + str(exc)}))
    raise SystemExit(1)
