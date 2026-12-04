"""Independent acceptance script; also speaks the Stop Hook JSON protocol."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
try:
    import re
    expected=re.search(r"needle=(\S+)",Path("research.txt").read_text()).group(1)
    assert Path("answer.txt").read_text().strip()==expected
    print(json.dumps({"decision":"allow","reason":"acceptance passed"}))
except Exception as exc:
    print(json.dumps({"decision":"block","reason":"acceptance failed: " + type(exc).__name__ + ": " + str(exc)}))
    raise SystemExit(1)
