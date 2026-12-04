"""Independent acceptance script; also speaks the Stop Hook JSON protocol."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
try:
    from math_ops import add
    assert add(2,3)==5 and add(-2,1)==-1 and add(0,0)==0
    print(json.dumps({"decision":"allow","reason":"acceptance passed"}))
except Exception as exc:
    print(json.dumps({"decision":"block","reason":"acceptance failed: " + type(exc).__name__ + ": " + str(exc)}))
    raise SystemExit(1)
