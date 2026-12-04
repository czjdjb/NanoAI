"""Independent acceptance script; also speaks the Stop Hook JSON protocol."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
try:
    from decimal import Decimal
    import csv
    expected=sum(Decimal(row["amount"]) for row in csv.DictReader(Path("sales.csv").open()))
    assert Path("total.txt").read_text().strip()==f"{expected:.2f}"
    print(json.dumps({"decision":"allow","reason":"acceptance passed"}))
except Exception as exc:
    print(json.dumps({"decision":"block","reason":"acceptance failed: " + type(exc).__name__ + ": " + str(exc)}))
    raise SystemExit(1)
