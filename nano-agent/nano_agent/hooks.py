"""Hard guards plus trusted external JSON hooks. Errors always fail closed."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from .tools import Tools
from .spill import bounded


class Hooks:
    def __init__(self, root, config=None, config_path=None):
        self.root = Path(root).resolve()
        self.path_aliases = {}
        path = self.root / "hooks.json"
        self.config = config if config is not None else (json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {})
        self.protected = [Path(config_path).resolve()] if config_path else []
        for commands in self.config.values():
            for command in commands:
                if not isinstance(command, list) or not all(isinstance(v, str) for v in command):
                    raise ValueError("hooks must be lists of argv lists")
                for value in command:
                    candidate = (self.root / value).resolve()
                    if candidate.is_file():
                        self.protected.append(candidate)
                if "-m" in command:
                    index = command.index("-m") + 1
                    if index < len(command):
                        module = command[index].replace(".", "/")
                        for name in (module + ".py", module + "/__init__.py"):
                            self.protected.append((self.root / name).resolve())

    def _run(self, event, **payload):
        output = {"decision": "allow", "reason": ""}
        for argv in self.config.get(event, []):
            argv = [sys.executable if argv[0] == "python" else argv[0], *argv[1:]]
            try:
                # File-backed capture prevents arbitrary stdout from inflating RAM/context.
                temp = self.root / ".nano_agent" / "tmp"
                temp.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=temp) as stream:
                    command = subprocess.run(argv,
                        input=json.dumps({"event": event, "workspace": str(self.root),
                        **payload}).encode(),
                                             stdout=stream,
                                                 stderr=stream, cwd=self.root, timeout=10)
                    stream.seek(0)
                    raw = stream.read(65537)
                if len(raw) > 65536:
                    raise ValueError("hook failed or exceeded output limit")
                result = json.loads(raw)
                if not isinstance(result, dict) or result.get("decision") not in {"allow",
                    "deny", "block"}:
                    raise ValueError("invalid hook decision")
                if command.returncode and result["decision"] == "allow":
                    raise ValueError(f"hook exited {command.returncode} despite allow")
                output.update(result)
                output["reason"] = bounded(output.get("reason", ""), 2000)
                if output["decision"] != "allow":
                    return output
                if "result" in result:
                    payload["result"] = str(result["result"])
            except Exception as exc:
                return {"decision": "block" if event == "Stop" else "deny",
                    "reason": f"ERROR hook: {exc}"}
        return output

    def pre(self, name, args):
        try:
            Tools(self.root, protected=self.protected, path_aliases=self.path_aliases).validate(name, args)
        except (ValueError, TypeError, OSError) as exc:
            return {"decision": "deny", "reason": str(exc)}
        return self._run("PreToolUse", tool=name, args=args)

    def post_result(self, name, args, result):
        truncated = len(result) > 64000
        decision = self._run(
            "PostToolUse", tool=name, args=args,
            result=bounded(result, 64000), result_truncated=truncated,
        )
        if decision["decision"] != "allow":
            return "ERROR PostToolUse: " + decision["reason"], decision
        # A preview is enough for a checker, but cannot replace the full artifact.
        if truncated:
            return result, decision
        return str(decision.get("result", result)).rstrip(), decision

    def post(self, name, args, result):
        return self.post_result(name, args, result)[0]

    def stop(self, answer):
        return self._run("Stop", answer=bounded(answer, 64000))
